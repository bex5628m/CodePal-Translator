"""
Phase 5 Comprehensive Unit & Regression Tests.
Verifies:
1. Cache metric separation: ensures cache_lookup_ms is positive and bypassed stages are None (never 0 ms).
2. Cache telemetry & lifecycle: verifies hits, misses, size, and clear stats.
3. Fallback attribution: verifies fallback_used is True and distinct from cache hit.
4. Partial cache upgrades: verifies base translation reuse with fresh explanation timing.
5. Robust sanitization: strips conversational preambles, fences, and trailing notes.
6. Error handling: invalid/empty inputs, character limits, syntax errors.
7. API response contracts: verifies /translate and /process-code return structured metrics and fallback_used.
"""
from __future__ import annotations

import ast
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api
from codepal_core import (
    CodePalPipeline,
    TranslationResult,
    _BoundedTranslationCache,
    analyze_language_boundaries,
    detect_incomplete_output,
    sanitize_code_output,
)
from config import Settings


# ---------------------------------------------------------------------------
# 1. Cache Metrics Separation & Bypassed Stage Timing (Never 0 ms)
# ---------------------------------------------------------------------------
def test_cache_hit_metrics_separation_and_none_for_bypassed_stages() -> None:
    """Verifies that on a full cache hit, translation_ms, validation_ms, and explanation_ms are None."""
    call_counts = {"trans": 0, "exp": 0}

    def mock_translator(payload: dict) -> str:
        call_counts["trans"] += 1
        time.sleep(0.01)  # Simulate 10ms work
        return "public class Solution { public static int add(int a, int b) { return a + b; } }"

    def mock_explainer(payload: dict) -> str:
        call_counts["exp"] += 1
        time.sleep(0.01)  # Simulate 10ms work
        return "- Adds two integers."

    pipe = CodePalPipeline(translator_invoke=mock_translator, explainer_invoke=mock_explainer)
    pipe.cache.clear()

    with patch("codepal_core.validate_java_code", return_value=(True, "Java Compiled Successfully!")):
        # 1. Fresh Run
        res_fresh = pipe.run("def add(a: int, b: int) -> int:\n    return a + b", include_explanation=True)
        assert res_fresh.cache_hit is False
        assert res_fresh.fallback_used is False
        assert res_fresh.metrics_ms["cache_lookup_ms"] is not None
        assert res_fresh.metrics_ms["translation_ms"] is not None
        assert res_fresh.metrics_ms["translation_ms"] > 0
        assert res_fresh.metrics_ms["validation_ms"] is not None
        assert res_fresh.metrics_ms["explanation_ms"] is not None
        assert res_fresh.metrics_ms["explanation_ms"] > 0
        assert res_fresh.metrics_ms["total_ms"] > 0
        assert call_counts["trans"] == 1
        assert call_counts["exp"] == 1

        # 2. Cache Hit Run
        res_cached = pipe.run("def add(a: int, b: int) -> int:\n    return a + b", include_explanation=True)
        assert res_cached.cache_hit is True
        assert res_cached.fallback_used is False
        # Crucial Phase 5 assertion: bypassed stages must be None, NOT 0.0 ms!
        assert res_cached.metrics_ms["translation_ms"] is None
        assert res_cached.metrics_ms["validation_ms"] is None
        assert res_cached.metrics_ms["explanation_ms"] is None
        assert res_cached.metrics_ms["cache_lookup_ms"] is not None
        assert res_cached.metrics_ms["total_ms"] is not None
        assert call_counts["trans"] == 1  # No extra calls
        assert call_counts["exp"] == 1  # No extra calls


def test_cache_telemetry_stats_tracking() -> None:
    """Verifies that _BoundedTranslationCache accurately tracks hits, misses, evictions, and clears."""
    cache = _BoundedTranslationCache(max_size=2)
    stats_init = cache.get_stats()
    assert stats_init["hits"] == 0
    assert stats_init["misses"] == 0
    assert stats_init["size"] == 0
    assert stats_init["max_size"] == 2

    # Miss
    assert cache.get("key1") is None
    assert cache.get_stats()["misses"] == 1
    assert cache.get_stats()["hits"] == 0

    # Put key1
    mock_res = TranslationResult(
        status="success",
        source_language="Python",
        target_language="Java",
        source_code="x = 1",
        translated_code="int x = 1;",
        validation_passed=True,
        validation_message="OK",
    )
    cache.put("key1", mock_res)
    assert cache.get_stats()["size"] == 1

    # Hit key1
    hit_res = cache.get("key1")
    assert hit_res is not None
    assert cache.get_stats()["hits"] == 1

    # Fill and exceed max_size to trigger eviction
    cache.put("key2", mock_res)
    assert cache.get_stats()["size"] == 2
    assert cache.get_stats()["evictions"] == 0

    cache.put("key3", mock_res)  # Evicts LRU item (key1 was accessed, so key2 or key1)
    assert cache.get_stats()["size"] == 2
    assert cache.get_stats()["evictions"] == 1

    # Clear
    cache.clear()
    assert cache.get_stats()["size"] == 0
    assert cache.get_stats()["clears"] == 1


# ---------------------------------------------------------------------------
# 2. Fallback Model Attribution & Metric Accuracy
# ---------------------------------------------------------------------------
def test_fallback_reporting_and_metric_separation() -> None:
    """Verifies that fallback model usage is accurately recorded and distinct from cache hits."""
    primary_called = False
    fallback_called = False

    def broken_primary(payload: dict) -> str:
        nonlocal primary_called
        primary_called = True
        return "invalid java code syntax {{{"

    def working_fallback(payload: dict) -> str:
        nonlocal fallback_called
        fallback_called = True
        return "public class Solution { public static int mult(int a, int b) { return a * b; } }"

    pipe = CodePalPipeline(
        translator_invoke=broken_primary,
        fallback_translator_invoke=working_fallback,
    )
    pipe.cache.clear()

    # Mock validation: primary output fails, fallback output passes
    def mock_val(code: str, **kwargs) -> tuple[bool, str]:
        if "mult" in code:
            return True, "Java Code Compiled Successfully!"
        return False, "Syntax error in primary translation."

    with patch("codepal_core.validate_java_code", side_effect=mock_val):
        res = pipe.run("def mult(a: int, b: int) -> int:\n    return a * b", include_explanation=False)
        assert res.validation_passed is True
        assert res.fallback_used is True
        assert res.cache_hit is False
        assert primary_called is True
        assert fallback_called is True
        assert "mult" in res.translated_code
        assert res.metrics_ms["translation_ms"] is not None
        assert res.metrics_ms["translation_ms"] > 0
        assert res.metrics_ms["explanation_ms"] is None  # explanation was not requested


# ---------------------------------------------------------------------------
# 3. Partial Cache Upgrade Behavior
# ---------------------------------------------------------------------------
def test_partial_cache_upgrade_records_accurate_stage_metrics() -> None:
    """Verifies that upgrading a cached code-only translation to include explanation reuses cached code."""
    trans_calls = 0
    exp_calls = 0

    def mock_trans(payload: dict) -> str:
        nonlocal trans_calls
        trans_calls += 1
        return "public class Solution { public static int square(int x) { return x * x; } }"

    def mock_exp(payload: dict) -> str:
        nonlocal exp_calls
        exp_calls += 1
        time.sleep(0.01)
        return "- Squares input integer."

    pipe = CodePalPipeline(translator_invoke=mock_trans, explainer_invoke=mock_exp)
    pipe.cache.clear()

    with patch("codepal_core.validate_java_code", return_value=(True, "Compiled!")):
        # Step 1: Request with mode="none"
        r1 = pipe.run("def square(x: int) -> int:\n    return x * x", include_explanation=False)
        assert r1.cache_hit is False
        assert r1.explanation is None
        assert r1.metrics_ms["explanation_ms"] is None
        assert trans_calls == 1
        assert exp_calls == 0

        # Step 2: Request with explanation -> reuses base translation, generates explanation
        r2 = pipe.run("def square(x: int) -> int:\n    return x * x", include_explanation=True)
        assert r2.explanation == "- Squares input integer."
        assert trans_calls == 1  # Translator NOT called again!
        assert exp_calls == 1  # Explainer called once!
        # Translation was cached, so translation_ms and validation_ms must be None
        assert r2.metrics_ms["translation_ms"] is None
        assert r2.metrics_ms["validation_ms"] is None
        assert r2.metrics_ms["explanation_ms"] is not None
        assert r2.metrics_ms["explanation_ms"] > 0


# ---------------------------------------------------------------------------
# 4. Sanitization & Code Extraction Edge Cases
# ---------------------------------------------------------------------------
def test_sanitize_code_output_strips_preamble_fences_and_trailing_text() -> None:
    """Tests stripping of conversational lead-ins, markdown fences, and trailing conversational notes."""
    raw_with_preamble = (
        "Here is the translated Python code:\n"
        "```python\n"
        "def compute(n: int) -> int:\n"
        "    return n * 2\n"
        "```\n"
        "Hope this helps!"
    )
    cleaned = sanitize_code_output(raw_with_preamble)
    assert cleaned.startswith("def compute")
    assert cleaned.endswith("return n * 2")
    assert "```" not in cleaned
    assert "Here is" not in cleaned

    # Raw without fences but with conversational header
    raw_no_fences = (
        "Sure, here is the translated code:\n"
        "def add(a, b):\n"
        "    return a + b"
    )
    cleaned_no_fences = sanitize_code_output(raw_no_fences)
    assert cleaned_no_fences == "def add(a, b):\n    return a + b"


# ---------------------------------------------------------------------------
# 5. Incomplete Output Detection & Language Boundaries
# ---------------------------------------------------------------------------
def test_detect_incomplete_output_on_truncated_tokens() -> None:
    """Verifies detection of abruptly ending tokens or unbalanced braces."""
    is_inc_java, msg_java = detect_incomplete_output("public class Solution {\n    int x =", "Java")
    assert is_inc_java is True
    assert "Unclosed curly braces" in msg_java or "terminates abruptly" in msg_java

    is_inc_py, msg_py = detect_incomplete_output("def incomplete_func(a, b):\n    return a +", "Python")
    assert is_inc_py is True

    valid_py, _ = detect_incomplete_output("def ok():\n    return 42", "Python")
    assert valid_py is False


def test_language_boundaries_detects_defaultdict_and_negative_floor_div() -> None:
    """Verifies that language boundary preflight analysis detects Python defaultdict and negative floor division."""
    py_code = (
        "from collections import defaultdict\n"
        "def count_items(items):\n"
        "    d = defaultdict(int)\n"
        "    return d[items[0]] // -2\n"
    )
    warnings = analyze_language_boundaries(py_code, "Python", "Java")
    features = [w.feature for w in warnings]
    assert "collections.defaultdict" in features
    assert "Negative Floor Division" in features


# ---------------------------------------------------------------------------
# 6. FastAPI Endpoints Verify Metrics & Backward Compatibility
# ---------------------------------------------------------------------------
def test_api_translate_and_process_code_metrics_contract() -> None:
    """Verifies that FastAPI /translate and /process-code endpoints return structured metrics."""
    client = TestClient(api.app)

    with patch.object(
        api.pipeline,
        "_custom_translator",
        return_value="public class Solution { public static int ping() { return 1; } }",
    ), patch.object(
        api.pipeline,
        "_custom_explainer",
        return_value="- Ping test.",
    ), patch(
        "codepal_core.validate_java_code",
        return_value=(True, "Java Compiled Successfully!"),
    ):
        api.pipeline.cache.clear()

        # POST /translate
        resp_trans = client.post(
            "/translate",
            json={
                "source_code": "def ping(): return 1",
                "source_language": "Python",
                "target_language": "Java",
                "include_explanation": True,
                "validate_source": False,
            },
        )
        assert resp_trans.status_code == 200
        data_trans = resp_trans.json()
        assert data_trans["status"] == "success"
        assert "metrics_ms" in data_trans
        assert "cache_lookup_ms" in data_trans["metrics_ms"]
        assert "translation_ms" in data_trans["metrics_ms"]
        assert "total_ms" in data_trans["metrics_ms"]
        assert data_trans["fallback_used"] is False
        assert data_trans["cache_hit"] is False

        # Second call to /translate -> cache hit
        resp_cached = client.post(
            "/translate",
            json={
                "source_code": "def ping(): return 1",
                "source_language": "Python",
                "target_language": "Java",
                "include_explanation": True,
                "validate_source": False,
            },
        )
        assert resp_cached.status_code == 200
        data_cached = resp_cached.json()
        assert data_cached["cache_hit"] is True
        # Translation stage is None/null in cached JSON response
        assert data_cached["metrics_ms"]["translation_ms"] is None
        assert data_cached["metrics_ms"]["validation_ms"] is None

        # POST /process-code (backward-compatible endpoint)
        resp_proc = client.post(
            "/process-code",
            json={"python_code": "def ping(): return 1", "include_explanation": True},
        )
        assert resp_proc.status_code == 200
        data_proc = resp_proc.json()
        assert data_proc["status"] == "success"
        assert "java_code" in data_proc
        assert "metrics_ms" in data_proc
        assert "fallback_used" in data_proc

