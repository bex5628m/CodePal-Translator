"""Comprehensive automated test suite for CodePal Translator."""
from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api
from codepal_core import (
    CodePalPipeline,
    ensure_java_class_wrapper,
    extract_java_class_name,
    normalize_java_compilation_unit,
    sanitize_code_output,
    validate_java_code,
    validate_python_code,
)
from config import Settings, _parse_cors_origins
from prepare_data import (
    DEFAULT_CLEANED_OUTPUT,
    IO_VERIFICATION_HARNESSES,
    PROTECTED_ORIGINAL_DATASET,
    SEMANTIC_REPAIR_OVERRIDES,
    evaluate_and_clean_pair,
    protect_dataset_paths,
    verify_pair_io_equivalence,
)

HAS_JAVAC = shutil.which("javac") is not None and shutil.which("java") is not None


# ---------------------------------------------------------------------------
# 1. Dataset Protection & Warning Tests (Issue 1)
# ---------------------------------------------------------------------------
def test_prepare_data_default_output_is_cleaned_jsonl() -> None:
    assert DEFAULT_CLEANED_OUTPUT == "translator_train_python_java_cleaned.jsonl"
    assert DEFAULT_CLEANED_OUTPUT != PROTECTED_ORIGINAL_DATASET


def test_protect_dataset_paths_blocks_overwriting_original_dataset() -> None:
    with pytest.raises(ValueError, match="Refusing to overwrite the protected original dataset"):
        protect_dataset_paths(PROTECTED_ORIGINAL_DATASET, overwrite=True)


def test_protect_dataset_paths_warns_and_blocks_existing_file_without_overwrite(
    tmp_path: Path,
) -> None:
    existing_file = tmp_path / "translator_train_python_java_cleaned.jsonl"
    existing_file.write_text("{}", encoding="utf-8")

    with pytest.warns(UserWarning, match="already exists"):
        with pytest.raises(FileExistsError, match="Pass --overwrite"):
            protect_dataset_paths(str(existing_file), overwrite=False)

    # With overwrite=True, it still emits a UserWarning but allows proceeding
    with pytest.warns(UserWarning, match="already exists"):
        resolved = protect_dataset_paths(str(existing_file), overwrite=True)
        assert resolved == str(existing_file)


# ---------------------------------------------------------------------------
# 2. All Five Dataset Repairs & 4-Tier Semantic Validation Tests (Issues 2, 3, 4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "py_snippet,expected_java_class,expected_java_fragment",
    [
        (
            "def remove_Occ(s,ch):\n    return s",
            "RemoveOcc",
            "ch.length() != 1",
        ),
        (
            "def sort_matrix(M):\n    return sorted(M, key=sum)",
            "SortMatrix",
            "Long.compare(sumRow(r1), sumRow(r2))",
        ),
        (
            "def find_Volume(l,b,h) :\n    return ((l * b * h) / 2)",
            "FindVolume",
            "public static double findVolume(double l, double b, double h)",
        ),
        (
            "import re\ndef split_lowerstring(text):\n    return re.findall('[a-z][^a-z]*', text)",
            "SplitLowerstring",
            'Pattern.compile("[a-z][^a-z]*")',
        ),
        (
            "import re\ndef text_lowercase_underscore(text):\n    return 'Found a match!'",
            "TextLowercaseUnderscore",
            'Pattern.compile("^[a-z]+_[a-z]+$")',
        ),
    ],
)
def test_all_five_dataset_repairs_structure_and_types(
    py_snippet: str,
    expected_java_class: str,
    expected_java_fragment: str,
) -> None:
    _, repaired_java, tier = evaluate_and_clean_pair(
        py_snippet,
        "class Broken {}",
        verify_javac=False,
        verify_io=False,
    )
    assert tier == "UNVERIFIED_SYNTAX_ONLY"
    assert f"public class {expected_java_class}" in repaired_java
    assert expected_java_fragment in repaired_java


def test_verification_tiers_distinguish_unverified_heuristic_and_rejected() -> None:
    # 1. Invalid Python syntax -> REJECTED
    _, _, tier_bad_py = evaluate_and_clean_pair("def broken(:\n", "public class A {}")
    assert tier_bad_py == "REJECTED"

    # 2. Heuristic defect (Python regex with '_' but Java omits '_') -> REJECTED
    _, _, tier_bad_sem = evaluate_and_clean_pair(
        "import re\ndef check(s):\n    return bool(re.search('a_b', s))",
        "public class Check { public static boolean check(String s) { return true; } }",
    )
    assert tier_bad_sem == "REJECTED"

    # 3. Valid syntax without javac or I/O harness -> UNVERIFIED_SYNTAX_ONLY
    _, _, tier_syntax = evaluate_and_clean_pair(
        "def cube(x):\n    return x * x * x",
        "public class Cube { public static int cube(int x) { return x * x * x; } }",
        verify_javac=False,
        verify_io=False,
    )
    assert tier_syntax == "UNVERIFIED_SYNTAX_ONLY"

    # 4. With mocked javac pass but no I/O harness -> HEURISTIC_PASSED (not VERIFIED_IO)
    with patch("shutil.which", return_value="/usr/bin/javac"), patch(
        "prepare_data.validate_java_code", return_value=(True, "Compiled")
    ):
        _, _, tier_heur = evaluate_and_clean_pair(
            "def cube(x):\n    return x * x * x",
            "public class Cube { public static int cube(int x) { return x * x * x; } }",
            verify_javac=True,
            verify_io=True,
        )
        assert tier_heur == "HEURISTIC_PASSED"

    # 5. verify_io defaults to False for safety, classifying into HEURISTIC_PASSED when javac compiles
    with patch("shutil.which", return_value="/usr/bin/javac"), patch(
        "prepare_data.validate_java_code", return_value=(True, "Compiled")
    ):
        _, _, tier_default_safe = evaluate_and_clean_pair(
            "def find_Volume(l,b,h) :\n    return ((l * b * h) / 2)",
            "class Ignored {}",
            verify_javac=True,
        )
        assert tier_default_safe == "HEURISTIC_PASSED"


@pytest.mark.skipif(not HAS_JAVAC, reason="JDK (javac + java) required for executable I/O equivalence tests")
def test_all_five_dataset_repairs_pass_executable_io_equivalence() -> None:
    original_python_implementations = {
        "def remove_Occ(": (
            "def remove_Occ(s,ch):\n"
            "    for i in range(len(s)):\n"
            "        if (s[i] == ch):\n"
            "            s = s[0 : i] + s[i + 1:]\n"
            "            break\n"
            "    for i in range(len(s) - 1,-1,-1):\n"
            "        if (s[i] == ch):\n"
            "            s = s[0 : i] + s[i + 1:]\n"
            "            break\n"
            "    return s"
        ),
        "def sort_matrix(": (
            "def sort_matrix(M):\n"
            "    result = sorted(M, key=sum)\n"
            "    return result"
        ),
        "def find_Volume(": (
            "def find_Volume(l,b,h) :\n"
            "    return ((l * b * h) / 2)"
        ),
        "def split_lowerstring(": (
            "import re\n"
            "def split_lowerstring(text):\n"
            "    return (re.findall('[a-z][^a-z]*', text))"
        ),
        "def text_lowercase_underscore(": (
            "import re\n"
            "def text_lowercase_underscore(text):\n"
            "    patterns = '^[a-z]+_[a-z]+$'\n"
            "    if re.search(patterns, text):\n"
            "        return 'Found a match!'\n"
            "    else:\n"
            "        return('Not matched!')"
        ),
    }

    for prefix, py_impl in original_python_implementations.items():
        repaired_java = SEMANTIC_REPAIR_OVERRIDES[prefix]
        harness = IO_VERIFICATION_HARNESSES[prefix]
        assert verify_pair_io_equivalence(py_impl, repaired_java, harness) is True, (
            f"Executable I/O equivalence failed for {prefix}"
        )
        _, _, tier = evaluate_and_clean_pair(py_impl, "class Ignored {}", verify_javac=True, verify_io=True)
        assert tier == "VERIFIED_IO"


# ---------------------------------------------------------------------------
# 3. Lexical Java Class Extraction & Normalization Tests
# ---------------------------------------------------------------------------
def test_extract_java_class_ignores_urls_strings_comments_and_inner_classes() -> None:
    code = """
    // public class CommentClass
    /* public class BlockCommentClass */
    class OuterPackagePrivate {
        String url = "http://example.com // public class UrlStringClass";
        char brace = '{';
        public class InnerPublicClass {
            int x = 1;
        }
    }
    """
    name, has_type = extract_java_class_name(code)
    assert has_type is True
    assert name == "OuterPackagePrivate"


def test_normalize_java_compilation_unit_demotes_duplicate_public_classes() -> None:
    multi_public = (
        "public class Helper { int x; }\n"
        "public class Solution { public static int run() { return 1; } }"
    )
    normalized = normalize_java_compilation_unit(multi_public)
    name, has_type = extract_java_class_name(normalized)
    assert has_type is True
    assert name == "Solution"
    assert "class Helper" in normalized
    assert "public class Helper" not in normalized
    assert "public class Solution" in normalized


def test_ensure_java_class_wrapper_wraps_bare_method() -> None:
    bare_method = "public int add(int a, int b) {\n    return a + b;\n}"
    wrapped = ensure_java_class_wrapper(bare_method)
    assert "public class Solution" in wrapped
    assert "public int add(int a, int b)" in wrapped


# ---------------------------------------------------------------------------
# 4. Bidirectional Pipeline, Fallback & Cache Isolation Tests (Issue 6)
# ---------------------------------------------------------------------------
def test_java_to_python_translation_and_fallback_recovery() -> None:
    # Primary unidirectional model emits broken Python (Java syntax), fallback emits valid Python
    def broken_primary_translator(_: dict) -> str:
        return "public static int square(int x) { return x * x; }"

    def working_fallback_translator(payload: dict) -> str:
        assert payload["source_language"] == "Java"
        assert payload["target_language"] == "Python"
        return "def square(x: int) -> int:\n    return x * x"

    pipe = CodePalPipeline(
        translator_invoke=broken_primary_translator,
        explainer_invoke=lambda _: "- Translated Java method to Python function.",
        fallback_translator_invoke=working_fallback_translator,
    )

    res = pipe.run(
        "public class Solution { public static int square(int x) { return x * x; } }",
        source_language="Java",
        target_language="Python",
        include_explanation=True,
        validate_source=False,
    )
    assert res.status == "success"
    assert res.validation_passed is True
    assert res.fallback_used is True
    assert "def square" in res.translated_code


def test_cache_partial_upgrade_full_hit_and_model_key_isolation() -> None:
    trans_calls = 0
    exp_calls = 0

    def mock_translator(_: dict) -> str:
        nonlocal trans_calls
        trans_calls += 1
        return "public class Solution { public static int id(int x) { return x; } }"

    def mock_explainer(_: dict) -> str:
        nonlocal exp_calls
        exp_calls += 1
        return "- Identity function."

    pipe = CodePalPipeline(translator_invoke=mock_translator, explainer_invoke=mock_explainer)
    with patch("codepal_core.validate_java_code", return_value=(True, "Compiled!")):
        # 1. Translate without explanation
        r1 = pipe.run("def id(x): return x", include_explanation=False)
        assert r1.cache_hit is False
        assert r1.explanation is None
        assert trans_calls == 1
        assert exp_calls == 0

        # 2. Upgrade to include_explanation=True -> reuses cached translation, runs explainer once
        r2 = pipe.run("def id(x): return x", include_explanation=True)
        assert r2.explanation == "- Identity function."
        assert trans_calls == 1
        assert exp_calls == 1

        # 3. Repeat with explanation -> full cache hit
        r3 = pipe.run("def id(x): return x", include_explanation=True)
        assert r3.cache_hit is True
        assert trans_calls == 1
        assert exp_calls == 1

    # Verify that changing model names produces a distinct cache key
    k1 = pipe.cache.make_key("def id(x): return x", "Python", "Java", "model-a", "exp-a")
    k2 = pipe.cache.make_key("def id(x): return x", "Python", "Java", "model-b", "exp-a")
    assert k1 != k2


# ---------------------------------------------------------------------------
# 5. FastAPI Backward-Compatibility, Concurrency & Failure Handling Tests
# ---------------------------------------------------------------------------
def test_api_process_code_and_translate_endpoints() -> None:
    client = TestClient(api.app)
    with patch.object(
        api.pipeline,
        "_custom_translator",
        side_effect=lambda payload: (
            "public class Solution { public static int add(int a, int b) { return a + b; } }"
            if payload["target_language"] == "Java"
            else "def add(a: int, b: int) -> int:\n    return a + b"
        ),
    ), patch.object(
        api.pipeline,
        "_custom_explainer",
        side_effect=lambda _: "- Adds two integers.",
    ), patch(
        "codepal_core.validate_java_code",
        return_value=(True, "Java Code Compiled Successfully!"),
    ):
        api.pipeline.cache.clear()
        resp_legacy = client.post("/process-code", json={"python_code": "def add(a, b):\n    return a + b"})
        assert resp_legacy.status_code == 200
        data_legacy = resp_legacy.json()
        assert data_legacy["status"] == "success"
        assert "public class Solution" in data_legacy["java_code"]
        assert data_legacy["validation_passed"] is True
        assert data_legacy["explanation"] == "- Adds two integers."

        resp_bidir = client.post(
            "/translate",
            json={
                "source_code": "public class Solution { public static int add(int a, int b) { return a + b; } }",
                "source_language": "Java",
                "target_language": "Python",
                "include_explanation": True,
                "validate_source": False,
            },
        )
        assert resp_bidir.status_code == 200
        data_bidir = resp_bidir.json()
        assert data_bidir["status"] == "success"
        assert data_bidir["target_language"] == "Python"
        assert "def add" in data_bidir["translated_code"]


def test_api_failure_handling_and_redaction() -> None:
    client = TestClient(api.app)
    api.pipeline.cache.clear()

    # Empty input -> 422
    assert client.post("/process-code", json={"python_code": "   "}).status_code == 422

    # Same source and target language on /translate -> 400
    assert (
        client.post(
            "/translate",
            json={"source_code": "x = 1", "source_language": "Python", "target_language": "Python"},
        ).status_code
        == 400
    )

    # Ollama connection error -> 503 without leaking internal exception string
    with patch.object(
        api.pipeline,
        "_custom_translator",
        side_effect=RuntimeError("Internal host 127.0.0.1:11434 secret_key=abc123 failed"),
    ):
        resp_err = client.post("/process-code", json={"python_code": "def f(): pass"})
        assert resp_err.status_code == 503
        assert "secret_key" not in resp_err.json()["detail"]

