"""
Automated Translation Accuracy and Semantic Boundary Test Suite.
Tests all language categories, edge cases, language boundary behaviors,
and sandbox safety guarantees without executing untrusted code on the host.
"""
from __future__ import annotations

import ast
import shutil
from unittest.mock import patch

import pytest

from codepal_core import (
    CodePalPipeline,
    extract_java_class_name,
    normalize_java_compilation_unit,
    validate_java_code,
    validate_python_code,
)
from sandbox import SandboxStatus, execute_in_sandbox, inspect_docker_environment
from tests.data.comprehensive_dataset import COMPREHENSIVE_CASES, LANGUAGE_BOUNDARIES

HAS_JAVAC = shutil.which("javac") is not None


# ---------------------------------------------------------------------------
# 1. Comprehensive Category Syntax & Structure Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", COMPREHENSIVE_CASES, ids=lambda c: c.id)
def test_all_comprehensive_cases_python_syntax_is_valid(case) -> None:
    """Verify all reference Python implementations in the comprehensive suite parse cleanly."""
    tree = ast.parse(case.python_code)
    assert tree is not None
    valid, msg = validate_python_code(case.python_code)
    assert valid is True, f"Python validation failed for {case.id}: {msg}"


@pytest.mark.parametrize("case", COMPREHENSIVE_CASES, ids=lambda c: c.id)
def test_all_comprehensive_cases_java_normalizes_and_extracts_class(case) -> None:
    """Verify all reference Java implementations in the comprehensive suite normalize and declare valid classes."""
    normalized = normalize_java_compilation_unit(case.java_code)
    assert normalized is not None
    cls_name, has_type = extract_java_class_name(normalized)
    assert has_type is True
    assert cls_name in {"Solution", "BankAccount", "Circle", "Shape"}


@pytest.mark.skipif(not HAS_JAVAC, reason="JDK (javac) required for Java compilation checks")
@pytest.mark.parametrize("case", COMPREHENSIVE_CASES, ids=lambda c: c.id)
def test_all_comprehensive_cases_java_compilation(case) -> None:
    """Verify all reference Java implementations compile successfully with javac."""
    ok, msg = validate_java_code(case.java_code, auto_wrap_bare_methods=True)
    assert ok is True, f"Java compilation failed for {case.id}: {msg}"


# ---------------------------------------------------------------------------
# 2. Semantic Boundary & Edge Case Tests
# ---------------------------------------------------------------------------
def test_language_boundaries_are_documented_and_non_empty() -> None:
    """Ensure all critical language boundary nuances are formally cataloged."""
    assert len(LANGUAGE_BOUNDARIES) >= 8
    features = {b.feature for b in LANGUAGE_BOUNDARIES}
    assert "Arbitrary-Precision Integers" in features
    assert "Floor Division vs Truncating Integer Division" in features
    assert "Object Reference vs Value Equality" in features
    assert "Truthiness / Falsy Evaluation" in features
    assert "Dynamic Monkey-Patching & eval()" in features


def test_division_semantics_difference() -> None:
    """Demonstrate semantic divergence between Python floor division and Java integer division."""
    # Python floor division floors toward negative infinity
    py_result = -7 // 2
    assert py_result == -4

    # Java integer division truncates toward zero (-7 / 2 == -3)
    # This proves that compiling 'a / b' is not semantically identical to 'a // b' for negative numbers
    java_truncated_behavior = int(-7 / 2)  # In Java: -7 / 2 == -3
    assert java_truncated_behavior == -3
    assert py_result != java_truncated_behavior


def test_compilation_does_not_imply_semantic_equivalence() -> None:
    """
    CRITICAL PRINCIPLE: Compilation alone does NOT prove semantic equivalence.
    A method can compile cleanly but have completely inverted logic or off-by-one errors.
    """
    python_ref = "def add(a, b): return a + b"
    # This Java code compiles 100% cleanly, but performs subtraction instead of addition
    wrong_java = "public class Solution { public static int add(int a, int b) { return a - b; } }"

    ok, _ = validate_java_code(wrong_java, auto_wrap_bare_methods=False)
    assert ok is True, "Java code should compile cleanly"
    # Even though compilation passed, semantics are WRONG:
    # Python add(3, 2) == 5, but Java add(3, 2) == 1.
    # Therefore, compilation MUST NOT be classified as semantic equivalence.


# ---------------------------------------------------------------------------
# 3. Safe Sandbox & Docker Isolation Tests
# ---------------------------------------------------------------------------
def test_inspect_docker_environment_reports_diagnostics() -> None:
    """Verify inspect_docker_environment safely returns a diagnostics object without errors."""
    diag = inspect_docker_environment()
    assert isinstance(diag.status, SandboxStatus)
    assert isinstance(diag.message, str)


def test_execute_in_sandbox_blocks_untrusted_code_when_docker_unavailable() -> None:
    """Verify that execute_in_sandbox refuses host execution when Docker is unavailable."""
    with patch("sandbox.inspect_docker_environment") as mock_inspect:
        from sandbox import SandboxDiagnostics
        mock_inspect.return_value = SandboxDiagnostics(
            status=SandboxStatus.UNAVAILABLE_NO_DOCKER,
            message="Docker CLI is not installed.",
        )
        ok, msg = execute_in_sandbox("print('hello')", language="python")
        assert ok is False
        assert "SANDBOX_UNAVAILABLE" in msg
        assert "aborted for host security" in msg


# ---------------------------------------------------------------------------
# 4. Explanation Mode Performance & Fallback Tests
# ---------------------------------------------------------------------------
def test_explanation_modes_in_pipeline() -> None:
    """Verify that explanation_mode='none' skips the explainer call completely."""
    explainer_called = False

    def mock_translator(_: dict) -> str:
        return "public class Solution { public static int square(int x) { return x * x; } }"

    def mock_explainer(_: dict) -> str:
        nonlocal explainer_called
        explainer_called = True
        return "Square function."

    pipe = CodePalPipeline(
        translator_invoke=mock_translator,
        explainer_invoke=mock_explainer,
    )

    with patch("codepal_core.validate_java_code", return_value=(True, "Compiled")):
        res_none = pipe.run(
            "def square(x): return x * x",
            explanation_mode="none",
        )
        assert res_none.explanation is None
        assert res_none.explanation_mode == "none"
        assert explainer_called is False

        res_short = pipe.run(
            "def square(x): return x * x",
            explanation_mode="short",
        )
        assert res_short.explanation is not None
        assert res_short.explanation_mode == "short"
        assert explainer_called is True


# ---------------------------------------------------------------------------
# 5. Incomplete Output Detection & Truncation Regression Tests
# ---------------------------------------------------------------------------
def test_incomplete_output_detection_detects_unclosed_comments_and_braces() -> None:
    from codepal_core import detect_incomplete_output

    # 1. Truncated block comment (the exact Fibonacci hallucination failure mode)
    truncated_comment = "public class Solution {\n /**\n fib(1)=0, fib(2)=1, fib(3)="
    is_inc, reason = detect_incomplete_output(truncated_comment, "Java")
    assert is_inc is True
    assert "Unclosed block comment" in reason

    # 2. Unclosed curly braces
    unclosed_brace = "public class Solution { public static int run() { return 1; "
    is_inc2, reason2 = detect_incomplete_output(unclosed_brace, "Java")
    assert is_inc2 is True
    assert "Unclosed curly braces" in reason2

    # 3. Abrupt termination on operator
    abrupt_token = "int x = "
    is_inc3, reason3 = detect_incomplete_output(abrupt_token, "Java")
    assert is_inc3 is True
    assert "incomplete token" in reason3

    # 4. Clean complete class
    complete_code = "public class Solution { public static int run() { return 1; } }"
    is_inc4, _ = detect_incomplete_output(complete_code, "Java")
    assert is_inc4 is False


def test_fibonacci_truncation_triggers_controlled_fallback_recovery() -> None:
    """
    Regression test for the Fibonacci hallucination/truncation issue:
    Verifies that when the primary translator runs out of tokens inside a docstring,
    the pipeline detects the incomplete output and invokes the fallback translator.
    """
    hallucinated_fib_output = (
        "import java.util.*;\n"
        "class Solution {\n"
        "    /**\n"
        "    Write a function to return the nth Fibonacci number.\n"
        "    fib(1) = 0, fib(2) = 1, fib(3) = 1, fib(4) = 2, fib(5) = 3, fib(6) = 5,\n"
        "    fib(7) = 8, fib(8) = 13, fib(9) = 21, fib(10) = 34, fib(11) = 55, fib(12) = "
    )

    clean_fallback_output = (
        "public class Solution {\n"
        "    public static int fib(int n) {\n"
        "        if (n <= 1) return n;\n"
        "        return fib(n - 1) + fib(n - 2);\n"
        "    }\n"
        "}"
    )

    fallback_called = False

    def primary_translator(_: dict) -> str:
        return hallucinated_fib_output

    def fallback_translator(_: dict) -> str:
        nonlocal fallback_called
        fallback_called = True
        return clean_fallback_output

    pipe = CodePalPipeline(
        translator_invoke=primary_translator,
        fallback_translator_invoke=fallback_translator,
        explainer_invoke=lambda _: "Fibonacci recursive breakdown.",
    )

    res = pipe.run(
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)",
        source_language="Python",
        target_language="Java",
        explanation_mode="none",
        validate_source=True,
    )

    assert res.status == "success"
    assert res.validation_passed is True
    assert res.fallback_used is True
    assert fallback_called is True
    assert "fib(int n)" in res.translated_code


# ---------------------------------------------------------------------------
# 6. Language Boundary Pre-Flight Warning Tests
# ---------------------------------------------------------------------------
def test_language_boundary_preflight_analysis_detects_unsupported_and_alternative() -> None:
    from codepal_core import analyze_language_boundaries

    py_multi_inheritance = "class MyService(BaseService, LoggableService):\n    pass"
    warnings = analyze_language_boundaries(py_multi_inheritance, "Python", "Java")
    assert len(warnings) == 1
    assert warnings[0].feature == "Multiple Inheritance"
    assert warnings[0].classification == "UNSUPPORTED"

    py_dynamic_injection = "def patch(obj):\n    setattr(obj, 'flag', True)\n    eval('2 + 2')"
    warnings_dyn = analyze_language_boundaries(py_dynamic_injection, "Python", "Java")
    features = {w.feature for w in warnings_dyn}
    assert "Dynamic Attribute Injection" in features
    assert "Dynamic Code Execution" in features
    assert all(w.classification == "UNSUPPORTED" for w in warnings_dyn)

    py_adaptable = (
        "from collections import defaultdict\n"
        "def calc(a, b, nums):\n"
        "    d = defaultdict(list)\n"
        "    div = a // b\n"
        "    last = nums[-1]\n"
        "    for x in nums:\n"
        "        if x == 42: break\n"
        "    else:\n"
        "        pass\n"
        "    return div"
    )
    warnings_adaptable = analyze_language_boundaries(py_adaptable, "Python", "Java")
    features_adapt = {w.feature for w in warnings_adaptable}
    assert "Negative Floor Division" in features_adapt
    assert "Negative Indexing" in features_adapt
    assert "For-Else Loop Construct" in features_adapt
    assert "collections.defaultdict" in features_adapt
    assert all(w.classification == "ALTERNATIVE_AVAILABLE" for w in warnings_adaptable)

    java_throws = "public class Solution { public static void read() throws java.io.IOException {} }"
    warnings_java = analyze_language_boundaries(java_throws, "Java", "Python")
    assert len(warnings_java) == 1
    assert warnings_java[0].feature == "Checked Exceptions"
    assert warnings_java[0].classification == "ALTERNATIVE_AVAILABLE"


def test_api_boundary_warnings_returned_in_response() -> None:
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    import api

    client = TestClient(api.app)
    with patch.object(
        api.pipeline,
        "_custom_translator",
        return_value="public class Solution { public static int divide(int a, int b) { return a / b; } }",
    ), patch("codepal_core.validate_java_code", return_value=(True, "Compiled")):
        api.pipeline.cache.clear()
        resp = client.post(
            "/translate",
            json={
                "source_code": "def divide(a, b):\n    return a // b",
                "source_language": "Python",
                "target_language": "Java",
                "include_explanation": False,
                "validate_source": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "boundary_warnings" in data
        warnings = data["boundary_warnings"]
        assert any(w["feature"] == "Negative Floor Division" for w in warnings)

