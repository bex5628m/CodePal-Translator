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

