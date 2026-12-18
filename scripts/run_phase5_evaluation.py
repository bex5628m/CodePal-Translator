"""
Phase 5 Comprehensive Bidirectional Translation & Benchmark Evaluation Runner.
Evaluates the CodePal dual-SLM pipeline across benchmark cases in tests/data/benchmark_cases.py.
Adheres strictly to the safety mandate: zero execution of untrusted code on the Windows host.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from codepal_core import (
    CodePalPipeline,
    detect_incomplete_output,
    extract_java_class_name,
    normalize_java_compilation_unit,
    sanitize_code_output,
    validate_java_code,
    validate_python_code,
)
from config import settings
from sandbox import SandboxStatus, inspect_docker_environment
from tests.data.benchmark_cases import BENCHMARK_CASES, BenchmarkItem


def evaluate_phase5_benchmarks(sample_size_per_dir: int = 25) -> dict[str, Any]:
    """
    Run empirical bidirectional evaluation on benchmark items from tests/data/benchmark_cases.py.
    Measures clean extraction, syntax validity, javac compilation, fallback usage, and stage latencies.
    """
    print("=" * 75)
    print("PHASE 5: BIDIRECTIONAL BENCHMARK EVALUATION")
    print("=" * 75)

    pipe = CodePalPipeline()
    pipe.cache.clear()

    sandbox_diag = inspect_docker_environment()
    print(f"Docker Sandbox Status: {sandbox_diag.status.value} ({sandbox_diag.message})")
    print("Safety Invariant Enforced: Host execution of untrusted generated code is strictly DISABLED.")

    # Select representative cases across all 11 categories
    categories: dict[str, list[BenchmarkItem]] = {}
    for item in BENCHMARK_CASES:
        categories.setdefault(item.category, []).append(item)

    selected_py_to_java: list[BenchmarkItem] = []
    selected_java_to_py: list[BenchmarkItem] = []

    # Pick 2-3 items from each of the 11 categories for each direction
    for cat_name, items in categories.items():
        py_items = [it for it in items if it.direction in ("python_to_java", "bidirectional")]
        java_items = [it for it in items if it.direction in ("java_to_python", "bidirectional")]

        selected_py_to_java.extend(py_items[:3])
        selected_java_to_py.extend(java_items[:3])

    # Cap to requested sample size or full list
    py_to_java_cases = selected_py_to_java[:sample_size_per_dir]
    java_to_py_cases = selected_java_to_py[:sample_size_per_dir]

    print(f"\nEvaluating Python -> Java ({len(py_to_java_cases)} cases across 11 categories)...")
    py_java_results: list[dict[str, Any]] = []

    for idx, item in enumerate(py_to_java_cases, start=1):
        t0 = time.perf_counter()
        try:
            res = pipe.run(
                source_code=item.python_code,
                target_language="Java",
                source_language="Python",
                include_explanation=False,
                validate_source=False,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            has_fences = "```" in res.translated_code
            is_inc, inc_msg = detect_incomplete_output(res.translated_code, "Java")
            cls_name, has_cls = extract_java_class_name(res.translated_code)

            py_java_results.append({
                "id": item.id,
                "category": item.category,
                "difficulty": item.difficulty,
                "status": res.status,
                "validation_passed": res.validation_passed,
                "fallback_used": res.fallback_used,
                "cache_hit": res.cache_hit,
                "clean_extraction": not has_fences,
                "incomplete": is_inc,
                "incomplete_reason": inc_msg if is_inc else None,
                "detected_class": cls_name,
                "metrics_ms": res.metrics_ms,
                "boundary_warnings_count": len(res.boundary_warnings),
                "elapsed_ms": elapsed_ms,
            })
            tag = "PASS" if res.validation_passed else "FAIL"
            fb_tag = " (fallback)" if res.fallback_used else ""
            print(f"  [{idx:02d}/{len(py_to_java_cases):02d}] {item.id} ({item.category}): {tag}{fb_tag} ({elapsed_ms:.0f} ms)")
        except Exception as exc:
            print(f"  [{idx:02d}/{len(py_to_java_cases):02d}] {item.id} ERROR: {exc}")
            py_java_results.append({
                "id": item.id,
                "category": item.category,
                "status": "error",
                "error": str(exc),
            })

    print(f"\nEvaluating Java -> Python ({len(java_to_py_cases)} cases across 11 categories)...")
    java_py_results: list[dict[str, Any]] = []

    for idx, item in enumerate(java_to_py_cases, start=1):
        t0 = time.perf_counter()
        try:
            res = pipe.run(
                source_code=item.java_code,
                target_language="Python",
                source_language="Java",
                include_explanation=False,
                validate_source=False,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            has_fences = "```" in res.translated_code
            is_inc, inc_msg = detect_incomplete_output(res.translated_code, "Python")

            java_py_results.append({
                "id": item.id,
                "category": item.category,
                "difficulty": item.difficulty,
                "status": res.status,
                "validation_passed": res.validation_passed,
                "fallback_used": res.fallback_used,
                "cache_hit": res.cache_hit,
                "clean_extraction": not has_fences,
                "incomplete": is_inc,
                "incomplete_reason": inc_msg if is_inc else None,
                "metrics_ms": res.metrics_ms,
                "boundary_warnings_count": len(res.boundary_warnings),
                "elapsed_ms": elapsed_ms,
            })
            tag = "PASS" if res.validation_passed else "FAIL"
            fb_tag = " (fallback)" if res.fallback_used else ""
            print(f"  [{idx:02d}/{len(java_to_py_cases):02d}] {item.id} ({item.category}): {tag}{fb_tag} ({elapsed_ms:.0f} ms)")
        except Exception as exc:
            print(f"  [{idx:02d}/{len(java_to_py_cases):02d}] {item.id} ERROR: {exc}")
            java_py_results.append({
                "id": item.id,
                "category": item.category,
                "status": "error",
                "error": str(exc),
            })

    # Summary Statistics
    def compute_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(results)
        valid = sum(1 for r in results if r.get("validation_passed"))
        clean = sum(1 for r in results if r.get("clean_extraction"))
        fallback = sum(1 for r in results if r.get("fallback_used"))
        incomplete = sum(1 for r in results if r.get("incomplete"))
        latencies = [r["elapsed_ms"] for r in results if "elapsed_ms" in r]

        return {
            "total_evaluated": total,
            "compilation_or_syntax_valid": valid,
            "validity_percentage": round((valid / total) * 100, 1) if total else 0.0,
            "clean_code_extraction": clean,
            "clean_extraction_percentage": round((clean / total) * 100, 1) if total else 0.0,
            "fallback_used_count": fallback,
            "fallback_percentage": round((fallback / total) * 100, 1) if total else 0.0,
            "incomplete_detected": incomplete,
            "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        }

    py_java_summary = compute_summary(py_java_results)
    java_py_summary = compute_summary(java_py_results)

    final_report = {
        "evaluation_name": "Phase 5 Bidirectional Translation Benchmark",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": {
            "primary_translator": settings.translator_model,
            "explainer_and_fallback": settings.explainer_model,
        },
        "safety_audit": {
            "docker_sandbox_status": sandbox_diag.status.value,
            "host_untrusted_execution_blocked": True,
        },
        "python_to_java": {
            "summary": py_java_summary,
            "results": py_java_results,
        },
        "java_to_python": {
            "summary": java_py_summary,
            "results": java_py_results,
        },
    }

    report_path = _PROJECT_ROOT / "reports" / "phase5_benchmark_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print("\n" + "=" * 75)
    print("EVALUATION SUMMARY")
    print("=" * 75)
    print(f"Python -> Java: Valid {py_java_summary['compilation_or_syntax_valid']}/{py_java_summary['total_evaluated']} "
          f"({py_java_summary['validity_percentage']}%), Mean Latency: {py_java_summary['mean_latency_ms']:.0f} ms, "
          f"Fallback Used: {py_java_summary['fallback_used_count']}")
    print(f"Java -> Python: Valid {java_py_summary['compilation_or_syntax_valid']}/{java_py_summary['total_evaluated']} "
          f"({java_py_summary['validity_percentage']}%), Mean Latency: {java_py_summary['mean_latency_ms']:.0f} ms, "
          f"Fallback Used: {java_py_summary['fallback_used_count']}")
    print(f"Report saved to: {report_path}")
    print("=" * 75)

    return final_report


if __name__ == "__main__":
    evaluate_phase5_benchmarks(sample_size_per_dir=25)

