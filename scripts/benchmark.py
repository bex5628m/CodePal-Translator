"""
Comprehensive benchmark suite for the CodePal Translator pipeline.
- Evaluates 12 representative Python -> Java translation cases across all major categories.
- Separates Compilation Success from Semantic I/O Equivalence Verification.
- Explicitly tracks checked_case_ids, skipped_case_ids, passed_case_ids, and failed_case_ids.
- Never counts skipped cases as verified translation successes.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import httpx

from codepal_core import (
    CodePalPipeline,
    _build_safe_subprocess_env,
    extract_java_class_name,
)
from config import settings

_WINDOWS_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

BENCHMARK_SUITE: list[dict[str, Any]] = [
    {
        "id": "01_simple_arithmetic",
        "category": "Simple Program",
        "python_code": "def add_numbers(a: int, b: int) -> int:\n    return a + b",
        "python_test": "print(add_numbers(3, 5), add_numbers(-10, 10), add_numbers(0, 0))",
        "java_call_candidates": ["addNumbers", "add_numbers"],
        "java_args": ["(3, 5)", "(-10, 10)", "(0, 0)"],
    },
    {
        "id": "02_loops_conditionals",
        "category": "Loops & Conditionals",
        "python_code": (
            "def count_multiples_of_three(n: int) -> int:\n"
            "    count = 0\n"
            "    for i in range(1, n + 1):\n"
            "        if i % 3 == 0 and i % 5 != 0:\n"
            "            count += 1\n"
            "    return count"
        ),
        "python_test": "print(count_multiples_of_three(15), count_multiples_of_three(30))",
        "java_call_candidates": ["countMultiplesOfThree", "count_multiples_of_three"],
        "java_args": ["(15)", "(30)"],
    },
    {
        "id": "03_recursion_factorial",
        "category": "Recursion",
        "python_code": (
            "def factorial(n: int) -> int:\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)"
        ),
        "python_test": "print(factorial(0), factorial(1), factorial(5), factorial(7))",
        "java_call_candidates": ["factorial", "calculateFactorial"],
        "java_args": ["(0)", "(1)", "(5)", "(7)"],
    },
    {
        "id": "04_arrays_binary_search",
        "category": "Arrays & Searching",
        "python_code": (
            "def binary_search(arr: list[int], target: int) -> int:\n"
            "    low = 0\n"
            "    high = len(arr) - 1\n"
            "    while low <= high:\n"
            "        mid = (low + high) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid - 1\n"
            "    return -1"
        ),
        "python_test": "print(binary_search([1, 3, 5, 7, 9], 7), binary_search([1, 3, 5, 7, 9], 2))",
        "java_call_candidates": ["binarySearch", "binary_search"],
        "java_args": ["(new int[]{1, 3, 5, 7, 9}, 7)", "(new int[]{1, 3, 5, 7, 9}, 2)"],
    },
    {
        "id": "05_string_palindrome",
        "category": "Strings",
        "python_code": (
            "def is_palindrome(s: str) -> bool:\n"
            "    left = 0\n"
            "    right = len(s) - 1\n"
            "    while left < right:\n"
            "        if s[left] != s[right]:\n"
            "            return False\n"
            "        left += 1\n"
            "        right -= 1\n"
            "    return True"
        ),
        "python_test": "print(str(is_palindrome('radar')).lower(), str(is_palindrome('hello')).lower())",
        "java_call_candidates": ["isPalindrome", "is_palindrome"],
        "java_args": ["(\"radar\")", "(\"hello\")"],
    },
    {
        "id": "06_collections_unique_count",
        "category": "Collections (Set/HashSet)",
        "python_code": (
            "def count_unique(nums: list[int]) -> int:\n"
            "    seen = set()\n"
            "    for x in nums:\n"
            "        seen.add(x)\n"
            "    return len(seen)"
        ),
        "python_test": "print(count_unique([1, 2, 2, 3, 3, 3]), count_unique([]))",
        "java_call_candidates": ["countUnique", "count_unique"],
        "java_args": ["(new int[]{1, 2, 2, 3, 3, 3})", "(new int[]{})"],
    },
    {
        "id": "07_oop_counter_class",
        "category": "Object-Oriented Programming",
        "python_code": (
            "class Counter:\n"
            "    def __init__(self, start: int):\n"
            "        self.value = start\n"
            "    def increment(self, step: int) -> int:\n"
            "        self.value += step\n"
            "        return self.value"
        ),
        "python_test": "c = Counter(10)\nprint(c.increment(5), c.increment(3))",
        "java_custom_main": (
            "Counter c = new Counter(10);\n"
            "System.out.println(c.increment(5) + \" \" + c.increment(3));"
        ),
    },
    {
        "id": "08_inheritance_shapes",
        "category": "Classes & Methods",
        "python_code": (
            "class Rectangle:\n"
            "    def __init__(self, width: int, height: int):\n"
            "        self.width = width\n"
            "        self.height = height\n"
            "    def area(self) -> int:\n"
            "        return self.width * self.height"
        ),
        "python_test": "r = Rectangle(4, 6)\nprint(r.area())",
        "java_custom_main": (
            "Rectangle r = new Rectangle(4, 6);\n"
            "System.out.println(r.area());"
        ),
    },
    {
        "id": "09_exception_handling",
        "category": "Exception Handling",
        "python_code": (
            "def safe_divide(a: int, b: int) -> int:\n"
            "    try:\n"
            "        return a // b\n"
            "    except ZeroDivisionError:\n"
            "        return -1"
        ),
        "python_test": "print(safe_divide(20, 4), safe_divide(10, 0))",
        "java_call_candidates": ["safeDivide", "safe_divide"],
        "java_args": ["(20, 4)", "(10, 0)"],
    },
    {
        "id": "10_dp_climbing_stairs",
        "category": "Algorithms / Dynamic Programming",
        "python_code": (
            "def climb_stairs(n: int) -> int:\n"
            "    if n <= 2:\n"
            "        return n\n"
            "    prev1 = 2\n"
            "    prev2 = 1\n"
            "    for _ in range(3, n + 1):\n"
            "        curr = prev1 + prev2\n"
            "        prev2 = prev1\n"
            "        prev1 = curr\n"
            "    return prev1"
        ),
        "python_test": "print(climb_stairs(2), climb_stairs(5), climb_stairs(8))",
        "java_call_candidates": ["climbStairs", "climb_stairs"],
        "java_args": ["(2)", "(5)", "(8)"],
    },
    {
        "id": "11_stdlib_gcd",
        "category": "Standard Library / Math",
        "python_code": (
            "def compute_gcd(a: int, b: int) -> int:\n"
            "    while b != 0:\n"
            "        a, b = b, a % b\n"
            "    return a"
        ),
        "python_test": "print(compute_gcd(48, 18), compute_gcd(100, 25))",
        "java_call_candidates": ["computeGcd", "compute_gcd", "gcd"],
        "java_args": ["(48, 18)", "(100, 25)"],
    },
    {
        "id": "12_edge_case_max_element",
        "category": "Edge Cases & Bounds",
        "python_code": (
            "def max_element(arr: list[int]) -> int:\n"
            "    if not arr:\n"
            "        return -1\n"
            "    best = arr[0]\n"
            "    for val in arr:\n"
            "        if val > best:\n"
            "            best = val\n"
            "    return best"
        ),
        "python_test": "print(max_element([3, 1, 9, 4]), max_element([]))",
        "java_call_candidates": ["maxElement", "max_element"],
        "java_args": ["(new int[]{3, 1, 9, 4})", "(new int[]{})"],
    },
]


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (e.g. P50, P95)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    low = int(pos)
    high = min(len(ordered) - 1, low + 1)
    weight = pos - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def unload_ollama_models() -> None:
    """Request Ollama to unload models from VRAM so cold-start latency is genuine."""
    for model_name in (settings.translator_model, settings.explainer_model):
        try:
            httpx.post(
                f"{settings.ollama_base_url}/api/generate",
                json={"model": model_name, "prompt": "", "keep_alive": 0},
                timeout=10.0,
            )
        except Exception:
            pass


def check_semantic_equivalence(
    case: dict[str, Any],
    translated_java: str,
) -> tuple[str, str]:
    """
    Run equivalent input/output tests against both the Python source and the
    translated Java code in an isolated temporary directory.
    Returns (status, detail) where status is one of:
    - "PASS": Compiled and stdout matched Python stdout exactly.
    - "FAIL": Compiled and executed, but stdout differed or threw a runtime exception.
    - "SKIP": Could not run harness (e.g. missing `java` binary or signature mismatch).
    """
    if shutil.which("javac") is None or shutil.which("java") is None:
        return "SKIP", "JDK (javac/java) not available on PATH"

    cls_name, _ = extract_java_class_name(translated_java)
    target_cls = cls_name or "Solution"

    custom_main: str | None = case.get("java_custom_main")
    if custom_main:
        main_body = custom_main
    else:
        candidates: list[str] = case.get("java_call_candidates", [])
        java_args: list[str] = case.get("java_args", [])
        if not candidates or not java_args:
            return "SKIP", "No Java call harness configured for case"

        matched_method = next((m for m in candidates if f" {m}(" in translated_java), None)
        if matched_method is None:
            return "SKIP", f"None of candidate method names {candidates} found in translated Java"

        exprs = ' + " " + '.join(
            f"new {target_cls}().{matched_method}{arg}"
            if "static " not in translated_java
            else f"{target_cls}.{matched_method}{arg}"
            for arg in java_args
        )
        main_body = f"System.out.println({exprs});"

    with tempfile.TemporaryDirectory(
        prefix="codepal_sem_",
        ignore_cleanup_errors=True,
    ) as tmp:
        py_script = f"{case['python_code']}\n{case['python_test']}\n"
        try:
            py_res = subprocess.run(
                [sys.executable, "-c", py_script],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
                cwd=tmp,
                env=_build_safe_subprocess_env(),
                creationflags=_WINDOWS_CREATE_NO_WINDOW,
            )
        except Exception as exc:
            return "FAIL", f"Python reference execution failed: {exc}"

        harness_code = (
            f"{translated_java}\n\n"
            f"class BenchmarkRunner {{\n"
            f"    public static void main(String[] args) {{\n"
            f"        {main_body}\n"
            f"    }}\n"
            f"}}\n"
        )
        java_path = os.path.join(tmp, f"{target_cls}.java")
        with open(java_path, "w", encoding="utf-8") as fh:
            fh.write(harness_code)

        try:
            comp = subprocess.run(
                ["javac", "-J-Xmx128m", "-proc:none", "-implicit:none", java_path],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                env=_build_safe_subprocess_env(),
                creationflags=_WINDOWS_CREATE_NO_WINDOW,
            )
            if comp.returncode != 0:
                return "SKIP", "Harness signature mismatch during javac compilation"

            run_res = subprocess.run(
                ["java", "-Xmx64m", "-cp", tmp, "BenchmarkRunner"],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                env=_build_safe_subprocess_env(),
                creationflags=_WINDOWS_CREATE_NO_WINDOW,
            )
            if run_res.returncode != 0:
                return "FAIL", f"Java runtime exception: {run_res.stderr.strip()}"

            py_out = py_res.stdout.strip()
            java_out = run_res.stdout.strip()
            if py_out == java_out:
                return "PASS", f"Output matched: {java_out}"
            return "FAIL", f"Output mismatch: Python='{py_out}' vs Java='{java_out}'"
        except Exception as exc:
            return "FAIL", f"Harness execution error: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CodePal scientific benchmark suite.")
    parser.add_argument("--runs", type=int, default=2, help="Number of warm runs per test case.")
    parser.add_argument(
        "--measure-cold-start",
        action="store_true",
        help="Explicitly unload models from Ollama VRAM before measuring cold-start latency.",
    )
    parser.add_argument(
        "--unsafe-allow-host-io-exec",
        action="store_true",
        help="UNSAFE: Execute AI-generated code directly on the host machine without Docker/VM isolation. Disabled by default for security.",
    )
    args = parser.parse_args()

    tracemalloc.start()
    pipeline = CodePalPipeline()
    pipeline.cache.clear()

    print(f"Platform: {platform.system()} {platform.release()} | Python {platform.python_version()}")
    print(f"Models: Translator={settings.translator_model} | Explainer={settings.explainer_model}")

    if args.measure_cold_start:
        print("Unloading models from Ollama VRAM for true cold-start measurement...")
        unload_ollama_models()

    t_cold = time.perf_counter()
    cold_res = pipeline.run(
        BENCHMARK_SUITE[0]["python_code"],
        source_language="Python",
        target_language="Java",
        include_explanation=True,
    )
    cold_start_ms = round((time.perf_counter() - t_cold) * 1000, 2)
    print(f"Cold-Start Total Latency: {cold_start_ms:.1f} ms (Compiled={cold_res.validation_passed})\n")

    t_cache = time.perf_counter()
    _ = pipeline.run(
        BENCHMARK_SUITE[0]["python_code"],
        source_language="Python",
        target_language="Java",
        include_explanation=True,
    )
    cache_hit_ms = round((time.perf_counter() - t_cache) * 1000, 3)

    full_latencies: list[float] = []
    trans_latencies: list[float] = []
    val_latencies: list[float] = []
    exp_latencies: list[float] = []
    compile_passed = 0
    compile_failed = 0
    total_evaluations = 0

    semantic_checked_ids: list[str] = []
    semantic_skipped_ids: list[str] = []
    semantic_passed_ids: list[str] = []
    semantic_failed_ids: list[str] = []

    for run_idx in range(1, args.runs + 1):
        print(f"--- Warm Run {run_idx}/{args.runs} ---")
        for case in BENCHMARK_SUITE:
            pipeline.cache.clear()
            res = pipeline.run(
                case["python_code"],
                source_language="Python",
                target_language="Java",
                include_explanation=True,
            )
            total_evaluations += 1
            if res.validation_passed:
                compile_passed += 1
            else:
                compile_failed += 1

            full_latencies.append(res.metrics_ms.get("total_ms", 0.0))
            trans_latencies.append(res.metrics_ms.get("translation_ms", 0.0))
            val_latencies.append(res.metrics_ms.get("validation_ms", 0.0))
            exp_latencies.append(res.metrics_ms.get("explanation_ms", 0.0))

            sem_status = "SKIP"
            sem_detail = "Not run on this pass"
            if run_idx == 1:
                if not args.unsafe_allow_host_io_exec:
                    sem_status = "SKIP"
                    sem_detail = "Host execution disabled by default (no Docker isolation; pass --unsafe-allow-host-io-exec)"
                    semantic_skipped_ids.append(case["id"])
                elif not res.validation_passed:
                    sem_status = "FAIL"
                    sem_detail = "Target code failed javac compilation"
                    semantic_checked_ids.append(case["id"])
                    semantic_failed_ids.append(case["id"])
                else:
                    sem_status, sem_detail = check_semantic_equivalence(case, res.translated_code)
                    if sem_status == "SKIP":
                        semantic_skipped_ids.append(case["id"])
                    elif sem_status == "PASS":
                        semantic_checked_ids.append(case["id"])
                        semantic_passed_ids.append(case["id"])
                    else:
                        semantic_checked_ids.append(case["id"])
                        semantic_failed_ids.append(case["id"])

            print(
                f"  [{case['id']}] Compile={'PASS' if res.validation_passed else 'FAIL'} | "
                f"Semantics={sem_status} ({sem_detail}) | "
                f"Total={res.metrics_ms.get('total_ms', 0):.1f}ms"
            )

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_cases = len(BENCHMARK_SUITE)
    checked_count = len(semantic_checked_ids)
    passed_count = len(semantic_passed_ids)

    report = {
        "cases_total": total_cases,
        "warm_runs_per_case": args.runs,
        "total_warm_evaluations": total_evaluations,
        "cold_start_ms": cold_start_ms,
        "cache_hit_ms": cache_hit_ms,
        "compilation_metrics": {
            "passed_count": compile_passed,
            "failed_count": compile_failed,
            "compilation_success_rate_pct": round((compile_passed / max(1, total_evaluations)) * 100, 2),
        },
        "semantic_equivalence_metrics": {
            "checked_count": checked_count,
            "skipped_count": len(semantic_skipped_ids),
            "passed_count": passed_count,
            "failed_count": len(semantic_failed_ids),
            "pass_rate_of_checked_pct": (
                round((passed_count / checked_count) * 100, 2) if checked_count > 0 else 0.0
            ),
            "strict_verified_success_rate_of_all_cases_pct": round(
                (passed_count / max(1, total_cases)) * 100, 2
            ),
            "checked_case_ids": semantic_checked_ids,
            "skipped_case_ids": semantic_skipped_ids,
            "passed_case_ids": semantic_passed_ids,
            "failed_case_ids": semantic_failed_ids,
        },
        "warm_total_latency_ms": {
            "avg": round(statistics.mean(full_latencies), 2),
            "p50_median": round(percentile(full_latencies, 50), 2),
            "p95": round(percentile(full_latencies, 95), 2),
            "min": round(min(full_latencies), 2),
            "max": round(max(full_latencies), 2),
        },
        "warm_stage_averages_ms": {
            "translation_avg_ms": round(statistics.mean(trans_latencies), 2),
            "validation_avg_ms": round(statistics.mean(val_latencies), 2),
            "explanation_avg_ms": round(statistics.mean(exp_latencies), 2),
        },
        "python_peak_heap_kb": round(peak_mem_bytes / 1024.0, 2),
    }

    print("\n=== Final Benchmark Summary ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

