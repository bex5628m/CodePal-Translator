"""CLI entry point for testing the CodePal Dual-SLM Translation Pipeline."""
from __future__ import annotations

import argparse
import sys

from codepal_core import CodePalPipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the CodePal translation pipeline from the command line."
    )
    parser.add_argument(
        "--source",
        choices=["Python", "Java"],
        default="Python",
        help="Source language (default: Python).",
    )
    parser.add_argument(
        "--target",
        choices=["Java", "Python"],
        default="Java",
        help="Target language (default: Java).",
    )
    parser.add_argument(
        "--no-explain",
        action="store_true",
        help="Skip the explanation step (equivalent to --explanation-mode none).",
    )
    parser.add_argument(
        "--explanation-mode",
        choices=["none", "short", "detailed"],
        default="short",
        help="Explanation depth mode (default: short for faster turnaround).",
    )
    args = parser.parse_args()

    effective_mode = "none" if args.no_explain else args.explanation_mode

    if args.source == "Python":
        sample_code = (
            "def calculate_factorial(n):\n"
            "    if n == 0:\n"
            "        return 1\n"
            "    else:\n"
            "        return n * calculate_factorial(n - 1)"
        )
    else:
        sample_code = (
            "public class Solution {\n"
            "    public static int calculateFactorial(int n) {\n"
            "        if (n <= 1) return 1;\n"
            "        return n * calculateFactorial(n - 1);\n"
            "    }\n"
            "}"
        )

    print(f"Translating the following code to {args.target}...\n")
    print(sample_code.strip())
    print("\n--- Starting Pipeline... This may take a moment depending on your GPU ---\n")

    pipeline = CodePalPipeline()
    try:
        result = pipeline.run(
            source_code=sample_code,
            source_language=args.source,
            target_language=args.target,
            include_explanation=effective_mode != "none",
            explanation_mode=effective_mode,
            validate_source=True,
        )
    except Exception as exc:
        print(f"[ERROR] Pipeline execution failed: {exc}", file=sys.stderr)
        return 1

    print(f"--- Translated {args.target} Code ---\n")
    print(result.translated_code)
    print(f"\n--- Validation Status: {'PASSED' if result.validation_passed else 'FAILED'} ---")
    print(result.validation_message)

    if result.explanation:
        print("\n--- Final Explanation ---\n")
        print(result.explanation)

    print(f"\n--- Timing Metrics (ms): {result.metrics_ms} ---")
    return 0 if result.validation_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
