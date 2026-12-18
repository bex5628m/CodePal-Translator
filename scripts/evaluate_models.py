"""
Empirical model evaluation script comparing rosetta-translator, llama3.2:3b, and qwen2.5-coder:1.5b.
Evaluates translation and explanation separately using identical test inputs.
Generates empirical comparison metrics without modifying production configurations.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from codepal_core import (
    normalize_java_compilation_unit,
    sanitize_code_output,
    validate_java_code,
    validate_python_code,
)
from config import settings
from prompts import (
    BIDIRECTIONAL_TRANSLATOR_PROMPT,
    EXPLAINER_PROMPT,
    SHORT_EXPLAINER_PROMPT,
    TRANSLATOR_PROMPT,
)

EVALUATION_INPUTS: list[dict[str, str]] = [
    {
        "id": "py_factorial",
        "source_lang": "Python",
        "target_lang": "Java",
        "code": (
            "def factorial(n: int) -> int:\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)"
        ),
    },
    {
        "id": "py_palindrome",
        "source_lang": "Python",
        "target_lang": "Java",
        "code": (
            "def is_palindrome(s: str) -> bool:\n"
            "    return s == s[::-1]"
        ),
    },
    {
        "id": "java_multiply",
        "source_lang": "Java",
        "target_lang": "Python",
        "code": (
            "public class Solution {\n"
            "    public static int multiply(int a, int b) {\n"
            "        return a * b;\n"
            "    }\n"
            "}"
        ),
    },
]

CANDIDATE_TRANSLATORS = [
    "rosetta-translator",
    "qwen2.5-coder:1.5b",
    "llama3.2:3b",
]

CANDIDATE_EXPLAINERS = [
    "llama3.2:3b",
    "qwen2.5-coder:1.5b",
]


def evaluate_model_translation(model_name: str) -> dict[str, Any]:
    print(f"\n--- Evaluating Translation: {model_name} ---")
    llm = ChatOllama(
        model=model_name,
        base_url=settings.ollama_base_url,
        temperature=0.0,
        num_predict=settings.max_tokens_translation,
        keep_alive="5m",
    )
    chain_strict = TRANSLATOR_PROMPT | llm | StrOutputParser()
    chain_bidir = BIDIRECTIONAL_TRANSLATOR_PROMPT | llm | StrOutputParser()

    latencies: list[float] = []
    compilation_passes = 0
    raw_clean_outputs = 0
    case_results = []

    for item in EVALUATION_INPUTS:
        t0 = time.perf_counter()
        payload = {
            "source_code": item["code"],
            "source_language": item["source_lang"],
            "target_language": item["target_lang"],
        }
        try:
            if item["source_lang"] == "Python" and item["target_lang"] == "Java":
                raw_out = chain_strict.invoke(payload)
            else:
                raw_out = chain_bidir.invoke(payload)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(elapsed_ms)

            # Check if output contains markdown code fence formatting (adherence to prompt rule 5)
            has_fences = "```" in raw_out
            if not has_fences:
                raw_clean_outputs += 1

            cleaned = sanitize_code_output(raw_out)
            if item["target_lang"] == "Java":
                normalized = normalize_java_compilation_unit(cleaned)
                ok, msg = validate_java_code(normalized, auto_wrap_bare_methods=False)
            else:
                ok, msg = validate_python_code(cleaned)

            if ok:
                compilation_passes += 1

            case_results.append({
                "case_id": item["id"],
                "passed": ok,
                "has_fences": has_fences,
                "latency_ms": elapsed_ms,
                "preview": cleaned[:100].replace("\n", " "),
            })
            print(f"  [{item['id']}] Compiled={'PASS' if ok else 'FAIL'} | Fences={has_fences} | Time={elapsed_ms:.1f}ms")
        except Exception as exc:
            case_results.append({
                "case_id": item["id"],
                "passed": False,
                "error": str(exc),
            })
            print(f"  [{item['id']}] ERROR: {exc}")

    return {
        "model": model_name,
        "cases_evaluated": len(EVALUATION_INPUTS),
        "compilation_passed": compilation_passes,
        "compilation_rate_pct": round((compilation_passes / max(1, len(EVALUATION_INPUTS))) * 100, 1),
        "raw_clean_output_rate_pct": round((raw_clean_outputs / max(1, len(EVALUATION_INPUTS))) * 100, 1),
        "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "details": case_results,
    }


def evaluate_model_explanation(model_name: str, mode: str) -> dict[str, Any]:
    print(f"\n--- Evaluating Explanation: {model_name} (Mode: {mode}) ---")
    max_tokens = settings.max_tokens_explanation_short if mode == "short" else settings.max_tokens_explanation
    llm = ChatOllama(
        model=model_name,
        base_url=settings.ollama_base_url,
        temperature=0.0 if mode == "short" else 0.2,
        num_predict=max_tokens,
        keep_alive="5m",
    )
    prompt_template = SHORT_EXPLAINER_PROMPT if mode == "short" else EXPLAINER_PROMPT
    chain = prompt_template | llm | StrOutputParser()

    sample = EVALUATION_INPUTS[0]
    payload = {
        "original_code": sample["code"],
        "translated_code": "public class Solution { public static int factorial(int n) { if (n <= 1) return 1; return n * factorial(n - 1); } }",
        "source_language": "Python",
        "target_language": "Java",
    }

    t0 = time.perf_counter()
    out = chain.invoke(payload)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    word_count = len(out.split())

    print(f"  Time: {elapsed_ms:.1f}ms | Words: {word_count} | Preview: {out[:120].replace(chr(10), ' ')}...")
    return {
        "model": model_name,
        "mode": mode,
        "latency_ms": elapsed_ms,
        "word_count": word_count,
        "preview": out[:200],
    }


def main() -> None:
    print("==================================================")
    print("CodePal Model Evaluation: Translation & Explanation")
    print("==================================================")

    translation_results = []
    for model in CANDIDATE_TRANSLATORS:
        res = evaluate_model_translation(model)
        translation_results.append(res)

    explanation_results = []
    for model in CANDIDATE_EXPLAINERS:
        for mode in ("short", "detailed"):
            res = evaluate_model_explanation(model, mode)
            explanation_results.append(res)

    report = {
        "translation_comparison": translation_results,
        "explanation_comparison": explanation_results,
    }

    print("\n\n=== FINAL MODEL EVALUATION REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

