"""
Dataset preparation and semantic verification script for CodePal QLoRA fine-tuning.
- Default output is `translator_train_python_java_cleaned.jsonl` so the original
  `translator_train_python_java.jsonl` is never overwritten automatically.
- Repairs all 5 defective upstream CodeFuseEval examples (`remove_Occ`, `sort_matrix`,
  `find_Volume`, `split_lowerstring`, `text_lowercase_underscore`).
- Classifies every example into one of 4 explicit verification tiers:
  1. VERIFIED_IO: Compiles AND passes executable Python-vs-Java I/O equivalence tests.
  2. HEURISTIC_PASSED: Compiles with javac and passes static heuristic checks, but
     has no automated I/O harness (semantic equivalence is unproven).
  3. UNVERIFIED_SYNTAX_ONLY: Passed Python AST and static heuristics only (javac not run).
  4. REJECTED: Failed AST parse, static heuristics, javac compilation, or I/O equivalence.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Literal

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from datasets import load_dataset

from codepal_core import (
    _build_safe_subprocess_env,
    extract_java_class_name,
    normalize_java_compilation_unit,
    validate_java_code,
)
from prompts import TRANSLATOR_SYSTEM_PROMPT

PROTECTED_ORIGINAL_DATASET = "translator_train_python_java.jsonl"
DEFAULT_CLEANED_OUTPUT = "translator_train_python_java_cleaned.jsonl"

VerificationTier = Literal[
    "VERIFIED_IO",
    "HEURISTIC_PASSED",
    "UNVERIFIED_SYNTAX_ONLY",
    "REJECTED",
]

_NON_PUBLIC_CLASS_PATTERN = re.compile(r"(?m)^(\s*)class\s+([A-Za-z_$][A-Za-z0-9_$]*)\b")
_WINDOWS_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

# Verified semantic replacements for the 5 broken upstream CodeFuseEval examples
SEMANTIC_REPAIR_OVERRIDES: dict[str, str] = {
    "def remove_Occ(": (
        "import java.util.*;\n\n"
        "public class RemoveOcc {\n"
        "    public static String removeOcc(String s, String ch) {\n"
        "        if (s == null || ch == null || ch.length() != 1) {\n"
        "            return s;\n"
        "        }\n"
        "        int first = s.indexOf(ch);\n"
        "        if (first != -1) {\n"
        "            s = s.substring(0, first) + s.substring(first + 1);\n"
        "        }\n"
        "        int last = s.lastIndexOf(ch);\n"
        "        if (last != -1) {\n"
        "            s = s.substring(0, last) + s.substring(last + 1);\n"
        "        }\n"
        "        return s;\n"
        "    }\n"
        "}"
    ),
    "def sort_matrix(": (
        "import java.util.*;\n\n"
        "public class SortMatrix {\n"
        "    private static long sumRow(List<Integer> row) {\n"
        "        if (row == null) {\n"
        "            return 0L;\n"
        "        }\n"
        "        long total = 0L;\n"
        "        for (Integer val : row) {\n"
        "            if (val != null) {\n"
        "                total += val.longValue();\n"
        "            }\n"
        "        }\n"
        "        return total;\n"
        "    }\n\n"
        "    public static List<List<Integer>> sortMatrix(List<List<Integer>> m) {\n"
        "        if (m == null) {\n"
        "            return null;\n"
        "        }\n"
        "        List<List<Integer>> res = new ArrayList<>(m);\n"
        "        res.sort((r1, r2) -> Long.compare(sumRow(r1), sumRow(r2)));\n"
        "        return res;\n"
        "    }\n"
        "}"
    ),
    "def find_Volume(": (
        "import java.util.*;\n\n"
        "public class FindVolume {\n"
        "    public static double findVolume(double l, double b, double h) {\n"
        "        return (l * b * h) / 2.0;\n"
        "    }\n"
        "}"
    ),
    "def split_lowerstring(": (
        "import java.util.*;\n"
        "import java.util.regex.*;\n\n"
        "public class SplitLowerstring {\n"
        "    public static List<String> splitLowerstring(String text) {\n"
        "        List<String> result = new ArrayList<>();\n"
        "        if (text == null) {\n"
        "            return result;\n"
        "        }\n"
        "        Matcher matcher = Pattern.compile(\"[a-z][^a-z]*\").matcher(text);\n"
        "        while (matcher.find()) {\n"
        "            result.add(matcher.group());\n"
        "        }\n"
        "        return result;\n"
        "    }\n"
        "}"
    ),
    "def text_lowercase_underscore(": (
        "import java.util.*;\n"
        "import java.util.regex.*;\n\n"
        "public class TextLowercaseUnderscore {\n"
        "    public static String textLowercaseUnderscore(String text) {\n"
        "        if (text != null && Pattern.compile(\"^[a-z]+_[a-z]+$\").matcher(text).find()) {\n"
        "            return \"Found a match!\";\n"
        "        }\n"
        "        return \"Not matched!\";\n"
        "    }\n"
        "}"
    ),
}

# Executable Python-vs-Java I/O equivalence harnesses for the repaired functions
IO_VERIFICATION_HARNESSES: dict[str, dict[str, str]] = {
    "def remove_Occ(": {
        "python_driver": (
            'print(remove_Occ("hello", "l"), remove_Occ("abcda", "a"), '
            'remove_Occ("PHP", "P"), remove_Occ("abaaada", "a"), '
            'remove_Occ("single", "s"), remove_Occ("none", "z"), '
            'remove_Occ("hello", "ll"), remove_Occ("", "a"))'
        ),
        "java_main_body": (
            'System.out.println('
            'RemoveOcc.removeOcc("hello", "l") + " " + '
            'RemoveOcc.removeOcc("abcda", "a") + " " + '
            'RemoveOcc.removeOcc("PHP", "P") + " " + '
            'RemoveOcc.removeOcc("abaaada", "a") + " " + '
            'RemoveOcc.removeOcc("single", "s") + " " + '
            'RemoveOcc.removeOcc("none", "z") + " " + '
            'RemoveOcc.removeOcc("hello", "ll") + " " + '
            'RemoveOcc.removeOcc("", "a"));'
        ),
    },
    "def sort_matrix(": {
        "python_driver": (
            "print(sort_matrix([[1, 2, 3], [2, 4, 5], [1, 1, 1]]))\n"
            "print(sort_matrix([[1, 2, 3], [-2, 4, -5], [1, -1, 1]]))\n"
            "print(sort_matrix([[10], [1, 2, 3]]))"
        ),
        "java_main_body": (
            "System.out.println(SortMatrix.sortMatrix(Arrays.asList("
            "Arrays.asList(1, 2, 3), Arrays.asList(2, 4, 5), Arrays.asList(1, 1, 1))));\n"
            "System.out.println(SortMatrix.sortMatrix(Arrays.asList("
            "Arrays.asList(1, 2, 3), Arrays.asList(-2, 4, -5), Arrays.asList(1, -1, 1))));\n"
            "System.out.println(SortMatrix.sortMatrix(Arrays.asList("
            "Arrays.asList(10), Arrays.asList(1, 2, 3))));"
        ),
    },
    "def find_Volume(": {
        "python_driver": (
            "print(f'{find_Volume(10, 8, 6):.2f} {find_Volume(3, 2, 2):.2f} "
            "{find_Volume(1, 2, 1):.2f} {find_Volume(1, 1, 1):.2f} "
            "{find_Volume(3, 3, 3):.2f} {find_Volume(0, 5, 5):.2f}')"
        ),
        "java_main_body": (
            'System.out.printf(Locale.US, "%.2f %.2f %.2f %.2f %.2f %.2f%n", '
            "FindVolume.findVolume(10, 8, 6), FindVolume.findVolume(3, 2, 2), "
            "FindVolume.findVolume(1, 2, 1), FindVolume.findVolume(1, 1, 1), "
            "FindVolume.findVolume(3, 3, 3), FindVolume.findVolume(0, 5, 5));"
        ),
    },
    "def split_lowerstring(": {
        "python_driver": (
            'print(split_lowerstring("AbCd"))\n'
            'print(split_lowerstring("Python"))\n'
            'print(split_lowerstring("Programming"))\n'
            'print(split_lowerstring("a1a!"))\n'
            'print(split_lowerstring("ABC"))\n'
            'print(split_lowerstring(""))'
        ),
        "java_main_body": (
            'System.out.println(formatList(SplitLowerstring.splitLowerstring("AbCd")));\n'
            'System.out.println(formatList(SplitLowerstring.splitLowerstring("Python")));\n'
            'System.out.println(formatList(SplitLowerstring.splitLowerstring("Programming")));\n'
            'System.out.println(formatList(SplitLowerstring.splitLowerstring("a1a!")));\n'
            'System.out.println(formatList(SplitLowerstring.splitLowerstring("ABC")));\n'
            'System.out.println(formatList(SplitLowerstring.splitLowerstring("")));'
        ),
    },
    "def text_lowercase_underscore(": {
        "python_driver": (
            'print(text_lowercase_underscore("aab_cbbbc"), '
            'text_lowercase_underscore("aab_Abbbc"), '
            'text_lowercase_underscore("Aaab_abbbc"), '
            'text_lowercase_underscore("hello"), '
            'text_lowercase_underscore("12345"), '
            'text_lowercase_underscore("a_b_c"), '
            'text_lowercase_underscore(""))'
        ),
        "java_main_body": (
            'System.out.println('
            'TextLowercaseUnderscore.textLowercaseUnderscore("aab_cbbbc") + " " + '
            'TextLowercaseUnderscore.textLowercaseUnderscore("aab_Abbbc") + " " + '
            'TextLowercaseUnderscore.textLowercaseUnderscore("Aaab_abbbc") + " " + '
            'TextLowercaseUnderscore.textLowercaseUnderscore("hello") + " " + '
            'TextLowercaseUnderscore.textLowercaseUnderscore("12345") + " " + '
            'TextLowercaseUnderscore.textLowercaseUnderscore("a_b_c") + " " + '
            'TextLowercaseUnderscore.textLowercaseUnderscore(""));'
        ),
    },
}


def protect_dataset_paths(
    output_path: str,
    overwrite: bool = False,
    protected_original: str = PROTECTED_ORIGINAL_DATASET,
) -> str:
    """
    Ensure the original dataset is never overwritten and warn/abort if the output
    file already exists without explicit `overwrite=True`.
    """
    abs_out = os.path.abspath(output_path)
    abs_orig = os.path.abspath(protected_original)

    if (
        abs_out == abs_orig
        or os.path.basename(abs_out) == os.path.basename(abs_orig)
        or abs_out == os.path.abspath(os.path.join(str(_PROJECT_ROOT), "datasets", protected_original))
    ):
        raise ValueError(
            f"Refusing to overwrite the protected original dataset '{protected_original}'. "
            f"Use '{DEFAULT_CLEANED_OUTPUT}' or another output filename."
        )

    if os.path.exists(abs_out):
        warnings.warn(
            f"Output dataset file '{output_path}' already exists.",
            UserWarning,
            stacklevel=2,
        )
        if not overwrite:
            raise FileExistsError(
                f"Output file '{output_path}' already exists. Pass --overwrite to replace it."
            )

    return output_path


def verify_pair_io_equivalence(py_code: str, java_code: str, harness: dict[str, str]) -> bool:
    """
    Execute both the Python function and the Java class against identical test inputs
    in an isolated temporary directory and compare their stdout streams.
    """
    if shutil.which("javac") is None or shutil.which("java") is None:
        return False

    cls_name, _ = extract_java_class_name(java_code)
    target_cls = cls_name or "Solution"

    with tempfile.TemporaryDirectory(
        prefix="codepal_io_verify_",
        ignore_cleanup_errors=True,
    ) as tmp:
        py_script = f"{py_code}\n\n{harness['python_driver']}\n"
        try:
            py_res = subprocess.run(
                [sys.executable, "-c", py_script],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                cwd=tmp,
                env=_build_safe_subprocess_env(),
                creationflags=_WINDOWS_CREATE_NO_WINDOW,
            )
            if py_res.returncode != 0:
                return False
        except Exception:
            return False

        java_driver = (
            f"{java_code}\n\n"
            "class IOVerifier {\n"
            "    private static String formatList(java.util.List<String> list) {\n"
            "        StringBuilder sb = new StringBuilder(\"[\");\n"
            "        for (int i = 0; i < list.size(); i++) {\n"
            "            if (i > 0) sb.append(\", \");\n"
            "            sb.append(\"'\").append(list.get(i)).append(\"'\");\n"
            "        }\n"
            "        return sb.append(\"]\").toString();\n"
            "    }\n"
            "    public static void main(String[] args) {\n"
            f"        {harness['java_main_body']}\n"
            "    }\n"
            "}\n"
        )
        java_path = os.path.join(tmp, f"{target_cls}.java")
        with open(java_path, "w", encoding="utf-8") as fh:
            fh.write(java_driver)

        try:
            comp = subprocess.run(
                [
                    "javac",
                    "-J-Xmx128m",
                    "-proc:none",
                    "-implicit:none",
                    "-encoding",
                    "UTF-8",
                    java_path,
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
                cwd=tmp,
                env=_build_safe_subprocess_env(),
                creationflags=_WINDOWS_CREATE_NO_WINDOW,
            )
            if comp.returncode != 0:
                return False

            run_res = subprocess.run(
                ["java", "-Xmx64m", "-cp", tmp, "IOVerifier"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                cwd=tmp,
                env=_build_safe_subprocess_env(),
                creationflags=_WINDOWS_CREATE_NO_WINDOW,
            )
            if run_res.returncode != 0:
                return False

            return py_res.stdout.strip() == run_res.stdout.strip()
        except Exception:
            return False


def evaluate_and_clean_pair(
    source_code: str,
    target_code: str,
    verify_javac: bool = False,
    verify_io: bool = False,
) -> tuple[str, str, VerificationTier]:
    """
    Validate Python source, apply semantic overrides for known defective CodeFuseEval rows,
    normalize the Java class declaration, and classify into an explicit VerificationTier:
    - 'VERIFIED_IO': Passed executable Python-vs-Java I/O equivalence tests (requires opt-in host execution).
    - 'HEURISTIC_PASSED': Passed AST, static heuristics, and javac compilation (semantics unproven).
    - 'UNVERIFIED_SYNTAX_ONLY': Passed AST and static heuristics only (javac not run).
    - 'REJECTED': Failed AST, static heuristics, javac compilation, or I/O equivalence.

    NOTE: verify_io defaults to False because Docker/VM container isolation is not
    present on the Windows host. Untrusted dataset code should not be executed without
    isolated sandbox environments.
    """
    py_clean = (source_code or "").replace("\r\n", "\n").strip()
    if not py_clean:
        return "", "", "REJECTED"

    try:
        ast.parse(py_clean)
    except SyntaxError:
        return py_clean, target_code, "REJECTED"

    matched_prefix: str | None = None
    java_clean: str | None = None

    for prefix, repaired_java in SEMANTIC_REPAIR_OVERRIDES.items():
        if prefix in py_clean:
            matched_prefix = prefix
            java_clean = repaired_java
            break

    if java_clean is None:
        raw_java = (target_code or "").replace("\r\n", "\n").strip()
        if not raw_java:
            return py_clean, "", "REJECTED"
        if "public class " not in raw_java:
            raw_java = _NON_PUBLIC_CLASS_PATTERN.sub(r"\1public class \2", raw_java, count=1)
        java_clean = normalize_java_compilation_unit(raw_java)

        # Static semantic defect heuristics for general CodeFuseEval rows:
        # 1. If Python uses regex '_' pattern matching, Java target must not omit '_'
        if "re.search" in py_clean and "_" in py_clean and "_" not in java_clean:
            return py_clean, java_clean, "REJECTED"

        # 2. Repair buggy List.remove(temp) inside loop accumulation
        if "result.remove(temp);" in java_clean and "result.size() - 1" in java_clean:
            java_clean = java_clean.replace(
                "result.remove(temp);", "result.remove(result.size() - 1);"
            )

        # 3. Flag suspicious unused lastIndex variable in substring removal
        if "int lastIndex =" in java_clean and java_clean.count("lastIndex") == 1:
            return py_clean, java_clean, "REJECTED"

    has_jdk = shutil.which("javac") is not None and shutil.which("java") is not None

    # If an executable I/O verification harness exists for this function, run it when JDK is present
    if verify_io and matched_prefix in IO_VERIFICATION_HARNESSES and has_jdk:
        harness = IO_VERIFICATION_HARNESSES[matched_prefix]
        if verify_pair_io_equivalence(py_clean, java_clean, harness):
            return py_clean, java_clean, "VERIFIED_IO"
        return py_clean, java_clean, "REJECTED"

    if verify_javac and shutil.which("javac") is not None:
        ok, _ = validate_java_code(java_clean, auto_wrap_bare_methods=False)
        if not ok:
            return py_clean, java_clean, "REJECTED"
        return py_clean, java_clean, "HEURISTIC_PASSED"

    return py_clean, java_clean, "UNVERIFIED_SYNTAX_ONLY"


def clean_and_repair_pair(source_code: str, target_code: str) -> tuple[str, str, bool]:
    """
    Backward-compatible helper returning (cleaned_python, cleaned_java, is_accepted).
    Note: Use `evaluate_and_clean_pair()` for granular 4-tier verification status.
    """
    py_clean, java_clean, tier = evaluate_and_clean_pair(
        source_code, target_code, verify_javac=False, verify_io=False
    )
    return py_clean, java_clean, tier != "REJECTED"


def get_user_prompt(source_code: str, target_language: str = "Java") -> str:
    return f"Translate the following code to {target_language}:\n\n{source_code}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare, repair, and validate CodePal training JSONL data safely."
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_CLEANED_OUTPUT,
        help=f"Output JSONL filename (default: {DEFAULT_CLEANED_OUTPUT}). Never overwrites {PROTECTED_ORIGINAL_DATASET}.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting the output file if it already exists (still blocks overwriting the original dataset).",
    )
    parser.add_argument(
        "--verify-javac",
        action="store_true",
        help="Compile every candidate Java target with javac and drop rows that fail compilation.",
    )
    parser.add_argument(
        "--only-verified-io",
        action="store_true",
        help="Write ONLY rows that passed executable Python-vs-Java I/O equivalence verification (requires --unsafe-allow-host-io-exec).",
    )
    parser.add_argument(
        "--unsafe-allow-host-io-exec",
        action="store_true",
        help="UNSAFE: Allow running executable I/O test vectors on the host OS. Disabled by default due to lack of container/VM isolation.",
    )
    parser.add_argument(
        "--include-reverse",
        action="store_true",
        help="Also generate reverse (Java -> Python) training pairs for bidirectional capability.",
    )
    args = parser.parse_args()

    if args.only_verified_io and not args.unsafe_allow_host_io_exec:
        raise ValueError(
            "--only-verified-io requires --unsafe-allow-host-io-exec because executing untrusted "
            "dataset code on the host machine is disabled by default for security."
        )

    output_file = protect_dataset_paths(args.output, overwrite=args.overwrite)

    print("Loading dataset: codefuse-ai/CodeFuseEval (codeTrans_python_to_java)")
    ds = load_dataset(
        "json",
        data_files="hf://datasets/codefuse-ai/CodeFuseEval/data/code_trans/codeTrans_python_to_java.jsonl",
    )

    train_data = ds["train"]
    tier_counts: dict[str, int] = {
        "VERIFIED_IO": 0,
        "HEURISTIC_PASSED": 0,
        "UNVERIFIED_SYNTAX_ONLY": 0,
        "REJECTED": 0,
    }
    written_lines = 0

    with open(output_file, "w", encoding="utf-8") as fh:
        for row in train_data:
            py_src, java_tgt, tier = evaluate_and_clean_pair(
                row["prompt"],
                row["canonical_solution"],
                verify_javac=args.verify_javac,
                verify_io=args.unsafe_allow_host_io_exec,
            )
            tier_counts[tier] += 1

            if tier == "REJECTED":
                continue
            if args.only_verified_io and tier != "VERIFIED_IO":
                continue

            chatml_py_to_java: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": TRANSLATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": get_user_prompt(py_src, target_language="Java")},
                    {"role": "assistant", "content": java_tgt},
                ],
                "verification_tier": tier,
            }
            json_line = json.dumps(chatml_py_to_java, ensure_ascii=False)
            if written_lines == 0:
                print("\n--- First Cleaned JSONL Line ---")
                print(json_line)
                print("--------------------------------\n")
            fh.write(json_line + "\n")
            written_lines += 1

            if args.include_reverse:
                chatml_java_to_py: dict[str, Any] = {
                    "messages": [
                        {"role": "system", "content": TRANSLATOR_SYSTEM_PROMPT},
                        {"role": "user", "content": get_user_prompt(java_tgt, target_language="Python")},
                        {"role": "assistant", "content": py_src},
                    ],
                    "verification_tier": tier,
                }
                fh.write(json.dumps(chatml_java_to_py, ensure_ascii=False) + "\n")
                written_lines += 1

    print("\n--- Data Preparation Summary ---")
    print(f"Protected Original Dataset : {PROTECTED_ORIGINAL_DATASET} (Untouched)")
    print(f"Cleaned Output Saved To    : {output_file}")
    print(f"Total JSONL Lines Written  : {written_lines}")
    print("Verification Tier Breakdown:")
    for k, v in tier_counts.items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
