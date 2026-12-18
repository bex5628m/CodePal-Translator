"""Core validation, lexical sanitization, caching, and LLM orchestration for CodePal."""
from __future__ import annotations

import ast
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import BoundedSemaphore, Lock
from typing import Any, Callable, Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from config import Settings, settings
from prompts import (
    BIDIRECTIONAL_TRANSLATOR_PROMPT,
    EXPLAINER_PROMPT,
    SHORT_EXPLAINER_PROMPT,
    TRANSLATOR_PROMPT,
)

logger = logging.getLogger("codepal.core")

SupportedLanguage = Literal["Java", "Python"]
ExplanationMode = Literal["none", "short", "detailed"]

_FENCE_PATTERN = re.compile(
    r"^\s*```(?:java|python|py|jav)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_INLINE_FENCE_BLOCK = re.compile(
    r"```(?:java|python|py|jav)?\s*\n(.*?)\n?\s*```",
    re.DOTALL | re.IGNORECASE,
)
_VALID_JAVA_IDENTIFIER = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*$")
_TOP_LEVEL_TYPE_DECL = re.compile(
    r"\b(?:(public)\s+)?(?:(?:final|abstract|sealed|non-sealed|strictfp)\s+)*"
    r"(class|interface|enum|record)\s+([A-Za-z_$][A-Za-z0-9_$]*)"
)

MAX_NESTING_DEPTH = 64
_WINDOWS_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


@dataclass
class JavaTypeDeclaration:
    """Represents a top-level Java type declaration discovered at brace depth 0."""

    name: str
    kind: str
    is_public: bool
    start_offset: int
    public_keyword_span: tuple[int, int] | None = None


@dataclass
class LanguageBoundaryWarning:
    """Pre-flight warning for constructs exhibiting cross-language semantic divergence or incompatibility."""

    feature: str
    classification: Literal["UNSUPPORTED", "ALTERNATIVE_AVAILABLE"]
    message: str
    detail: str
    line_number: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "classification": self.classification,
            "message": self.message,
            "detail": self.detail,
            "line_number": self.line_number,
        }


@dataclass
class TranslationResult:
    """Standardized result object returned by the CodePal pipeline."""

    status: Literal["success", "error"]
    source_language: SupportedLanguage
    target_language: SupportedLanguage
    source_code: str
    translated_code: str
    validation_passed: bool
    validation_message: str
    explanation: str | None = None
    explanation_mode: ExplanationMode = "detailed"
    error_message: str | None = None
    cache_hit: bool = False
    fallback_used: bool = False
    metrics_ms: dict[str, float | None] = field(default_factory=dict)
    boundary_warnings: list[dict[str, Any]] = field(default_factory=list)


def sanitize_code_output(raw_output: str) -> str:
    """
    Strip accidental Markdown code fences, conversational wrapper text,
    or trailing conversational notes while preserving raw code outputs.
    """
    if not raw_output:
        return ""
    cleaned = raw_output.replace("\x00", "").strip()

    full_match = _FENCE_PATTERN.match(cleaned)
    if full_match:
        return full_match.group(1).strip()

    block_match = _INLINE_FENCE_BLOCK.search(cleaned)
    if block_match:
        return block_match.group(1).strip()

    # Strip conversational lead-in lines (e.g., "Here is the translated Python code:" or "Sure, here is...")
    lines = cleaned.splitlines()
    if lines:
        lower_first = lines[0].strip().lower().rstrip(":")
        if any(lower_first.startswith(p) for p in (
            "here is the", "here's the", "below is the", "translated code", "sure, here", "sure! here", "certainly", "the translated"
        )):
            cleaned = "\n".join(lines[1:]).strip()

    # Strip accidental unclosed fence markers or trailing backticks
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:java|python|py|jav)?\s*", "", cleaned, flags=re.IGNORECASE).strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()

    return cleaned


def _scan_java_source(java_code: str) -> tuple[str, int, list[JavaTypeDeclaration]]:
    """
    Single-pass lexical scanner for Java source code.
    Simultaneously:
    1. Replaces comments (// and /* */), string literals ("..."), and char literals ('...')
       with spaces of identical length so character offsets remain exact.
    2. Tracks brace depth '{' and '}' to measure maximum nesting depth and identify
       ONLY top-level (brace_depth == 0) class/interface/enum/record declarations.
    """
    n = len(java_code)
    out = list(java_code)
    i = 0
    brace_depth = 0
    max_depth = 0
    top_level_segments: list[tuple[int, int]] = []
    seg_start = 0

    while i < n:
        ch = java_code[i]
        nxt = java_code[i + 1] if i + 1 < n else ""

        # Line comment //
        if ch == "/" and nxt == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and java_code[i] != "\n":
                out[i] = " "
                i += 1
            continue

        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if java_code[i] == "*" and (i + 1 < n and java_code[i + 1] == "/"):
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if java_code[i] != "\n":
                    out[i] = " "
                i += 1
            continue

        # String literal "..."
        if ch == '"':
            out[i] = " "
            i += 1
            while i < n:
                if java_code[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    continue
                if java_code[i] == '"':
                    out[i] = " "
                    i += 1
                    break
                if java_code[i] != "\n":
                    out[i] = " "
                i += 1
            continue

        # Character literal '...'
        if ch == "'":
            out[i] = " "
            i += 1
            while i < n:
                if java_code[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    continue
                if java_code[i] == "'":
                    out[i] = " "
                    i += 1
                    break
                if java_code[i] != "\n":
                    out[i] = " "
                i += 1
            continue

        # Track brace depth outside comments/strings
        if ch == "{":
            if brace_depth == 0 and i > seg_start:
                top_level_segments.append((seg_start, i))
            brace_depth += 1
            if brace_depth > max_depth:
                max_depth = brace_depth
            out[i] = " "
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            out[i] = " "
            if brace_depth == 0:
                seg_start = i + 1

        i += 1

    if brace_depth == 0 and seg_start < n:
        top_level_segments.append((seg_start, n))

    masked = "".join(out)
    declarations: list[JavaTypeDeclaration] = []

    for start_idx, end_idx in top_level_segments:
        segment = masked[start_idx:end_idx]
        for match in _TOP_LEVEL_TYPE_DECL.finditer(segment):
            is_pub = match.group(1) == "public"
            kind = match.group(2)
            name = match.group(3)
            if not _VALID_JAVA_IDENTIFIER.match(name):
                continue
            pub_span = (
                (start_idx + match.start(1), start_idx + match.end(1))
                if is_pub
                else None
            )
            declarations.append(
                JavaTypeDeclaration(
                    name=name,
                    kind=kind,
                    is_public=is_pub,
                    start_offset=start_idx + match.start(),
                    public_keyword_span=pub_span,
                )
            )

    return masked, max_depth, declarations


def extract_java_class_name(java_code: str) -> tuple[str | None, bool]:
    """
    Extract the primary top-level class/interface/enum/record name from Java code.
    Ignores comments, string literals, and nested/inner classes (brace_depth > 0).
    Returns (class_name, has_top_level_type_declaration).
    """
    if not java_code or not java_code.strip():
        return None, False

    _, _, declarations = _scan_java_source(java_code)
    if not declarations:
        return None, False

    for decl in declarations:
        if decl.is_public:
            return decl.name, True

    return declarations[0].name, True


def normalize_java_compilation_unit(
    java_code: str,
    default_class: str = "Solution",
) -> str:
    """
    Prepare Java code so it can be compiled as a single `.java` unit:
    1. Strips Markdown fences.
    2. If no top-level type declaration exists (bare method(s)), wraps in `public class Solution`.
    3. If multiple top-level `public` types exist in a single snippet, keeps `public` on the
       primary class (preferring `Main` or `Solution`, or the first public class) and demotes
       secondary top-level `public` modifiers to package-private so `javac` succeeds.
    """
    cleaned = sanitize_code_output(java_code)
    if not cleaned:
        return ""

    _, _, declarations = _scan_java_source(cleaned)

    if not declarations:
        lines = cleaned.splitlines()
        import_lines: list[str] = []
        body_lines: list[str] = []

        for line in lines:
            stripped_line = line.strip()
            if stripped_line.startswith("import ") or stripped_line.startswith("package "):
                import_lines.append(line)
            else:
                body_lines.append(f"    {line}" if line.strip() else "")

        if not any("java.util" in imp for imp in import_lines):
            import_lines.insert(0, "import java.util.*;")

        imports_block = "\n".join(import_lines)
        body_block = "\n".join(body_lines)
        return f"{imports_block}\n\npublic class {default_class} {{\n{body_block}\n}}\n"

    public_decls = [d for d in declarations if d.is_public and d.public_keyword_span is not None]
    if len(public_decls) > 1:
        preferred = next(
            (d for d in public_decls if d.name in {"Main", "Solution"}),
            public_decls[0],
        )
        chars = list(cleaned)
        for decl in reversed(public_decls):
            if decl is preferred or decl.public_keyword_span is None:
                continue
            p_start, p_end = decl.public_keyword_span
            if p_end < len(chars) and chars[p_end] == " ":
                p_end += 1
            del chars[p_start:p_end]
        cleaned = "".join(chars)

    return cleaned


def ensure_java_class_wrapper(java_code: str, default_class: str = "Solution") -> str:
    """Alias for backward compatibility that normalizes bare methods and multi-class units."""
    return normalize_java_compilation_unit(java_code, default_class=default_class)


def sanitize_compiler_output(stderr: str, temp_dir: str) -> str:
    """Redact host temporary directory paths from compiler stderr output."""
    if not stderr:
        return "Unknown compilation error."
    abs_temp = os.path.abspath(temp_dir)
    redacted = (
        stderr.replace(abs_temp + os.sep, "")
        .replace(abs_temp, "")
        .replace(temp_dir + os.sep, "")
        .replace(temp_dir, "")
    )
    norm_temp = abs_temp.replace("\\", "/")
    redacted = redacted.replace(norm_temp + "/", "").replace(norm_temp, "")
    return redacted.strip()


def _build_safe_subprocess_env() -> dict[str, str]:
    """
    Construct a minimal, scrubbed environment for subprocess execution on both Windows and POSIX.
    Preserves required Windows OS/Winsock/DLL variables while stripping user secrets and
    blocking JAVA_TOOL_OPTIONS / CLASSPATH injection.
    """
    allowed_keys = (
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "APPDATA",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "HOME",
        "LANG",
        "LC_ALL",
    )
    safe_env = {k: os.environ[k] for k in allowed_keys if k in os.environ}
    safe_env["JAVA_TOOL_OPTIONS"] = ""
    safe_env["_JAVA_OPTIONS"] = ""
    safe_env["JDK_JAVA_OPTIONS"] = ""
    safe_env["CLASSPATH"] = ""
    return safe_env


def detect_incomplete_output(code: str, language: SupportedLanguage) -> tuple[bool, str]:
    """
    Detect whether generated code was truncated prematurely (e.g., token exhaustion,
    unclosed comment blocks, unbalanced braces, or unclosed string literals).
    """
    if not code or not code.strip():
        return True, "Code output is completely empty."

    stripped = code.strip()

    # Detect unclosed C-style / Javadoc block comments (/* or /** without closing */)
    comment_open = stripped.rfind("/*")
    comment_close = stripped.rfind("*/")
    if comment_open != -1 and (comment_close == -1 or comment_close < comment_open):
        return True, "Unclosed block comment or Javadoc docstring (generation truncated mid-comment)."

    # Detect unclosed Python triple quotes
    if stripped.count('"""') % 2 != 0:
        return True, 'Unclosed triple-quote docstring (""").'
    if stripped.count("'''") % 2 != 0:
        return True, "Unclosed triple-quote docstring (''')."

    if language == "Java":
        # Check brace balance using lexical scan
        open_b = stripped.count("{")
        close_b = stripped.count("}")
        if open_b > close_b:
            return True, f"Unclosed curly braces in Java declaration ({open_b} open vs {close_b} close)."
        last_line = stripped.splitlines()[-1].strip() if stripped.splitlines() else ""
        if last_line.endswith(("=", "+", "-", "*", "/", "(", ",", "->")):
            return True, f"Code terminates abruptly on incomplete token: '{last_line[-1]}'."
    elif language == "Python":
        last_line = stripped.splitlines()[-1].strip() if stripped.splitlines() else ""
        if last_line.endswith(("=", "+", "-", "*", "/", "(", ",", "->")):
            return True, f"Python code terminates abruptly on incomplete token: '{last_line[-1]}'."
        try:
            ast.parse(stripped)
        except SyntaxError as e:
            msg_str = str(e).lower()
            if any(term in msg_str for term in ("unexpected eof", "was never closed", "expected an indented block")):
                return True, f"Python code truncated prematurely: {e.msg} at line {e.lineno}."

    return False, "Complete"


def analyze_language_boundaries(
    source_code: str,
    source_language: SupportedLanguage,
    target_language: SupportedLanguage,
) -> list[LanguageBoundaryWarning]:
    """
    Perform safe AST and lexical pre-flight analysis to detect language boundary constructs
    and distinguish unsupported constructs from constructs with viable adaptation strategies.
    """
    warnings: list[LanguageBoundaryWarning] = []
    if not source_code or not source_code.strip():
        return warnings

    if source_language == "Python" and target_language == "Java":
        try:
            tree = ast.parse(source_code)
        except Exception:
            return warnings

        for node in ast.walk(tree):
            # 1. Multiple Inheritance (Unsupported in Java)
            if isinstance(node, ast.ClassDef):
                if len(node.bases) > 1:
                    warnings.append(
                        LanguageBoundaryWarning(
                            feature="Multiple Inheritance",
                            classification="UNSUPPORTED",
                            message=f"Class '{node.name}' declares multiple base classes ({len(node.bases)}).",
                            detail="Java supports single class inheritance only. Secondary base classes must be refactored into interfaces with default methods or composed as member fields.",
                            line_number=getattr(node, "lineno", None),
                        )
                    )

            # 2. Dynamic Attribute Injection / Monkey-Patching (Unsupported in Java)
            elif isinstance(node, ast.Call):
                func_name = None
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr

                if func_name in ("setattr", "delattr"):
                    warnings.append(
                        LanguageBoundaryWarning(
                            feature="Dynamic Attribute Injection",
                            classification="UNSUPPORTED",
                            message=f"Dynamic attribute mutation via '{func_name}()' detected.",
                            detail="Statically compiled Java requires explicit field declarations; runtime attribute injection is unsupported without reflection or dynamic proxies.",
                            line_number=getattr(node, "lineno", None),
                        )
                    )
                elif func_name in ("eval", "exec"):
                    warnings.append(
                        LanguageBoundaryWarning(
                            feature="Dynamic Code Execution",
                            classification="UNSUPPORTED",
                            message=f"Dynamic code evaluation via '{func_name}()' detected.",
                            detail="Dynamic eval/exec execution cannot be directly mapped to compiled Java bytecode.",
                            line_number=getattr(node, "lineno", None),
                        )
                    )

            # 3. Negative Floor Division (Alternative Implementation Available)
            elif isinstance(node, ast.FloorDiv):
                warnings.append(
                    LanguageBoundaryWarning(
                        feature="Negative Floor Division",
                        classification="ALTERNATIVE_AVAILABLE",
                        message="Python floor division operator ('//') detected.",
                        detail="Python '//' floors toward negative infinity (-7 // 2 == -4) while Java '/' truncates toward zero (-7 / 2 == -3). Use Math.floorDiv(a, b) in Java for negative operands.",
                        line_number=getattr(node, "lineno", None),
                    )
                )

            # 4. Negative Indexing / Slicing (Alternative Implementation Available)
            elif isinstance(node, ast.Subscript):
                is_neg = False
                slice_node = node.slice
                if isinstance(slice_node, ast.UnaryOp) and isinstance(slice_node.op, ast.USub):
                    is_neg = True
                elif isinstance(slice_node, ast.Slice):
                    if (isinstance(slice_node.lower, ast.UnaryOp) and isinstance(slice_node.lower.op, ast.USub)) or \
                       (isinstance(slice_node.upper, ast.UnaryOp) and isinstance(slice_node.upper.op, ast.USub)):
                        is_neg = True
                if is_neg:
                    warnings.append(
                        LanguageBoundaryWarning(
                            feature="Negative Indexing",
                            classification="ALTERNATIVE_AVAILABLE",
                            message="Negative array/string index or slice detected.",
                            detail="Java arrays and strings throw IndexOutOfBoundsException on negative indices. Use length - offset calculation.",
                            line_number=getattr(node, "lineno", None),
                        )
                    )

            # 5. For-Else / While-Else Loop (Alternative Implementation Available)
            elif isinstance(node, (ast.For, ast.While)):
                if node.orelse:
                    warnings.append(
                        LanguageBoundaryWarning(
                            feature="For-Else Loop Construct",
                            classification="ALTERNATIVE_AVAILABLE",
                            message="Loop with 'else' clause detected.",
                            detail="Java lacks native loop 'else' clauses. An explicit boolean flag or early return must be used.",
                            line_number=getattr(node, "lineno", None),
                        )
                    )

            # 6. Collections Defaultdict (Alternative Implementation Available)
            elif isinstance(node, ast.Name) and node.id == "defaultdict":
                warnings.append(
                    LanguageBoundaryWarning(
                        feature="collections.defaultdict",
                        classification="ALTERNATIVE_AVAILABLE",
                        message="Usage of 'defaultdict' detected.",
                        detail="Java Map implementations do not auto-instantiate missing keys on access. Use Map.computeIfAbsent() instead.",
                        line_number=getattr(node, "lineno", None),
                    )
                )

    elif source_language == "Java" and target_language == "Python":
        # Check for checked exceptions
        for line_no, line in enumerate(source_code.splitlines(), start=1):
            if re.search(r"\bthrows\s+[A-Za-z0-9_,\s]+", line):
                warnings.append(
                    LanguageBoundaryWarning(
                        feature="Checked Exceptions",
                        classification="ALTERNATIVE_AVAILABLE",
                        message="Java checked exception declaration ('throws') detected.",
                        detail="Python does not enforce checked exception declarations. All exceptions are raised and caught dynamically at runtime.",
                        line_number=line_no,
                    )
                )
                break

    return warnings


def validate_python_code(python_code: str) -> tuple[bool, str]:
    """
    Validate Python syntax safely using AST parsing and bytecode compilation
    without executing untrusted code.
    """
    if "\x00" in (python_code or ""):
        return False, "Python code contains invalid null bytes."

    cleaned = sanitize_code_output(python_code)
    if not cleaned:
        return False, "Python code is empty."

    is_inc, inc_msg = detect_incomplete_output(cleaned, "Python")
    if is_inc:
        return False, f"Incomplete Python code detected: {inc_msg}"

    if len(cleaned.splitlines()) > settings.max_input_lines:
        return False, f"Python code exceeds maximum allowed line count ({settings.max_input_lines})."

    try:
        tree = ast.parse(cleaned, filename="<translated_python>", mode="exec")
        compile(tree, filename="<translated_python>", mode="exec")
        return True, "Python Syntax Validated Successfully!"
    except SyntaxError as exc:
        line_info = f"Line {exc.lineno}, Col {exc.offset or 0}" if exc.lineno else "Unknown location"
        text_preview = f"\n    {exc.text.strip()}" if exc.text else ""
        return False, f"Python SyntaxError ({line_info}): {exc.msg}{text_preview}"
    except RecursionError:
        return False, "Python code exceeds maximum AST recursion depth."
    except Exception as exc:
        return False, f"Python validation error: {exc}"


_JAVAC_SEMAPHORE = BoundedSemaphore(settings.max_concurrent_javac)


def validate_java_code(
    java_code: str,
    timeout_sec: int | None = None,
    auto_wrap_bare_methods: bool = True,
) -> tuple[bool, str]:
    """
    Validate Java code by compiling it with `javac` in an isolated temporary directory
    with bounded JVM heap, disabled annotation processing, scrubbed environment, and timeout.
    """
    if "\x00" in (java_code or ""):
        return False, "Java code contains invalid null bytes."

    effective_timeout = timeout_sec if timeout_sec is not None else settings.javac_timeout_sec
    cleaned = sanitize_code_output(java_code)
    if not cleaned:
        return False, "Java code is empty."

    if len(cleaned.splitlines()) > settings.max_input_lines:
        return False, f"Java code exceeds maximum allowed line count ({settings.max_input_lines})."

    if auto_wrap_bare_methods:
        cleaned = normalize_java_compilation_unit(cleaned)

    is_inc, inc_msg = detect_incomplete_output(cleaned, "Java")
    if is_inc:
        return False, f"Incomplete Java code detected: {inc_msg}"

    _, max_depth, _ = _scan_java_source(cleaned)
    if max_depth > MAX_NESTING_DEPTH:
        return False, f"Java code exceeds maximum allowed brace nesting depth ({MAX_NESTING_DEPTH})."

    class_name, _ = extract_java_class_name(cleaned)
    safe_class_name = class_name if (class_name and _VALID_JAVA_IDENTIFIER.match(class_name)) else "Main"

    if shutil.which("javac") is None:
        return False, "System Java compiler (`javac`) was not found on PATH. Please install a JDK (Java 17+)."

    with _JAVAC_SEMAPHORE:
        with tempfile.TemporaryDirectory(
            prefix="codepal_javac_",
            ignore_cleanup_errors=True,
        ) as temp_dir:
            abs_temp = os.path.abspath(temp_dir)
            file_path = os.path.abspath(os.path.join(abs_temp, f"{safe_class_name}.java"))
            if os.path.commonpath([abs_temp, file_path]) != abs_temp:
                return False, "Invalid Java class identifier."

            with open(file_path, "w", encoding="utf-8") as fh:
                fh.write(cleaned)

            javac_cmd = [
                "javac",
                f"-J-Xmx{settings.javac_max_heap_mb}m",
                "-J-Xms32m",
                "-J-XX:ActiveProcessorCount=1",
                "-J-XX:+UseSerialGC",
                "-proc:none",
                "-implicit:none",
                "-Xlint:none",
                "-encoding",
                "UTF-8",
                "-cp",
                abs_temp,
                file_path,
            ]

            try:
                result = subprocess.run(
                    javac_cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                    cwd=abs_temp,
                    env=_build_safe_subprocess_env(),
                    creationflags=_WINDOWS_CREATE_NO_WINDOW,
                )
            except subprocess.TimeoutExpired:
                return False, f"Java compilation timed out after {effective_timeout} seconds."
            except FileNotFoundError:
                return False, "System Java compiler (`javac`) was not found on PATH."
            except OSError as exc:
                return False, f"OS error while invoking Java compiler: {exc.strerror or 'execution failed'}"

            if result.returncode == 0:
                return True, "Java Code Compiled Successfully!"
            return False, sanitize_compiler_output(result.stderr or result.stdout, abs_temp)


class _BoundedTranslationCache:
    """Thread-safe bounded LRU cache keyed on model configuration and normalized source."""

    def __init__(self, max_size: int = 128) -> None:
        self._max_size = max_size
        self._store: OrderedDict[str, TranslationResult] = OrderedDict()
        self._lock = Lock()
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._clears: int = 0

    @staticmethod
    def make_key(
        source_code: str,
        source_language: str,
        target_language: str,
        translator_model: str,
        explainer_model: str,
        explanation_mode: str = "detailed",
    ) -> str:
        payload = (
            f"v3|t={translator_model}|e={explainer_model}|m={explanation_mode}|"
            f"{source_language}->{target_language}|{source_code.strip()}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> TranslationResult | None:
        with self._lock:
            if key not in self._store:
                self._misses += 1
                return None
            self._hits += 1
            self._store.move_to_end(key)
            cached = self._store[key]
            return TranslationResult(
                status=cached.status,
                source_language=cached.source_language,
                target_language=cached.target_language,
                source_code=cached.source_code,
                translated_code=cached.translated_code,
                validation_passed=cached.validation_passed,
                validation_message=cached.validation_message,
                explanation=cached.explanation,
                explanation_mode=cached.explanation_mode,
                error_message=cached.error_message,
                cache_hit=True,
                fallback_used=cached.fallback_used,
                metrics_ms=dict(cached.metrics_ms),
                boundary_warnings=list(cached.boundary_warnings),
            )

    def put(self, key: str, value: TranslationResult) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)
                self._evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._clears += 1

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._store),
                "max_size": self._max_size,
                "evictions": self._evictions,
                "clears": self._clears,
            }


class CodePalPipeline:
    """
    Orchestrates translation, target validation, fallback recovery, and conditional explanation.
    Uses lazy model initialization and bounded concurrency for safe multi-threaded execution.
    """

    def __init__(
        self,
        config: Settings = settings,
        translator_invoke: Callable[[dict[str, Any]], str] | None = None,
        explainer_invoke: Callable[[dict[str, Any]], str] | None = None,
        fallback_translator_invoke: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.config = config
        self.cache = _BoundedTranslationCache(max_size=128)
        self._init_lock = Lock()
        self._inference_semaphore = BoundedSemaphore(config.max_concurrent_requests)

        self._custom_translator = translator_invoke
        self._custom_explainer = explainer_invoke
        self._custom_fallback = fallback_translator_invoke

        self._translator_chain_strict: Any = None
        self._translator_chain_bidir: Any = None
        self._fallback_translator_chain: Any = None
        self._explainer_chain_detailed: Any = None
        self._explainer_chain_short: Any = None

    def _ensure_chains_initialized(self) -> None:
        if self._custom_translator is not None and self._custom_explainer is not None:
            return
        with self._init_lock:
            if self._translator_chain_strict is not None:
                return
            translator_llm = ChatOllama(
                model=self.config.translator_model,
                base_url=self.config.ollama_base_url,
                temperature=self.config.translator_temperature,
                num_predict=self.config.max_tokens_translation,
                keep_alive=self.config.ollama_keep_alive,
            )
            explainer_llm_detailed = ChatOllama(
                model=self.config.explainer_model,
                base_url=self.config.ollama_base_url,
                temperature=self.config.explainer_temperature,
                num_predict=self.config.max_tokens_explanation,
                keep_alive=self.config.ollama_keep_alive,
            )
            explainer_llm_short = ChatOllama(
                model=self.config.explainer_model,
                base_url=self.config.ollama_base_url,
                temperature=0.0,
                num_predict=self.config.max_tokens_explanation_short,
                keep_alive=self.config.ollama_keep_alive,
            )
            fallback_llm = ChatOllama(
                model=self.config.explainer_model,
                base_url=self.config.ollama_base_url,
                temperature=0.0,
                num_predict=self.config.max_tokens_translation,
                keep_alive=self.config.ollama_keep_alive,
            )
            self._translator_chain_strict = TRANSLATOR_PROMPT | translator_llm | StrOutputParser()
            self._translator_chain_bidir = BIDIRECTIONAL_TRANSLATOR_PROMPT | translator_llm | StrOutputParser()
            self._fallback_translator_chain = BIDIRECTIONAL_TRANSLATOR_PROMPT | fallback_llm | StrOutputParser()
            self._explainer_chain_detailed = EXPLAINER_PROMPT | explainer_llm_detailed | StrOutputParser()
            self._explainer_chain_short = SHORT_EXPLAINER_PROMPT | explainer_llm_short | StrOutputParser()

    def _invoke_translator(
        self,
        source_code: str,
        source_language: SupportedLanguage,
        target_language: SupportedLanguage,
    ) -> str:
        payload = {
            "source_code": source_code,
            "source_language": source_language,
            "target_language": target_language,
        }
        if self._custom_translator is not None:
            return self._custom_translator(payload)
        self._ensure_chains_initialized()
        if self.config.strict_training_prompt and source_language == "Python" and target_language == "Java":
            return self._translator_chain_strict.invoke(payload)
        return self._translator_chain_bidir.invoke(payload)

    def _invoke_fallback_translator(
        self,
        source_code: str,
        source_language: SupportedLanguage,
        target_language: SupportedLanguage,
    ) -> str:
        payload = {
            "source_code": source_code,
            "source_language": source_language,
            "target_language": target_language,
        }
        if self._custom_fallback is not None:
            return self._custom_fallback(payload)
        if self._custom_translator is not None:
            return self._custom_translator(payload)
        self._ensure_chains_initialized()
        return self._fallback_translator_chain.invoke(payload)

    def _invoke_explainer(
        self,
        original_code: str,
        translated_code: str,
        source_language: SupportedLanguage,
        target_language: SupportedLanguage,
        mode: ExplanationMode = "detailed",
    ) -> str:
        payload = {
            "original_code": original_code,
            "translated_code": translated_code,
            "source_language": source_language,
            "target_language": target_language,
        }
        if self._custom_explainer is not None:
            return self._custom_explainer(payload)
        self._ensure_chains_initialized()
        if mode == "short":
            return self._explainer_chain_short.invoke(payload)
        return self._explainer_chain_detailed.invoke(payload)

    def run(
        self,
        source_code: str,
        target_language: SupportedLanguage = "Java",
        source_language: SupportedLanguage | None = None,
        include_explanation: bool = True,
        explanation_mode: ExplanationMode | None = None,
        validate_source: bool = False,
    ) -> TranslationResult:
        t_start = time.perf_counter()
        inferred_source: SupportedLanguage = (
            source_language
            if source_language is not None
            else ("Python" if target_language == "Java" else "Java")
        )

        effective_mode: ExplanationMode = (
            explanation_mode
            if explanation_mode is not None
            else ("detailed" if include_explanation else "none")
        )

        if inferred_source == target_language:
            msg = f"source_language ({inferred_source}) and target_language ({target_language}) must differ."
            return TranslationResult(
                status="error",
                source_language=inferred_source,
                target_language=target_language,
                source_code=source_code or "",
                translated_code="",
                validation_passed=False,
                validation_message=msg,
                explanation_mode=effective_mode,
                error_message=msg,
                metrics_ms={
                    "cache_lookup_ms": 0.0,
                    "translation_ms": None,
                    "validation_ms": None,
                    "explanation_ms": None,
                    "total_ms": 0.0,
                },
            )

        cleaned_input = (source_code or "").replace("\x00", "").strip()
        if not cleaned_input:
            return TranslationResult(
                status="error",
                source_language=inferred_source,
                target_language=target_language,
                source_code=source_code or "",
                translated_code="",
                validation_passed=False,
                validation_message="Input code cannot be empty.",
                explanation_mode=effective_mode,
                error_message="Input code cannot be empty.",
                metrics_ms={
                    "cache_lookup_ms": 0.0,
                    "translation_ms": None,
                    "validation_ms": None,
                    "explanation_ms": None,
                    "total_ms": 0.0,
                },
                boundary_warnings=[],
            )

        boundary_warnings = [
            w.to_dict()
            for w in analyze_language_boundaries(
                source_code=cleaned_input,
                source_language=inferred_source,
                target_language=target_language,
            )
        ]

        if len(cleaned_input) > self.config.max_input_chars:
            msg = f"Input code exceeds maximum length of {self.config.max_input_chars} characters."
            return TranslationResult(
                status="error",
                source_language=inferred_source,
                target_language=target_language,
                source_code=cleaned_input,
                translated_code="",
                validation_passed=False,
                validation_message=msg,
                explanation_mode=effective_mode,
                error_message=msg,
                metrics_ms={
                    "cache_lookup_ms": 0.0,
                    "translation_ms": None,
                    "validation_ms": None,
                    "explanation_ms": None,
                    "total_ms": 0.0,
                },
                boundary_warnings=boundary_warnings,
            )

        if validate_source:
            if inferred_source == "Python":
                src_ok, src_msg = validate_python_code(cleaned_input)
            else:
                src_ok, src_msg = validate_java_code(
                    cleaned_input,
                    timeout_sec=self.config.javac_timeout_sec,
                    auto_wrap_bare_methods=True,
                )
            if not src_ok:
                err_text = f"Source {inferred_source} validation failed: {src_msg}"
                return TranslationResult(
                    status="error",
                    source_language=inferred_source,
                    target_language=target_language,
                    source_code=cleaned_input,
                    translated_code="",
                    validation_passed=False,
                    validation_message=err_text,
                    explanation_mode=effective_mode,
                    error_message=err_text,
                    metrics_ms={"total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
                    boundary_warnings=boundary_warnings,
                )

        cache_key = self.cache.make_key(
            source_code=cleaned_input,
            source_language=inferred_source,
            target_language=target_language,
            translator_model=self.config.translator_model,
            explainer_model=self.config.explainer_model,
            explanation_mode=effective_mode,
        )

        base_cache_key = self.cache.make_key(
            source_code=cleaned_input,
            source_language=inferred_source,
            target_language=target_language,
            translator_model=self.config.translator_model,
            explainer_model=self.config.explainer_model,
            explanation_mode="none",
        )

        t_lookup_start = time.perf_counter()
        cached_entry = self.cache.get(cache_key) if self.config.enable_cache else None
        lookup_ms = round((time.perf_counter() - t_lookup_start) * 1000, 2)
        if cached_entry is not None:
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            cached_entry.cache_hit = True
            cached_entry.metrics_ms = {
                "cache_lookup_ms": lookup_ms,
                "translation_ms": None,
                "validation_ms": None,
                "explanation_ms": None,
                "total_ms": total_ms,
            }
            return cached_entry

        t_base_lookup = time.perf_counter()
        cached_base = self.cache.get(base_cache_key) if self.config.enable_cache else None
        lookup_ms = round(lookup_ms + (time.perf_counter() - t_base_lookup) * 1000, 2)

        with self._inference_semaphore:
            fallback_used = False
            translation_ms: float | None = None
            validation_ms: float | None = None

            if cached_base is not None and cached_base.validation_passed:
                translated_code = cached_base.translated_code
                is_valid = True
                validation_msg = cached_base.validation_message
                fallback_used = cached_base.fallback_used
                translation_ms = None
                validation_ms = None
            else:
                t_trans_start = time.perf_counter()
                raw_translated = self._invoke_translator(
                    source_code=cleaned_input,
                    source_language=inferred_source,
                    target_language=target_language,
                )
                translated_code = sanitize_code_output(raw_translated)
                if target_language == "Java":
                    translated_code = normalize_java_compilation_unit(translated_code)
                translation_ms = round((time.perf_counter() - t_trans_start) * 1000, 2)

                t_val_start = time.perf_counter()
                if target_language == "Java":
                    is_valid, validation_msg = validate_java_code(
                        translated_code,
                        timeout_sec=self.config.javac_timeout_sec,
                        auto_wrap_bare_methods=False,
                    )
                else:
                    is_valid, validation_msg = validate_python_code(translated_code)

                can_use_fallback = self.config.enable_fallback_translator and (
                    self._custom_fallback is not None or self._custom_translator is None
                )
                if not is_valid and can_use_fallback:
                    t_fb_start = time.perf_counter()
                    fb_raw = self._invoke_fallback_translator(
                        source_code=cleaned_input,
                        source_language=inferred_source,
                        target_language=target_language,
                    )
                    fb_cleaned = sanitize_code_output(fb_raw)
                    if target_language == "Java":
                        fb_cleaned = normalize_java_compilation_unit(fb_cleaned)
                    fb_duration = round((time.perf_counter() - t_fb_start) * 1000, 2)
                    translation_ms = round((translation_ms or 0.0) + fb_duration, 2)

                    if target_language == "Java":
                        fb_ok, fb_msg = validate_java_code(
                            fb_cleaned,
                            timeout_sec=self.config.javac_timeout_sec,
                            auto_wrap_bare_methods=False,
                        )
                    else:
                        fb_ok, fb_msg = validate_python_code(fb_cleaned)

                    if fb_ok:
                        translated_code = fb_cleaned
                        is_valid = True
                        validation_msg = fb_msg
                        fallback_used = True

                validation_ms = round((time.perf_counter() - t_val_start) * 1000, 2)

            explanation: str | None = None
            explanation_ms: float | None = None
            if is_valid and effective_mode != "none":
                t_exp_start = time.perf_counter()
                explanation = self._invoke_explainer(
                    original_code=cleaned_input,
                    translated_code=translated_code,
                    source_language=inferred_source,
                    target_language=target_language,
                    mode=effective_mode,
                )
                explanation_ms = round((time.perf_counter() - t_exp_start) * 1000, 2)

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        metrics: dict[str, float | None] = {
            "cache_lookup_ms": lookup_ms,
            "translation_ms": translation_ms,
            "validation_ms": validation_ms,
            "explanation_ms": explanation_ms,
            "total_ms": total_ms,
        }

        if is_valid:
            result = TranslationResult(
                status="success",
                source_language=inferred_source,
                target_language=target_language,
                source_code=cleaned_input,
                translated_code=translated_code,
                validation_passed=True,
                validation_message=validation_msg,
                explanation=explanation,
                explanation_mode=effective_mode,
                error_message=None,
                cache_hit=False,
                fallback_used=fallback_used,
                metrics_ms=metrics,
                boundary_warnings=boundary_warnings,
            )
            if self.config.enable_cache:
                self.cache.put(cache_key, result)
                if effective_mode != "none":
                    base_metrics: dict[str, float | None] = {
                        "cache_lookup_ms": lookup_ms,
                        "translation_ms": translation_ms,
                        "validation_ms": validation_ms,
                        "explanation_ms": None,
                        "total_ms": round(
                            lookup_ms + (translation_ms or 0.0) + (validation_ms or 0.0), 2
                        ),
                    }
                    base_res = TranslationResult(
                        status="success",
                        source_language=inferred_source,
                        target_language=target_language,
                        source_code=cleaned_input,
                        translated_code=translated_code,
                        validation_passed=True,
                        validation_message=validation_msg,
                        explanation=None,
                        explanation_mode="none",
                        error_message=None,
                        cache_hit=False,
                        fallback_used=fallback_used,
                        metrics_ms=base_metrics,
                        boundary_warnings=boundary_warnings,
                    )
                    self.cache.put(base_cache_key, base_res)
            return result

        return TranslationResult(
            status="error",
            source_language=inferred_source,
            target_language=target_language,
            source_code=cleaned_input,
            translated_code=translated_code,
            validation_passed=False,
            validation_message=validation_msg,
            explanation=None,
            explanation_mode=effective_mode,
            error_message=validation_msg,
            cache_hit=False,
            fallback_used=fallback_used,
            metrics_ms=metrics,
            boundary_warnings=boundary_warnings,
        )

