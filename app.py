"""Streamlit Web Interface for the CodePal Dual-SLM Translation Pipeline."""
from __future__ import annotations

import shutil
import streamlit as st

from codepal_core import CodePalPipeline, extract_java_class_name
from config import settings
from sandbox import SandboxStatus, inspect_docker_environment

st.set_page_config(
    page_title="CodePal: Python <-> Java",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Preset examples library for rapid evaluation
PRESET_EXAMPLES = {
    "Select an example...": "",
    "Factorial (Recursion)": (
        "def factorial(n: int) -> int:\n"
        "    if n <= 1:\n"
        "        return 1\n"
        "    return n * factorial(n - 1)"
    ),
    "Binary Search (Arrays)": (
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
    "Word Frequencies (HashMap/Dict)": (
        "def word_frequencies(words: list[str]) -> dict[str, int]:\n"
        "    freq = {}\n"
        "    for w in words:\n"
        "        freq[w] = freq.get(w, 0) + 1\n"
        "    return freq"
    ),
    "Matrix Row Sort (Stability)": (
        "def sort_matrix(M: list[list[int]]) -> list[list[int]]:\n"
        "    return sorted(M, key=sum)"
    ),
    "Palindrome Check (Two Pointers)": (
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
}


@st.cache_resource
def get_pipeline() -> CodePalPipeline:
    """Initialize and cache the unified CodePal pipeline across Streamlit reruns."""
    return CodePalPipeline(config=settings)


pipeline = get_pipeline()

# Session state initialization
if "direction_idx" not in st.session_state:
    st.session_state["direction_idx"] = 0
if "input_code_val" not in st.session_state:
    st.session_state["input_code_val"] = PRESET_EXAMPLES["Factorial (Recursion)"]

st.title("CodePal: Python <-> Java Translation Engine")
st.markdown(
    f"Privacy-preserving, local dual-SLM translation between **Python** and **Java** powered by "
    f"fine-tuned **`{settings.translator_model}`** and **`{settings.explainer_model}`**."
)

with st.sidebar:
    st.header("Pipeline Settings")

    col_dir1, col_dir2 = st.columns([3, 1])
    with col_dir1:
        direction = st.radio(
            "Translation Direction",
            options=["Python -> Java", "Java -> Python"],
            index=st.session_state["direction_idx"],
            key="direction_radio",
        )
    with col_dir2:
        st.write("")
        st.write("")
        if st.button("⇄ Swap", help="Swap translation direction"):
            st.session_state["direction_idx"] = 1 if st.session_state["direction_idx"] == 0 else 0
            st.rerun()

    st.subheader("Explanation Mode")
    explanation_mode = st.radio(
        "Explanation Depth",
        options=["Short (~1s, Concise)", "Detailed (~6s, Tutor)", "None (Instant, Code Only)"],
        index=0,
        help="Short: 2-3 concise bullets focusing on syntax/types. Detailed: full tutor breakdown. None: fastest translation.",
    )
    mapped_mode = (
        "short"
        if "Short" in explanation_mode
        else ("detailed" if "Detailed" in explanation_mode else "none")
    )

    validate_source = st.checkbox(
        "Pre-validate Source Syntax",
        value=True,
        help="Validates source syntax (Python AST or Java javac) before calling the translator model.",
    )

    if st.button("Clear Translation Cache"):
        pipeline.cache.clear()
        st.success("Translation cache cleared.")

    st.divider()
    st.subheader("Environment Status")
    javac_ok = shutil.which("javac") is not None
    if javac_ok:
        st.success("Java Compiler (`javac`): Ready")
    else:
        st.warning("Java Compiler (`javac`): Not found on PATH")

    sandbox_diag = inspect_docker_environment()
    if sandbox_diag.status == SandboxStatus.AVAILABLE:
        st.success("Docker Sandbox: Available")
    else:
        st.info("Docker Sandbox: Unavailable (Host execution safely disabled)")

    st.caption(f"Translator SLM: `{settings.translator_model}`")
    st.caption(f"Explainer SLM: `{settings.explainer_model}`")

source_lang = "Python" if direction == "Python -> Java" else "Java"
target_lang = "Java" if direction == "Python -> Java" else "Python"
target_ext = "java" if target_lang == "Java" else "py"

# Preset loader
selected_example = st.selectbox("Load a Preset Example:", list(PRESET_EXAMPLES.keys()))
if selected_example and PRESET_EXAMPLES[selected_example]:
    st.session_state["input_code_val"] = PRESET_EXAMPLES[selected_example]

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"{source_lang} Input")
    default_placeholder = (
        "Type or paste your Python code here..."
        if source_lang == "Python"
        else "Type or paste your Java code here..."
    )
    source_code = st.text_area(
        f"Enter {source_lang} code:",
        height=320,
        value=st.session_state["input_code_val"],
        placeholder=default_placeholder,
        key="source_code_area",
    )

    char_count = len(source_code)
    line_count = len(source_code.splitlines())
    st.caption(f"Characters: {char_count}/{settings.max_input_chars} | Lines: {line_count}/{settings.max_input_lines}")

    col_btn1, col_btn2 = st.columns([3, 1])
    with col_btn1:
        translate_button = st.button(
            f"Translate to {target_lang}",
            type="primary",
            use_container_width=True,
        )
    with col_btn2:
        if st.button("Clear Input", use_container_width=True):
            st.session_state["input_code_val"] = ""
            st.rerun()

with col2:
    st.subheader(f"{target_lang} Output")
    output_placeholder = st.empty()

st.divider()
st.subheader("Explanation & Insights")
explanation_placeholder = st.empty()

if translate_button:
    if not source_code or not source_code.strip():
        st.warning(f"Please enter non-empty {source_lang} code before translating.")
    else:
        with st.status(f"Translating {source_lang} to {target_lang}...", expanded=True) as status:
            st.write(f"1. Invoking `{settings.translator_model}`...")
            try:
                result = pipeline.run(
                    source_code=source_code,
                    target_language=target_lang,
                    source_language=source_lang,
                    include_explanation=mapped_mode != "none",
                    explanation_mode=mapped_mode,
                    validate_source=validate_source,
                )
            except Exception as exc:
                status.update(label="Inference Error", state="error")
                st.error(
                    f"Inference error: Unable to reach Ollama at {settings.ollama_base_url}. "
                    f"Ensure Ollama is running and models are loaded. Details: {exc}"
                )
                st.stop()

            st.write(f"2. Validating target code with {'javac' if target_lang == 'Java' else 'Python AST'}...")
            if result.validation_passed:
                if mapped_mode != "none":
                    st.write(f"3. Generating {mapped_mode} explanation with `{settings.explainer_model}`...")
                status.update(label="Translation & Verification Complete!", state="complete", expanded=False)
            else:
                status.update(label="Compilation / Validation Failed", state="error", expanded=True)

        with output_placeholder.container():
            if result.translated_code:
                st.code(result.translated_code, language=target_lang.lower())
                if target_lang == "Java":
                    detected_cls, _ = extract_java_class_name(result.translated_code)
                    dl_filename = f"{detected_cls or 'Solution'}.java"
                else:
                    dl_filename = "solution.py"

                st.download_button(
                    label=f"💾 Download {dl_filename}",
                    data=result.translated_code,
                    file_name=dl_filename,
                    mime="text/plain",
                    use_container_width=True,
                )

            st.subheader("Verification Status")
            badges: list[str] = []
            if result.cache_hit:
                badges.append("⚡ Cached")
            if result.fallback_used:
                badges.append("🔄 Fallback Model Used")
            badge_str = f" ({', '.join(badges)})" if badges else ""

            if result.validation_passed:
                st.success(f"✓ {result.validation_message}{badge_str}")
            else:
                st.error(f"✗ Validation / Compilation Error:\n\n{result.error_message}")

            if result.metrics_ms:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Translation", f"{result.metrics_ms.get('translation_ms', 0):.0f} ms")
                m2.metric("Validation", f"{result.metrics_ms.get('validation_ms', 0):.0f} ms")
                m3.metric("Explanation", f"{result.metrics_ms.get('explanation_ms', 0):.0f} ms")
                m4.metric("Total Latency", f"{result.metrics_ms.get('total_ms', 0):.0f} ms")

        with explanation_placeholder.container():
            if not result.validation_passed:
                st.info(
                    "Explanation skipped because the translated code did not pass syntax/compilation validation."
                )
            elif mapped_mode == "none":
                st.info("Explanation skipped (Mode: None). Select 'Short' or 'Detailed' in the sidebar to generate explanations.")
            elif result.explanation:
                st.markdown(result.explanation)
