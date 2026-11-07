"""Streamlit Web Interface for the CodePal Dual-SLM Translation Pipeline."""
from __future__ import annotations

import shutil
import streamlit as st

from codepal_core import CodePalPipeline, extract_java_class_name
from config import settings

st.set_page_config(page_title="CodePal", layout="wide")

st.title("CodePal: Python to Java")
st.markdown(
    f"This application uses a custom fine-tuned Qwen 2.5 1.5B model (`{settings.translator_model}`) "
    f"to translate code between Python and Java, and `{settings.explainer_model}` to explain the translation differences."
)


@st.cache_resource
def get_pipeline() -> CodePalPipeline:
    """Initialize and cache the unified CodePal pipeline across Streamlit reruns."""
    return CodePalPipeline(config=settings)


pipeline = get_pipeline()

with st.sidebar:
    st.header("Pipeline Settings")
    direction = st.radio(
        "Translation Direction",
        options=["Python -> Java", "Java -> Python"],
        index=0,
    )
    include_explanation = st.checkbox(
        "Generate Step-by-Step Explanation (Llama 3.2)",
        value=True,
        help="Disable to skip the second SLM and return validated code immediately.",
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
    st.caption(f"Translator SLM: `{settings.translator_model}`")
    st.caption(f"Explainer SLM: `{settings.explainer_model}`")

source_lang = "Python" if direction == "Python -> Java" else "Java"
target_lang = "Java" if direction == "Python -> Java" else "Python"
target_ext = "java" if target_lang == "Java" else "py"

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"{source_lang} Input")
    default_placeholder = (
        "Type or paste your Python code here..."
        if source_lang == "Python"
        else "Type or paste your Java code here..."
    )
    source_code = st.text_area(
        f"Enter {source_lang} code here:",
        height=300,
        value="",
        placeholder=default_placeholder,
    )
    translate_button = st.button(
        "Translate & Explain" if include_explanation else "Translate & Validate Only",
        type="primary",
    )

with col2:
    st.subheader(f"{target_lang} Output")
    output_placeholder = st.empty()

st.divider()
st.subheader("Explanation")
explanation_placeholder = st.empty()

if translate_button:
    if not source_code or not source_code.strip():
        st.warning(f"Please enter non-empty {source_lang} code before translating.")
    else:
        with st.spinner(
            f"Translating to {target_lang}... (Running {settings.translator_model}"
            f"{' + ' + settings.explainer_model if include_explanation else ''})"
        ):
            try:
                result = pipeline.run(
                    source_code=source_code,
                    target_language=target_lang,
                    source_language=source_lang,
                    include_explanation=include_explanation,
                    validate_source=validate_source,
                )
            except Exception as exc:
                st.error(
                    f"Inference error: Unable to reach Ollama at {settings.ollama_base_url}. "
                    f"Ensure Ollama is running and models are pulled. Details: {exc}"
                )
                st.stop()

        with output_placeholder.container():
            if result.translated_code:
                st.code(result.translated_code, language=target_lang.lower())
                if target_lang == "Java":
                    detected_cls, _ = extract_java_class_name(result.translated_code)
                    dl_filename = f"{detected_cls or 'Solution'}.java"
                else:
                    dl_filename = "solution.py"

                st.download_button(
                    label=f"Download {dl_filename}",
                    data=result.translated_code,
                    file_name=dl_filename,
                    mime="text/plain",
                )

            st.subheader("Compilation Check" if target_lang == "Java" else "Syntax Check")
            if result.validation_passed:
                badges: list[str] = []
                if result.cache_hit:
                    badges.append("Cached")
                if result.fallback_used:
                    badges.append("Fallback Model")
                badge_str = f" ({', '.join(badges)})" if badges else ""
                st.success(f"{result.validation_message}{badge_str}")
            else:
                st.error(f"Compilation/Validation Error:\n\n{result.error_message}")

            if result.metrics_ms:
                st.caption(
                    f"Latency — Translation: {result.metrics_ms.get('translation_ms', 0):.0f} ms | "
                    f"Validation: {result.metrics_ms.get('validation_ms', 0):.0f} ms | "
                    f"Explanation: {result.metrics_ms.get('explanation_ms', 0):.0f} ms | "
                    f"Total: {result.metrics_ms.get('total_ms', 0):.0f} ms"
                )

        with explanation_placeholder.container():
            if not result.validation_passed:
                st.info(
                    "Explanation skipped because the translated code did not pass syntax/compilation validation."
                )
            elif not include_explanation:
                st.info("Explanation skipped (disabled in sidebar settings).")
            elif result.explanation:
                st.markdown(result.explanation)
