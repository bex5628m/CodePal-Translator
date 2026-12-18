"""Streamlit Web Interface for the CodePal Dual-SLM Translation Pipeline."""
from __future__ import annotations

import html
import shutil
import streamlit as st

from codepal_core import CodePalPipeline, extract_java_class_name
from config import settings
from sandbox import SandboxStatus, inspect_docker_environment

st.set_page_config(
    page_title="CodePal: Python ↔ Java Translator",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom developer-tool dark theme CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    code, pre, [data-testid="stCodeBlock"] {
        font-family: 'JetBrains Mono', Consolas, Monaco, monospace !important;
    }

    .codepal-hero {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 22px 26px;
        margin-bottom: 22px;
    }

    .codepal-title {
        font-size: 26px;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 6px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    .codepal-subtitle {
        font-size: 14px;
        color: #94A3B8;
        margin: 0 0 14px 0;
        line-height: 1.5;
    }

    .pill-rack {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }

    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 12px;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 9999px;
        border: 1px solid transparent;
    }

    .pill-blue {
        background-color: rgba(56, 189, 248, 0.12);
        color: #38BDF8;
        border-color: rgba(56, 189, 248, 0.35);
    }

    .pill-purple {
        background-color: rgba(168, 85, 247, 0.12);
        color: #C084FC;
        border-color: rgba(168, 85, 247, 0.35);
    }

    .pill-emerald {
        background-color: rgba(52, 211, 153, 0.12);
        color: #34D399;
        border-color: rgba(52, 211, 153, 0.35);
    }

    .pill-amber {
        background-color: rgba(251, 191, 36, 0.12);
        color: #FBBF24;
        border-color: rgba(251, 191, 36, 0.35);
    }

    .pill-rose {
        background-color: rgba(248, 113, 113, 0.12);
        color: #F87171;
        border-color: rgba(248, 113, 113, 0.35);
    }

    .metric-box {
        background-color: #0F172A;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }

    .metric-label {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 4px;
    }

    .metric-num {
        font-size: 18px;
        font-weight: 700;
        color: #F8FAFC;
    }

    .metric-tag {
        font-size: 11px;
        color: #64748B;
        margin-top: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Preset examples library for rapid evaluation in both directions
PRESET_EXAMPLES_PY = {
    "Select a Python example...": "",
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

PRESET_EXAMPLES_JAVA = {
    "Select a Java example...": "",
    "Factorial (Java Recursion)": (
        "public class Solution {\n"
        "    public static int factorial(int n) {\n"
        "        if (n <= 1) {\n"
        "            return 1;\n"
        "        }\n"
        "        return n * factorial(n - 1);\n"
        "    }\n"
        "}"
    ),
    "Binary Search (Java Arrays)": (
        "public class Solution {\n"
        "    public static int binarySearch(int[] arr, int target) {\n"
        "        int low = 0;\n"
        "        int high = arr.length - 1;\n"
        "        while (low <= high) {\n"
        "            int mid = low + (high - low) / 2;\n"
        "            if (arr[mid] == target) {\n"
        "                return mid;\n"
        "            } else if (arr[mid] < target) {\n"
        "                low = mid + 1;\n"
        "            } else {\n"
        "                high = mid - 1;\n"
        "            }\n"
        "        }\n"
        "        return -1;\n"
        "    }\n"
        "}"
    ),
    "Word Frequencies (Java Map)": (
        "import java.util.*;\n\n"
        "public class Solution {\n"
        "    public static Map<String, Integer> wordFrequencies(List<String> words) {\n"
        "        Map<String, Integer> freq = new HashMap<>();\n"
        "        for (String w : words) {\n"
        "            freq.put(w, freq.getOrDefault(w, 0) + 1);\n"
        "        }\n"
        "        return freq;\n"
        "    }\n"
        "}"
    ),
    "Palindrome Check (Java Two Pointers)": (
        "public class Solution {\n"
        "    public static boolean isPalindrome(String s) {\n"
        "        int left = 0;\n"
        "        int right = s.length() - 1;\n"
        "        while (left < right) {\n"
        "            if (s.charAt(left) != s.charAt(right)) {\n"
        "                return false;\n"
        "            }\n"
        "            left++;\n"
        "            right--;\n"
        "        }\n"
        "        return true;\n"
        "    }\n"
        "}"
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
    st.session_state["input_code_val"] = PRESET_EXAMPLES_PY["Factorial (Recursion)"]

# Diagnostic checks
javac_ok = shutil.which("javac") is not None
sandbox_diag = inspect_docker_environment()
sandbox_ok = sandbox_diag.status == SandboxStatus.AVAILABLE

# Hero Header
st.markdown(
    f"""
    <div class="codepal-hero">
        <div class="codepal-title">
            <span>🔄</span> CodePal Translator: Python ↔ Java
        </div>
        <div class="codepal-subtitle">
            Local, dual-SLM neural code translation with automated target validation and structured tutor explanations.
        </div>
        <div class="pill-rack">
            <span class="pill pill-blue">🤖 Primary SLM: {html.escape(settings.translator_model)}</span>
            <span class="pill pill-purple">💡 Explainer SLM: {html.escape(settings.explainer_model)}</span>
            <span class="pill {'pill-emerald' if javac_ok else 'pill-amber'}">
                {'☕ javac: Ready' if javac_ok else '⚠️ javac: Not Found'}
            </span>
            <span class="pill {'pill-emerald' if sandbox_ok else 'pill-amber'}">
                {'🛡️ Docker Sandbox: Active' if sandbox_ok else '🟡 Host-Only Mode (Docker Unavailable)'}
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar: Controls & Live Telemetry
with st.sidebar:
    st.header("⚙️ Translation Controls")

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
            new_idx = 1 if st.session_state["direction_idx"] == 0 else 0
            st.session_state["direction_idx"] = new_idx
            # Default input to an example matching the new direction
            if new_idx == 1:
                st.session_state["input_code_val"] = PRESET_EXAMPLES_JAVA["Factorial (Java Recursion)"]
            else:
                st.session_state["input_code_val"] = PRESET_EXAMPLES_PY["Factorial (Recursion)"]
            st.rerun()

    source_lang = "Python" if direction == "Python -> Java" else "Java"
    target_lang = "Java" if direction == "Python -> Java" else "Python"

    st.subheader("💡 Explanation Depth")
    explanation_mode = st.radio(
        "Tutor Level",
        options=["Short (~1s, Concise)", "Detailed (~6s, Tutor)", "None (Instant, Code Only)"],
        index=0,
        help="Short: 2-3 concise bullets focusing on syntax/types. Detailed: full tutor breakdown. None: fastest translation without calling explainer SLM.",
    )
    mapped_mode = (
        "short"
        if "Short" in explanation_mode
        else ("detailed" if "Detailed" in explanation_mode else "none")
    )

    validate_source = st.checkbox(
        "Pre-validate Source Syntax",
        value=True,
        help="Checks source syntax (Python AST or javac) before sending input to the translator model.",
    )

    st.divider()
    st.subheader("📊 Cache Telemetry")
    cache_stats = pipeline.cache.get_stats()
    col_c1, col_c2 = st.columns(2)
    col_c1.metric("Cached", f"{cache_stats['size']} / {cache_stats['max_size']}")
    col_c2.metric("Hits / Misses", f"{cache_stats['hits']} / {cache_stats['misses']}")

    if st.button("Clear Cache", use_container_width=True):
        pipeline.cache.clear()
        st.success("Translation cache cleared.")

    st.divider()
    st.subheader("🛡️ Security & Sandbox")
    if sandbox_ok:
        st.success("Docker isolation active. Code can be tested safely.")
    else:
        st.info("Docker daemon unavailable. Execution of untrusted code on host is strictly blocked.")

    st.caption(f"Host API: `127.0.0.1:8000` | Concurrency Limit: `{settings.max_concurrent_requests}`")

# Preset Selector
preset_dict = PRESET_EXAMPLES_PY if source_lang == "Python" else PRESET_EXAMPLES_JAVA
selected_example = st.selectbox(
    f"Load a Preset {source_lang} Example:",
    list(preset_dict.keys()),
    key="preset_select",
)
if selected_example and preset_dict[selected_example]:
    st.session_state["input_code_val"] = preset_dict[selected_example]

col_left, col_right = st.columns(2)

with col_left:
    st.subheader(f"{source_lang} Source Input")
    default_placeholder = (
        "def solution():\n    pass"
        if source_lang == "Python"
        else "public class Solution {\n    // Code here\n}"
    )

    source_code = st.text_area(
        f"Enter {source_lang} code:",
        height=340,
        value=st.session_state["input_code_val"],
        placeholder=default_placeholder,
        key="source_code_area",
    )

    # Character and line counters
    char_count = len(source_code) if source_code else 0
    line_count = len(source_code.splitlines()) if source_code else 0
    char_pct = (char_count / settings.max_input_chars) * 100
    line_pct = (line_count / settings.max_input_lines) * 100

    counter_color = "#34D399" if char_pct < 80 else ("#FBBF24" if char_pct <= 100 else "#F87171")
    st.markdown(
        f"<div style='display:flex; justify-content:space-between; font-size:12px; color:#94A3B8; margin-top:2px; margin-bottom:8px;'>"
        f"<span>Chars: <b style='color:{counter_color}'>{char_count:,}</b> / {settings.max_input_chars:,} ({char_pct:.1f}%)</span>"
        f"<span>Lines: <b style='color:{counter_color}'>{line_count:,}</b> / {settings.max_input_lines:,}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    col_b1, col_b2 = st.columns([3, 1])
    with col_b1:
        translate_button = st.button(
            f"🚀 Translate to {target_lang}",
            type="primary",
            use_container_width=True,
        )
    with col_b2:
        if st.button("🗑️ Clear", use_container_width=True, help="Clear input code"):
            st.session_state["input_code_val"] = ""
            st.rerun()

with col_right:
    st.subheader(f"{target_lang} Translated Output")
    output_placeholder = st.empty()

st.divider()
st.subheader("💡 Translation Explanation & Tutor Insights")
explanation_placeholder = st.empty()

if translate_button:
    if not source_code or not source_code.strip():
        st.warning(f"Please enter valid, non-empty {source_lang} code before translating.")
    else:
        with st.status(f"Translating {source_lang} ➔ {target_lang}...", expanded=True) as status_box:
            st.write(f"1. Checking cache and invoking `{settings.translator_model}`...")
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
                status_box.update(label="Inference Service Unavailable", state="error")
                st.error(
                    f"⚠️ Unable to reach Ollama at `{settings.ollama_base_url}`.\n\n"
                    f"Ensure the Ollama daemon is running and `{settings.translator_model}` is installed.\n\n"
                    f"Technical Details: `{exc}`"
                )
                st.stop()

            st.write(f"2. Validating {target_lang} code via {'javac' if target_lang == 'Java' else 'Python AST'}...")
            if result.validation_passed:
                if mapped_mode != "none":
                    st.write(f"3. Generating {mapped_mode} tutor explanation via `{settings.explainer_model}`...")
                status_box.update(label="Translation & Verification Complete!", state="complete", expanded=False)
            else:
                status_box.update(label="Target Compilation / Validation Failed", state="error", expanded=True)

        with output_placeholder.container():
            if result.translated_code:
                st.code(result.translated_code, language=target_lang.lower())

                # Dynamically determined download filename
                if target_lang == "Java":
                    cls_name, _ = extract_java_class_name(result.translated_code)
                    dl_filename = f"{cls_name or 'Solution'}.java"
                else:
                    dl_filename = "solution.py"

                st.download_button(
                    label=f"💾 Download {dl_filename}",
                    data=result.translated_code,
                    file_name=dl_filename,
                    mime="text/plain",
                    use_container_width=True,
                )

            # Verification Status Banner & Badges
            st.markdown("#### Verification & Execution Telemetry")
            badge_html_items: list[str] = []

            if result.validation_passed:
                val_badge_text = "javac Compiled" if target_lang == "Java" else "Python AST Validated"
                badge_html_items.append(f'<span class="pill pill-emerald">✅ {val_badge_text}</span>')
            else:
                badge_html_items.append('<span class="pill pill-rose">❌ Validation Failed</span>')

            if result.cache_hit:
                lookup_t = result.metrics_ms.get("cache_lookup_ms", 0.0) or 0.0
                badge_html_items.append(
                    f'<span class="pill pill-purple">⚡ Cache Hit ({lookup_t:.1f} ms — inference bypassed)</span>'
                )
            else:
                badge_html_items.append('<span class="pill pill-blue">🟢 Fresh Inference</span>')

            if result.fallback_used:
                badge_html_items.append(
                    f'<span class="pill pill-amber">🔄 Fallback Model Used ({html.escape(settings.explainer_model)})</span>'
                )

            st.markdown(
                f'<div class="pill-rack" style="margin-bottom:12px;">{"".join(badge_html_items)}</div>',
                unsafe_allow_html=True,
            )

            if result.validation_passed:
                st.success(f"✓ {result.validation_message}")
            else:
                st.error(f"✗ Validation Error:\n\n{result.error_message or result.validation_message}")

            # Language Boundary Warnings Expander
            if getattr(result, "boundary_warnings", None):
                with st.expander(f"⚠️ Language Boundary Warnings ({len(result.boundary_warnings)})", expanded=True):
                    for w in result.boundary_warnings:
                        cls_type = w.get("classification", "ALTERNATIVE_AVAILABLE")
                        badge_label = "🔴 UNSUPPORTED" if cls_type == "UNSUPPORTED" else "🟡 ADAPTATION AVAILABLE"
                        st.markdown(f"**{badge_label}**: `{w.get('feature')}` — {w.get('message')}")
                        st.caption(w.get("detail", ""))

            # Granular Latency Metrics Grid (NEVER reporting bypassed stages as 0 ms)
            st.markdown("##### Stage Latencies")
            m_lookup = result.metrics_ms.get("cache_lookup_ms")
            m_trans = result.metrics_ms.get("translation_ms")
            m_val = result.metrics_ms.get("validation_ms")
            m_exp = result.metrics_ms.get("explanation_ms")
            m_tot = result.metrics_ms.get("total_ms", 0.0) or 0.0

            c1, c2, c3, c4, c5 = st.columns(5)

            with c1:
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">Cache Lookup</div>
                        <div class="metric-num">{(m_lookup or 0.0):.1f} ms</div>
                        <div class="metric-tag">{'Hit' if result.cache_hit else 'Checked'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with c2:
                trans_str = f"{m_trans:.0f} ms" if m_trans is not None else "N/A"
                trans_tag = "Cached" if result.cache_hit else ("Fallback" if result.fallback_used else "Primary SLM")
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">Translation</div>
                        <div class="metric-num">{trans_str}</div>
                        <div class="metric-tag">{trans_tag}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with c3:
                val_str = f"{m_val:.0f} ms" if m_val is not None else "N/A"
                val_tag = "Cached" if result.cache_hit else ("javac" if target_lang == "Java" else "AST")
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">Validation</div>
                        <div class="metric-num">{val_str}</div>
                        <div class="metric-tag">{val_tag}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with c4:
                exp_str = f"{m_exp:.0f} ms" if m_exp is not None else "N/A"
                exp_tag = "Cached" if (result.cache_hit and m_exp is None) else (mapped_mode.capitalize() if mapped_mode != "none" else "Skipped")
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">Explanation</div>
                        <div class="metric-num">{exp_str}</div>
                        <div class="metric-tag">{exp_tag}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with c5:
                st.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="metric-label">Total Time</div>
                        <div class="metric-num">{m_tot:.0f} ms</div>
                        <div class="metric-tag">Roundtrip</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with explanation_placeholder.container():
            if not result.validation_passed:
                st.info("ℹ️ Explanation skipped because translated code failed syntax/compilation validation.")
            elif mapped_mode == "none":
                st.info("ℹ️ Explanation mode set to 'None (Instant)'. Select 'Short' or 'Detailed' in the sidebar to view code adaptation insights.")
            elif result.explanation:
                st.markdown(result.explanation)
