# CodePal Dual-SLM Translation Pipeline

CodePal is a local, privacy-preserving code translation and verification platform that translates between **Python** and **Java** using a dual-Small-Language-Model (SLM) pipeline orchestrated with LangChain and Ollama:
1. **Node 1 (`rosetta-translator`):** A QLoRA fine-tuned `Qwen2.5-Coder-1.5B` (`Q4_K_M` GGUF) model trained to emit raw target code without conversational filler.
2. **Validation Node:** Performs lexical sanitization, comment-aware top-level Java class extraction, isolated `javac` compilation (for Java targets), and static `ast.parse` verification (for Python targets).
3. **Node 2 (`llama3.2:3b`):** Generates a structured, beginner-friendly explanation of the syntax and architectural adaptations **only** after target code passes validation.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Layer1 [1. Presentation & API Layer]
        UI[Streamlit Web App<br/>app.py]
        API[FastAPI REST Engine<br/>api.py - /health, /process-code, /translate]
        CLI[CLI & Benchmark Runner<br/>main.py / benchmark.py]
    end

    subgraph Layer2 [2. Unified Core Pipeline - codepal_core.py]
        PreCheck[Input Bounds & Optional Source Validator]
        Cache[Bounded Thread-Safe LRU Cache]
        Sanitizer[Lexical Code Sanitizer & Class Wrapper]
        Validator{Target Validator}
        Javac[Isolated javac Subprocess<br/>-proc:none -J-Xmx128m + Timeout]
        PyAST[Python AST Validator<br/>ast.parse + compile]
    end

    subgraph Layer3 [3. Local SLM Inference Runtime - Ollama]
        Model1[rosetta-translator<br/>Fine-Tuned Qwen2.5-Coder 1.5B]
        Model2[llama3.2:3b<br/>Explainer & Fallback SLM]
    end

    UI --> PreCheck
    API --> PreCheck
    CLI --> PreCheck

    PreCheck --> Cache
    Cache -->|Cache Miss| Model1
    Model1 --> Sanitizer --> Validator

    Validator -->|Target: Java| Javac
    Validator -->|Target: Python| PyAST

    Javac -->|Pass & Explain Enabled| Model2
    PyAST -->|Pass & Explain Enabled| Model2
    Javac -->|Fail or Explain Disabled| Result[TranslationResult]
    PyAST -->|Fail or Explain Disabled| Result
    Model2 --> Result
```

---

## Project Directory Structure

```text
mini pro/
├── app.py                             # Streamlit interactive web frontend
├── api.py                             # FastAPI REST API (/health, /process-code, /translate)
├── codepal_core.py                    # Unified dual-SLM pipeline, validation & caching engine
├── config.py                          # Centralized immutable application settings
├── prompts.py                         # System & human prompt templates
├── sandbox.py                         # Docker container sandbox & security verification
├── main.py                            # Interactive CLI pipeline test entry point
├── Modelfile                          # Ollama manifest for rosetta-translator
├── requirements.txt                   # Production runtime dependencies
├── requirements_train.txt             # Training dependencies (PyTorch, Unsloth, TRL, PEFT)
├── README.md                          # Platform documentation & verification matrix
├── .env.example                       # Environment configuration template
├── .gitignore                         # Git exclusion rules
│
├── datasets/                          # Cleaned, sample, and baseline datasets
│   ├── translator_train_python_java.jsonl  # Canonical baseline dataset (SHA256 verified)
│   ├── translator_train_sample.jsonl       # 5-row toy demo dataset
│   └── translator_train_csharp_java.jsonl  # 10,300-row multi-lingual reference dataset
│
├── scripts/                           # Training, export, benchmark & evaluation runners
│   ├── prepare_data.py                # Dataset cleaner & 4-tier semantic validator
│   ├── train.py                       # Unsloth QLoRA fine-tuning runner
│   ├── export_model.py                # LoRA adapter to Q4_K_M GGUF quantization
│   ├── benchmark.py                   # 12-case scientific benchmark runner
│   ├── evaluate_models.py             # 3-way translation model comparison
│   ├── evaluate_translation_models.py # Comprehensive empirical audit suite
│   ├── run_phase3_1_evaluation.py     # Bidirectional pipeline evaluation runner
│   └── run_phase5_evaluation.py       # Phase 5 bidirectional benchmark evaluation runner
│
├── reports/                           # Empirical evaluation outputs & metrics
│   ├── phase3_model_audit_results.json     # Phase 3 model evaluation metrics
│   ├── phase3_1_evaluation_report.json    # Phase 3.1 bidirectional verification report
│   └── phase5_benchmark_evaluation.json   # Phase 5 bidirectional benchmark evaluation report
│
├── sandbox/                           # Container virtualization security
│   └── Dockerfile                     # Unprivileged non-root OCI sandbox image
│
└── tests/                             # Automated test suite (68 collected & passing tests)
    ├── conftest.py                    # Pytest environment & path configuration
    ├── test_codepal.py                # Core unit, repair, cache, and API tests (17 tests)
    ├── test_translation_accuracy.py   # Accuracy, boundaries & regression tests (43 tests)
    ├── test_phase5_ui_metrics.py      # Phase 5 metrics, cache telemetry & UI contract tests (8 tests)
    └── data/
        ├── comprehensive_dataset.py   # Category reference implementations & boundaries
        └── benchmark_cases.py         # 102 comprehensive benchmark cases
```

---

## Prerequisites
- **Python:** 3.10 – 3.12
- **Java Development Kit (JDK 17 or 21):** with `javac` and `java` on your system PATH:
  ```powershell
  javac -version
  java -version
  ```
- **Ollama:** installed and running locally (`http://127.0.0.1:11434`).

---

## Installation & Quick Start (Windows PowerShell)

### 1. Create a Virtual Environment & Install Runtime Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Ollama Models
```powershell
ollama pull llama3.2:3b

# If you have exported qwen2.5_translator_gguf via export_model.py:
ollama create rosetta-translator -f Modelfile

# Or, to test immediately using the base Qwen2.5-Coder 1.5B model before fine-tuning:
ollama pull qwen2.5-coder:1.5b
$env:CODEPAL_TRANSLATOR_MODEL="qwen2.5-coder:1.5b"
```

### 3. Run the Streamlit Web Application
```powershell
streamlit run app.py
```

### 4. Run the FastAPI Server
```powershell
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

---

## Dataset Cleaning, QLoRA Fine-Tuning & GGUF Export

`scripts/prepare_data.py` writes to `translator_train_python_java_cleaned.jsonl` by default and never overwrites your original `datasets/translator_train_python_java.jsonl`.

```powershell
pip install -r requirements_train.txt

# 1. Generate the cleaned dataset (repairs semantic bugs and runs javac + I/O verification)
python scripts/prepare_data.py --verify-javac --include-reverse

# 2. Fine-tune on the cleaned dataset (or omit --dataset to use canonical dataset)
python scripts/train.py --dataset translator_train_python_java_cleaned.jsonl --epochs 1

# 3. Export LoRA adapters to Q4_K_M GGUF and sync Modelfile
python scripts/export_model.py

# 4. Register the exported GGUF in Ollama
ollama create rosetta-translator -f Modelfile
```

---

## Automated Testing & Benchmarking

```powershell
# 1. Run the comprehensive 68-test automated pytest suite
python -m pytest tests/ -v

# 2. Run the 12-case scientific benchmark (compilation + latency evaluation)
python scripts/benchmark.py --runs 1 --measure-cold-start

# 3. Run the empirical 3-way model comparison (rosetta-translator vs qwen2.5-coder:1.5b vs llama3.2:3b)
python scripts/evaluate_models.py

# 4. Run the comprehensive Phase 3 audit suite
python scripts/evaluate_translation_models.py

# 5. Run the Phase 3.1 bidirectional evaluation runner
python scripts/run_phase3_1_evaluation.py

# 6. Run the Phase 5 bidirectional benchmark evaluation runner
python scripts/run_phase5_evaluation.py
```

---

## Language Boundary Pre-Flight Static Analysis

CodePal inspects source code prior to LLM translation to detect language-specific constructs that do not have a 1:1 syntactic equivalent. Warnings are classified into two explicit tiers:

1. **`UNSUPPORTED` (Requires Architectural Refactoring):**
   - **Multiple Inheritance:** Python classes inheriting from multiple base classes (`class C(A, B)`). Java classes support single implementation inheritance only (must be refactored to interfaces or composition).
   - **Dynamic Attribute Injection & Monkey-Patching:** `setattr()`, `delattr()`, or direct `__dict__` manipulation. Java static typing forbids arbitrary runtime field injection without bytecode manipulation.
   - **Dynamic Code Execution:** `eval()` or `exec()`.

2. **`ALTERNATIVE_AVAILABLE` (Adaptable with Semantic Divergence):**
   - **Negative Floor Division (`//`):** Python floors toward negative infinity (`-7 // 2 == -4`), whereas Java integer division truncates toward zero (`-7 / 2 == -3`). CodePal suggests `Math.floorDiv(a, b)`.
   - **Negative Indexing / Slicing:** Python `arr[-1]` or `s[1:4]`. Recommends `arr[arr.length - 1]` or `.substring()`.
   - **For-Else Loop Construct:** Python's loop `else:` clause executed when no `break` occurs. Recommends a boolean flag in Java.
   - **`collections.defaultdict`:** Python auto-initializing dictionary. Recommends Java `Map.computeIfAbsent()`.
   - **Checked Exceptions:** Java methods declaring `throws Exception`. Recommends Python `try/except` without signature declarations.

---

## Production Readiness & Verification Matrix

To ensure absolute transparency, CodePal classifies its platform capabilities into three verified operational tiers:

| Component | Status | Verification Method | Notes |
| :--- | :--- | :--- | :--- |
| **Dual-SLM Translation Pipeline** | **Verified** | Automated regression & fallback tests | Primary `rosetta-translator` with automatic fallback to `llama3.2:3b` on failure |
| **Java Class Extraction & Normalization** | **Verified** | Unit tests + AST parsing | Strips docstrings, demotes duplicate public classes, wraps bare methods in `class Solution` |
| **Incomplete Output Detection** | **Verified** | Regression tests & live SLM benchmarks | Detects unclosed `/*` comments, unmatched braces, and truncated tokens; triggers immediate fallback |
| **Isolated `javac` Subprocess** | **Verified** | JDK subprocess checks | Runs with `-proc:none -implicit:none -J-Xmx128m` under memory and timeout bounds |
| **Python AST & Bytecode Validation** | **Verified** | `ast.parse()` + `compile()` | Verifies syntax and bytecode compilation without executing untrusted code |
| **Pre-Flight Boundary Analysis** | **Verified** | AST visitor unit tests | Flags `UNSUPPORTED` vs `ALTERNATIVE_AVAILABLE` in CLI, FastAPI, and Streamlit UI |
| **Thread-Safe Bounded LRU Cache** | **Verified** | Concurrency & partial-hit tests | Model-isolated cache keys; upgrades partial code-only entries to explained entries |
| **FastAPI REST Service** | **Verified** | `TestClient` API tests | Endpoints `/health`, `/process-code`, `/translate` with 15k-char limits and error redaction |
| **5 Curated Upstream Repairs** | **Verified** | Executable I/O test vectors | `verify_pair_io_equivalence()` tests across multiple boundary input/output vectors |
| **Configurable Explanation Modes** | **Verified** | Latency & token limit tests | `none` (0.0s), `short` (~1.1s), and `detailed` (~7.1s) |
| **Complex SLM Translation Semantics** | **Partially Verified** | Compiler validation (`javac`) | Code compiles cleanly, but runtime equivalence on arbitrary LLM output is not proven without test suites |
| **Prompt Docstring Suppression** | **Partially Verified** | Empirical 22-item evaluation | Suppresses docstring enumeration loops; SLM stochastic variation remains |
| **Container Sandbox Isolation** | **Unverified / Disabled** | Static configuration checks | Docker OCI configs defined (`--network none`, `--read-only`, non-root), but **execution is strictly disabled** because Docker daemon is not installed on this host |
| **Uncurated Upstream CodeFuseEval Rows** | **Partially Verified** | `HEURISTIC_PASSED` tier | 79 rows pass AST + `javac` compilation, but lack test vectors for mathematical proof |

---

## Explanation Modes & Latency Optimization

To optimize pipeline responsiveness, CodePal supports three configurable explanation modes:
* **`short` (Recommended, ~1.1s):** Generates 2–3 concise bullet points focusing purely on method signatures and type system changes with `max_tokens_explanation_short=160`. Provides a **6.2x latency reduction** compared to detailed tutor mode.
* **`detailed` (~7.1s):** Generates comprehensive, step-by-step beginner tutorials with code comparison snippets.
* **`none` (0.0s):** Bypasses the second SLM entirely for instant code-only translations.

---

## Secure Container Sandbox Architecture (`sandbox.py`)

When untrusted code must be executed to verify semantic equivalence, CodePal integrates with an isolated Docker container sandbox:
* **Network Isolation:** `--network none` (no egress or ingress).
* **Unprivileged User:** Runs as non-root user `1000:1000`.
* **Filesystem Security:** Read-only root filesystem (`--read-only`), ephemeral tmpfs (`--tmpfs /tmp:rw,noexec,nosuid,size=64m`).
* **Resource Bounds:** Enforced via `--memory 256m`, `--cpus 1.0`, `--pids-limit 64`, `--rm`.
* **Host Protection:** When Docker is not installed or running, CodePal **strictly refuses** to execute untrusted code on the Windows host and reports semantic checks as safely `SKIPPED`.

---

## Remaining Limitations & Considerations

1. **Unproven Semantics on General `CodeFuseEval` Rows Without Test Vectors:** While `prepare_data.py` executes real Python-vs-Java I/O equivalence tests (`VERIFIED_IO`) for the 5 repaired functions and applies AST, static-heuristic, and `javac` compilation checks (`HEURISTIC_PASSED`) to the remaining `CodeFuseEval` rows, compiling with `javac` does not prove semantic equivalence for arbitrary upstream rows that lack test vectors. Use `python prepare_data.py --only-verified-io` if you want to restrict outputs strictly to rows with executable I/O verification.
2. **Regex Trailing-Newline Boundary (`$`):** In both Python `re.search('^[a-z]+_[a-z]+$', text)` and Java `Pattern.compile("^[a-z]+_[a-z]+$").matcher(text).find()`, `$` matches before a single trailing `\n` at the end of a string. If strict end-of-buffer matching without trailing newlines is desired, `\Z` (Python) and `\z` (Java) should be used.
3. **Host-OS Kernel Sharing in `javac`:** Even with `-proc:none`, `-implicit:none`, `-J-Xmx128m`, scrubbed environment variables, and timeouts, `javac` runs as an OS subprocess. Multi-tenant public deployments should run inside a memory- and PID-limited container (`--pids-limit 64 --memory 512m`).
