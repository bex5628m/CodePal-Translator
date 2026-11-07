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
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

---

## Dataset Cleaning, QLoRA Fine-Tuning & GGUF Export

`prepare_data.py` writes to `translator_train_python_java_cleaned.jsonl` by default and never overwrites your original `translator_train_python_java.jsonl`.

```powershell
pip install -r requirements_train.txt

# 1. Generate the cleaned dataset (repairs semantic bugs and runs javac + I/O verification)
python prepare_data.py --verify-javac --include-reverse

# 2. Fine-tune on the cleaned dataset (or omit --dataset to use the original dataset)
python train.py --dataset translator_train_python_java_cleaned.jsonl --epochs 1

# 3. Export LoRA adapters to Q4_K_M GGUF and update Modelfile
python export_model.py

# 4. Register the exported GGUF in Ollama
ollama create rosetta-translator -f Modelfile
```

---

## Automated Testing & Benchmarking

```powershell
# 1. Run the comprehensive 56-test automated pytest suite
python -m pytest tests/test_codepal.py tests/test_translation_accuracy.py -v

# 2. Run the 12-case scientific benchmark (compilation + latency evaluation)
python benchmark.py --runs 1 --measure-cold-start

# 3. Run the empirical model comparison (rosetta-translator vs qwen2.5-coder:1.5b vs llama3.2:3b)
python evaluate_models.py
```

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
