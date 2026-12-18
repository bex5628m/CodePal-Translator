"""Export fine-tuned Unsloth LoRA checkpoint to Q4_K_M GGUF and sync Ollama Modelfile."""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


MODELFILE_TEMPLATE = """# Auto-generated Ollama Modelfile for rosetta-translator
FROM {gguf_path}

TEMPLATE \"\"\"{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}
<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
\"\"\"

PARAMETER temperature 0.0
PARAMETER top_p 0.9
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER num_ctx 4096

SYSTEM \"\"\"You are an expert, highly precise code translation engine. Your only purpose is to translate code between Python and Java.

INSTRUCTIONS:
1. Identify the language of the provided code (either Python or Java).
2. Translate the code perfectly into the other language (Python to Java, or Java to Python).
3. Ensure all logic, naming conventions, and edge cases are preserved.
4. Output ONLY the raw, translated code. 
5. DO NOT include markdown formatting, backticks, explanations, greetings, or any conversational text. Just the code.\"\"\"
"""


def find_exported_gguf() -> str:
    """Locate the exported .gguf file across Unsloth output directory conventions."""
    root_str = str(_PROJECT_ROOT)
    candidates = (
        glob.glob(os.path.join(root_str, "qwen2.5_translator_gguf", "**", "*.gguf"), recursive=True)
        + glob.glob(os.path.join(root_str, "qwen2.5_translator_gguf_gguf", "**", "*.gguf"), recursive=True)
        + glob.glob(os.path.join(root_str, "*.gguf"))
        + glob.glob("qwen2.5_translator_gguf/**/*.gguf", recursive=True)
        + glob.glob("qwen2.5_translator_gguf_gguf/**/*.gguf", recursive=True)
    )
    if not candidates:
        return "./qwen2.5_translator_gguf/unsloth.Q4_K_M.gguf"
    for path in candidates:
        rel = os.path.relpath(path, root_str).replace("\\", "/")
        if "q4_k_m" in rel.lower():
            return "./" + rel.lstrip("./")
    rel_first = os.path.relpath(candidates[0], root_str).replace("\\", "/")
    return "./" + rel_first.lstrip("./")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export fine-tuned Unsloth LoRA checkpoint to Q4_K_M GGUF and sync Ollama Modelfile."
    )
    parser.add_argument(
        "--lora-dir",
        default="qwen2.5_translator_lora",
        help="Directory containing the fine-tuned LoRA checkpoint (default: qwen2.5_translator_lora).",
    )
    parser.add_argument(
        "--output-dir",
        default="qwen2.5_translator_gguf",
        help="Directory to save the exported GGUF model (default: qwen2.5_translator_gguf).",
    )
    parser.add_argument(
        "--quantization",
        default="q4_k_m",
        help="Quantization method for GGUF export (default: q4_k_m).",
    )
    args = parser.parse_args()

    try:
        from unsloth import FastLanguageModel
    except ImportError as err:
        raise ImportError(
            "Unsloth is required for model export. Please install training dependencies first:\n"
            "    pip install -r requirements_train.txt"
        ) from err

    print("Loading fine-tuned model...")
    lora_dir = os.path.join(str(_PROJECT_ROOT), args.lora_dir)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=lora_dir if os.path.exists(lora_dir) else args.lora_dir,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    print("Exporting to GGUF (this will take a few minutes)...")
    out_gguf_dir = os.path.join(str(_PROJECT_ROOT), args.output_dir)
    model.save_pretrained_gguf(
        out_gguf_dir,
        tokenizer,
        quantization_method=args.quantization,
    )

    gguf_path = find_exported_gguf()
    modelfile_path = _PROJECT_ROOT / "Modelfile"
    with open(modelfile_path, "w", encoding="utf-8") as fh:
        fh.write(MODELFILE_TEMPLATE.format(gguf_path=gguf_path))

    print(f"Export complete! GGUF path: {gguf_path}")
    print("Updated Modelfile. Register in Ollama with:")
    print("    ollama create rosetta-translator -f Modelfile")


if __name__ == "__main__":
    main()
