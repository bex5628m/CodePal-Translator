"""Export fine-tuned Unsloth LoRA checkpoint to Q4_K_M GGUF and sync Ollama Modelfile."""
from __future__ import annotations

import glob
from unsloth import FastLanguageModel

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
    candidates = (
        glob.glob("qwen2.5_translator_gguf/**/*.gguf", recursive=True)
        + glob.glob("qwen2.5_translator_gguf_gguf/**/*.gguf", recursive=True)
        + glob.glob("*.gguf")
    )
    if not candidates:
        return "./qwen2.5_translator_gguf/unsloth.Q4_K_M.gguf"
    for path in candidates:
        if "q4_k_m" in path.lower():
            return "./" + path.replace("\\", "/")
    return "./" + candidates[0].replace("\\", "/")


def main() -> None:
    print("Loading fine-tuned model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="qwen2.5_translator_lora",
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    print("Exporting to GGUF (this will take a few minutes)...")
    model.save_pretrained_gguf(
        "qwen2.5_translator_gguf",
        tokenizer,
        quantization_method="q4_k_m",
    )

    gguf_path = find_exported_gguf()
    with open("Modelfile", "w", encoding="utf-8") as fh:
        fh.write(MODELFILE_TEMPLATE.format(gguf_path=gguf_path))

    print(f"Export complete! GGUF path: {gguf_path}")
    print("Updated Modelfile. Register in Ollama with:")
    print("    ollama create rosetta-translator -f Modelfile")


if __name__ == "__main__":
    main()
