from unsloth import FastLanguageModel

def main():
    # Load your fine-tuned model from the salvaged checkpoint
    print("Loading fine-tuned model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="qwen2.5_translator_lora",
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    
    # Export to a 4-bit quantized GGUF file
    print("Exporting to GGUF (this will take a few minutes)...")
    model.save_pretrained_gguf(
        "qwen2.5_translator_gguf", 
        tokenizer, 
        quantization_method="q4_k_m"
    )
    print("Export complete!")

if __name__ == "__main__":
    main()