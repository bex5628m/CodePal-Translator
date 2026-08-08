import json
import torch._inductor.config
from unsloth import FastLanguageModel, get_chat_template, is_bfloat16_supported
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# Configuration
max_seq_length = 2048
dtype = None 
load_in_4bit = True 


def main():
    # 1. Load the model and tokenizer
    print("Loading base model: unsloth/Qwen2.5-Coder-1.5B (4-bit QLoRA)")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen2.5-Coder-1.5B",
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )

    # 2. Set up LoRA adapters
    print("Setting up LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    # 3. Apply ChatML template
    print("Configuring ChatML format mapping...")
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="chatml",
    )

    def formatting_prompts_func(examples):
        convos = examples["messages"]
        texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False) for convo in convos]
        return {"text": texts}

    # 4. Load and map dataset
    print("Loading dataset translator_train_python_java.jsonl...")
    dataset = load_dataset("json", data_files="translator_train_python_java.jsonl", split="train")
    dataset = dataset.map(formatting_prompts_func, batched=True)

    # 5. Configure SFTTrainer
    print("Configuring SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=1,
            learning_rate=2e-4,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir="outputs",
        ),
    )

    # 6. Train model
    print("Starting training...")
    trainer_stats = trainer.train()

    # 7. Save model
    print("Saving fine-tuned model to qwen2.5_translator_lora...")
    model.save_pretrained("qwen2.5_translator_lora")
    tokenizer.save_pretrained("qwen2.5_translator_lora")
    print("Done!")

if __name__ == "__main__":
    main()
