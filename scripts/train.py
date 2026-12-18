"""QLoRA fine-tuning script for CodePal rosetta-translator using Unsloth."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    import torch._inductor.config  # noqa: F401
except Exception:
    pass

max_seq_length = 2048
dtype = None
load_in_4bit = True


def build_formatting_func(tokenizer):
    """Create a top-level-compatible batch formatting function for ChatML messages."""

    def formatting_prompts_func(examples):
        convos = examples["messages"]
        texts = [
            tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
            for convo in convos
        ]
        return {"text": texts}

    return formatting_prompts_func


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-Coder-1.5B with Unsloth QLoRA.")
    parser.add_argument(
        "--dataset",
        default="translator_train_python_java.jsonl",
        help=(
            "Path to the ChatML JSONL training dataset (default: translator_train_python_java.jsonl; "
            "pass translator_train_python_java_cleaned.jsonl to train on the cleaned dataset)."
        ),
    )
    parser.add_argument(
        "--base-model",
        default="unsloth/Qwen2.5-Coder-1.5B",
        help="Base model identifier.",
    )
    parser.add_argument(
        "--output-lora",
        default="qwen2.5_translator_lora",
        help="Directory to save fine-tuned LoRA adapters.",
    )
    parser.add_argument("--max-seq-length", type=int, default=max_seq_length)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    dataset_path = args.dataset
    if not os.path.exists(dataset_path):
        candidate = os.path.join(str(_PROJECT_ROOT), "datasets", os.path.basename(args.dataset))
        if os.path.exists(candidate):
            dataset_path = candidate
        else:
            raise FileNotFoundError(
                f"Training dataset '{args.dataset}' not found. Run `python scripts/prepare_data.py` first "
                f"or specify a valid --dataset path."
            )

    try:
        from unsloth import FastLanguageModel, get_chat_template, is_bfloat16_supported
        from datasets import load_dataset
        from transformers import TrainingArguments
        from trl import SFTTrainer
    except ImportError as err:
        raise ImportError(
            "Unsloth, TRL, and PEFT are required for training. Please install training dependencies first:\n"
            "    pip install -r requirements_train.txt"
        ) from err

    print(f"Loading base model: {args.base_model} (4-bit QLoRA)")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )

    print("Setting up LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    print("Configuring ChatML format mapping...")
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="chatml",
    )

    print(f"Loading dataset {dataset_path}...")
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    dataset = dataset.map(build_formatting_func(tokenizer), batched=True)

    # On Windows, spawn multiprocessing with closures/tokenizers can raise PicklingError
    num_proc = 1 if os.name == "nt" else 2

    print("Configuring SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=num_proc,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir="outputs",
            dataloader_num_workers=0 if os.name == "nt" else 2,
            report_to="none",
        ),
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving fine-tuned model to {args.output_lora}...")
    model.save_pretrained(args.output_lora)
    tokenizer.save_pretrained(args.output_lora)
    print("Done!")


if __name__ == "__main__":
    main()
