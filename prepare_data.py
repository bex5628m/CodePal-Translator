import json
from datasets import load_dataset

# Strict translator prompt from prompts.py
SYSTEM_PROMPT = """You are an expert, highly precise code translation engine. Your only purpose is to translate code between Python and Java.

INSTRUCTIONS:
1. Identify the language of the provided code (either Python or Java).
2. Translate the code perfectly into the other language (Python to Java, or Java to Python).
3. Ensure all logic, naming conventions, and edge cases are preserved.
4. Output ONLY the raw, translated code. 
5. DO NOT include markdown formatting, backticks, explanations, greetings, or any conversational text. Just the code."""

def get_user_prompt(source_code, target_language="Java"):
    return f"Translate the following code to {target_language}:\n\n{source_code}"

def main():
    print("Loading dataset: codefuse-ai/CodeFuseEval (codeTrans_python_to_java)")
    ds = load_dataset('json', data_files='hf://datasets/codefuse-ai/CodeFuseEval/data/code_trans/codeTrans_python_to_java.jsonl')
    
    train_data = ds["train"]
    jsonl_file = "translator_train_python_java.jsonl"
    count = 0
    
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for row in train_data:
            source_code = row["prompt"]
            target_code = row["canonical_solution"]
            
            chatml_entry = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": get_user_prompt(source_code, target_language="Java")},
                    {"role": "assistant", "content": target_code}
                ]
            }
            json_line = json.dumps(chatml_entry)
            if count == 0:
                print("\n--- First JSONL Line ---")
                print(json_line)
                print("------------------------\n")
            f.write(json_line + "\n")
            count += 1
            
    print(f"\n--- Data preparation complete ---")
    print(f"Total examples processed: {count}")
    print(f"Saved to: {jsonl_file}")

if __name__ == "__main__":
    main()
