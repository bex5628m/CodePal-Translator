from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from prompts import TRANSLATOR_PROMPT, EXPLAINER_PROMPT

def main():
    # 1. Initialize the models using ChatOllama
    # Translator Model (SLM 1)
    translator_llm = ChatOllama(model="rosetta-translator")
    
    # Explainer Model (SLM 2)
    explainer_llm = ChatOllama(model="llama3.2:3b")

    # 2. Build the Translator Chain
    # Takes inputs: {"source_code": "...", "target_language": "..."}
    # Outputs the raw translated code as a string
    translator_chain = TRANSLATOR_PROMPT | translator_llm | StrOutputParser()

    # 3. Build the Explainer Chain (Full Pipeline)
    # The input dictionary to the pipeline will contain "source_code" and "target_language".
    # We map "source_code" to "original_code", and pipe the input into the translator_chain 
    # to generate "translated_code". These are fed into the EXPLAINER_PROMPT.
    full_chain = (
        {
            "original_code": lambda x: x["source_code"],
            "translated_code": translator_chain
        }
        | EXPLAINER_PROMPT
        | explainer_llm
        | StrOutputParser()
    )

    # 4. Define a sample input to test the pipeline
    sample_code = """
def calculate_factorial(n):
    if n == 0:
        return 1
    else:
        return n * calculate_factorial(n-1)
"""
    target_language = "Java"

    print(f"Translating the following code to {target_language}...\n")
    print(sample_code.strip())
    print("\n--- Starting Pipeline... This may take a moment depending on your GPU ---\n")

    inputs = {
        "source_code": sample_code.strip(),
        "target_language": target_language
    }

    # 5. Execute the pipeline
    final_explanation = full_chain.invoke(inputs)
    
    print("--- Final Explanation ---\n")
    print(final_explanation)

if __name__ == "__main__":
    main()
