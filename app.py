import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from prompts import TRANSLATOR_PROMPT, EXPLAINER_PROMPT
import subprocess
import tempfile
import os
import re

# Page configuration
st.set_page_config(page_title="CodePal", layout="wide")

st.title("CodePal: Python to Java")
st.markdown("This application uses a custom fine-tuned Qwen 2.5 1.5B model (`rosetta-translator`) to translate Python code into Java, and Llama 3.2 3B to explain the translation differences.")

# Initialize our LangChain models and components
@st.cache_resource
def get_chains():
    # Translator Model (SLM 1)
    translator_llm = ChatOllama(model="rosetta-translator")
    
    # Explainer Model (SLM 2)
    explainer_llm = ChatOllama(model="llama3.2:3b")

    # Chains
    translator_chain = TRANSLATOR_PROMPT | translator_llm | StrOutputParser()
    explainer_chain = EXPLAINER_PROMPT | explainer_llm | StrOutputParser()
    
    return translator_chain, explainer_chain

translator_chain, explainer_chain = get_chains()

def validate_java_code(java_code):
    match = re.search(r'public\s+class\s+(\w+)', java_code)
    class_name = match.group(1) if match else "Main"
    
    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = os.path.join(temp_dir, f"{class_name}.java")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(java_code)
            
        result = subprocess.run(['javac', file_path], capture_output=True, text=True)
        if result.returncode == 0:
            return True, "✅ Java Code Compiled Successfully!"
        else:
            return False, result.stderr

# Layout: Two columns for input and output
col1, col2 = st.columns(2)

with col1:
    st.subheader("Python Input")
    python_code = st.text_area("Enter Python code here:", height=300, value="", placeholder="Type or paste your Python code here...")
    translate_button = st.button("Translate & Explain", type="primary")

with col2:
    st.subheader("Java Output")
    java_placeholder = st.empty()

st.divider()

# Layout: Full width for explanation
st.subheader("Explanation")
explanation_placeholder = st.empty()

if translate_button and python_code:
    # We execute the pipeline sequentially to show spinners in the UI
    java_code = ""
    
    # 1. Translation Step
    with java_placeholder.container():
        with st.spinner("Translating to Java... (Running rosetta-translator)"):
            java_code = translator_chain.invoke({
                "source_code": python_code,
                "target_language": "Java"
            })
        st.code(java_code, language="java")
        
        st.subheader("Compilation Check")
        with st.spinner("Compiling Java code..."):
            success, message = validate_java_code(java_code)
            if success:
                st.success(message)
            else:
                st.error(f"❌ Compilation Error:\n\n{message}")
        
    # 2. Explanation Step
    with explanation_placeholder.container():
        with st.spinner("Generating explanation... (Running llama3.2:3b)"):
            explanation = explainer_chain.invoke({
                "original_code": python_code,
                "translated_code": java_code,
                "target_language": "Java"
            })
        st.markdown(explanation)
