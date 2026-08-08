from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import subprocess
import tempfile
import os
import re
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from prompts import TRANSLATOR_PROMPT, EXPLAINER_PROMPT

app = FastAPI(title="CodePal API", description="REST API for the CodePal Python to Java translation pipeline")

class CodeInput(BaseModel):
    python_code: str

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

# Initialize models
translator_llm = ChatOllama(model="rosetta-translator")
explainer_llm = ChatOllama(model="llama3.2:3b")

translator_chain = TRANSLATOR_PROMPT | translator_llm | StrOutputParser()
explainer_chain = EXPLAINER_PROMPT | explainer_llm | StrOutputParser()

@app.post("/process-code")
async def process_code(input_data: CodeInput):
    python_code = input_data.python_code
    
    try:
        # Step 1: Translate
        java_code = translator_chain.invoke({
            "source_code": python_code,
            "target_language": "Java"
        })
        
        # Step 2: Validate
        is_valid, validation_msg = validate_java_code(java_code)
        
        # Step 3: Explain (only if valid)
        if is_valid:
            explanation = explainer_chain.invoke({
                "original_code": python_code,
                "translated_code": java_code,
                "target_language": "Java"
            })
            return {
                "status": "success",
                "java_code": java_code,
                "validation_passed": True,
                "explanation": explanation
            }
        else:
            return {
                "status": "error",
                "java_code": java_code,
                "validation_passed": False,
                "error_message": validation_msg
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
