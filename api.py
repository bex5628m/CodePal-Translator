"""FastAPI REST Engine for the CodePal Translation Pipeline."""
from __future__ import annotations

import asyncio
import logging
import shutil
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from codepal_core import CodePalPipeline
from config import settings
from sandbox import SandboxStatus, inspect_docker_environment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("codepal.api")

app = FastAPI(
    title="CodePal API",
    version="2.0.0",
    description="REST API for the CodePal Dual-SLM Python <-> Java translation pipeline",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

pipeline = CodePalPipeline(config=settings)


class CodeInput(BaseModel):
    """Backward-compatible request schema for POST /process-code."""

    python_code: str = Field(
        ...,
        min_length=1,
        max_length=settings.max_input_chars,
        description="Source Python code to translate into Java.",
    )
    include_explanation: bool = Field(
        default=True,
        description="Whether to run the Llama 3.2 explainer model after validation passes.",
    )
    explanation_mode: Literal["none", "short", "detailed"] = Field(
        default="detailed",
        description="Explanation mode: 'none' (fastest), 'short' (2-3 concise bullets), or 'detailed' (full tutor).",
    )
    validate_source: bool = Field(
        default=False,
        description="Whether to pre-validate Python syntax before invoking the translator model.",
    )

    @field_validator("python_code")
    @classmethod
    def check_not_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("python_code cannot be empty or whitespace only.")
        return value


class ProcessCodeResponse(BaseModel):
    """Backward-compatible response schema for POST /process-code."""

    status: Literal["success", "error"]
    java_code: str
    validation_passed: bool
    explanation: str | None = None
    error_message: str | None = None
    cache_hit: bool = False
    fallback_used: bool = False
    metrics_ms: dict[str, float | None] = Field(default_factory=dict)
    boundary_warnings: list[dict[str, Any]] = Field(default_factory=list)


class TranslateRequest(BaseModel):
    """Bidirectional translation request schema for POST /translate."""

    source_code: str = Field(
        ...,
        min_length=1,
        max_length=settings.max_input_chars,
        description="Source code to translate.",
    )
    source_language: Literal["Python", "Java"] = Field(
        default="Python", description="Source programming language."
    )
    target_language: Literal["Java", "Python"] = Field(
        default="Java", description="Target programming language."
    )
    include_explanation: bool = Field(
        default=True,
        description="Whether to generate a step-by-step explanation when validation passes.",
    )
    explanation_mode: Literal["none", "short", "detailed"] = Field(
        default="detailed",
        description="Explanation depth: 'none', 'short' (2-3 concise bullets), or 'detailed' (full tutor).",
    )
    validate_source: bool = Field(
        default=True,
        description="Whether to validate source syntax before calling the LLM.",
    )

    @field_validator("source_code")
    @classmethod
    def check_not_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("source_code cannot be empty or whitespace only.")
        return value


class TranslateResponse(BaseModel):
    """Response schema for POST /translate."""

    status: Literal["success", "error"]
    source_language: Literal["Python", "Java"]
    target_language: Literal["Java", "Python"]
    translated_code: str
    validation_passed: bool
    validation_message: str
    explanation: str | None = None
    explanation_mode: Literal["none", "short", "detailed"] = "detailed"
    error_message: str | None = None
    cache_hit: bool = False
    fallback_used: bool = False
    metrics_ms: dict[str, float | None] = Field(default_factory=dict)
    boundary_warnings: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: str
    javac_available: bool
    docker_sandbox_available: bool
    sandbox_message: str
    translator_model: str
    explainer_model: str
    cache_enabled: bool
    max_concurrency: int


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint reporting compiler availability, container sandbox status, and configured models."""
    javac_path = shutil.which("javac")
    sandbox_diag = inspect_docker_environment()
    return HealthResponse(
        status="ok",
        javac_available=javac_path is not None,
        docker_sandbox_available=sandbox_diag.status == SandboxStatus.AVAILABLE,
        sandbox_message=sandbox_diag.message,
        translator_model=settings.translator_model,
        explainer_model=settings.explainer_model,
        cache_enabled=settings.enable_cache,
        max_concurrency=settings.max_concurrent_requests,
    )


@app.post(
    "/process-code",
    response_model=ProcessCodeResponse,
    response_model_exclude_none=True,
)
async def process_code(input_data: CodeInput) -> ProcessCodeResponse:
    """
    Backward-compatible endpoint for Python-to-Java translation, compilation check,
    and conditional explanation. Preserves exact original keys (`status`, `java_code`,
    `validation_passed`, `explanation` / `error_message`).
    """
    try:
        result = await asyncio.to_thread(
            pipeline.run,
            source_code=input_data.python_code,
            target_language="Java",
            source_language="Python",
            include_explanation=input_data.include_explanation,
            explanation_mode=input_data.explanation_mode,
            validate_source=input_data.validate_source,
        )
    except Exception as exc:
        logger.error("Translation pipeline execution failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Translation inference service is currently unavailable. Verify that Ollama is running.",
        ) from exc

    if result.validation_passed:
        return ProcessCodeResponse(
            status="success",
            java_code=result.translated_code,
            validation_passed=True,
            explanation=result.explanation or "",
            cache_hit=result.cache_hit,
            fallback_used=result.fallback_used,
            metrics_ms=result.metrics_ms,
            boundary_warnings=result.boundary_warnings,
        )
    return ProcessCodeResponse(
        status="error",
        java_code=result.translated_code,
        validation_passed=False,
        error_message=result.error_message or result.validation_message,
        cache_hit=result.cache_hit,
        fallback_used=result.fallback_used,
        metrics_ms=result.metrics_ms,
        boundary_warnings=result.boundary_warnings,
    )


@app.post("/translate", response_model=TranslateResponse)
async def translate_code(request: TranslateRequest) -> TranslateResponse:
    """Bidirectional translation endpoint supporting both Python -> Java and Java -> Python."""
    if request.source_language == request.target_language:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="source_language and target_language must be different.",
        )

    try:
        result = await asyncio.to_thread(
            pipeline.run,
            source_code=request.source_code,
            target_language=request.target_language,
            source_language=request.source_language,
            include_explanation=request.include_explanation,
            explanation_mode=request.explanation_mode,
            validate_source=request.validate_source,
        )
    except Exception as exc:
        logger.error("Bidirectional translation failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Translation inference service is currently unavailable. Verify that Ollama is running.",
        ) from exc

    return TranslateResponse(
        status=result.status,
        source_language=result.source_language,
        target_language=result.target_language,
        translated_code=result.translated_code,
        validation_passed=result.validation_passed,
        validation_message=result.validation_message,
        explanation=result.explanation,
        explanation_mode=result.explanation_mode,
        error_message=result.error_message,
        cache_hit=result.cache_hit,
        fallback_used=result.fallback_used,
        metrics_ms=result.metrics_ms,
        boundary_warnings=result.boundary_warnings,
    )


if __name__ == "__main__":
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
