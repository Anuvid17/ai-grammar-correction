import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.corrector import GrammarCorrector


app = FastAPI(
    title="AI Grammar Correction API",
    description="Fine-tuned FLAN-T5 Grammar Correction System",
    version="1.0.0"
)

# Configure CORS origins
default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

env_origins = os.environ.get("ALLOWED_ORIGINS")
if env_origins:
    origins = [o.strip() for o in env_origins.split(",") if o.strip()]
    for default_origin in default_origins:
        if default_origin not in origins:
            origins.append(default_origin)
else:
    origins = default_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load fine-tuned FLAN-T5 model on startup
corrector = GrammarCorrector()


class CorrectionRequest(BaseModel):
    text: str


class CorrectionResponse(BaseModel):
    original: str
    corrected: str


@app.get("/")
def root():
    return {
        "project": "AI Grammar Correction",
        "model": "Fine-tuned FLAN-T5-base",
        "status": "running"
    }


@app.get("/health")
def health():
    is_loaded = corrector is not None and hasattr(corrector, "model") and corrector.model is not None
    return {
        "status": "healthy" if is_loaded else "unhealthy",
        "model_loaded": is_loaded
    }


@app.post(
    "/correct",
    response_model=CorrectionResponse
)
def correct(
    request: CorrectionRequest
):
    corrected = corrector.correct(
        request.text
    )

    return {
        "original": request.text,
        "corrected": corrected
    }