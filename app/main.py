"""
FastAPI backend serving the trained sentiment classifier.

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Docs available at /docs (Swagger UI) once running.
"""

from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.inference import predictor

app = FastAPI(
    title="Sentiment Classifier API",
    description="Amazon Polarity sentiment classifier — custom Transformer "
                 "with RMSNorm + Multi-Head Latent Attention (MLA), served via FastAPI.",
    version="1.0.0",
)

# Allow browser-based frontends to call this API during dev / demo.
# Tighten allow_origins to your actual frontend domain before production use.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, example="This product exceeded my expectations!")


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=64)


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]


@app.get("/health")
def health():
    """Basic liveness + model-info check."""
    return {
        "status": "ok",
        "val_accuracy": predictor.val_acc,
        "val_f1": predictor.val_f1,
        "device": str(predictor.device),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Predict sentiment (positive/negative) for a single piece of text."""
    try:
        return predictor.predict(req.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest):
    """Predict sentiment for a batch of texts in a single request."""
    try:
        return {"results": predictor.predict_batch(req.texts)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    return {
        "message": "Sentiment Classifier API is running.",
        "docs": "/docs",
        "health": "/health",
    }
