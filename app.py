"""
FastAPI backend for BM25 + Sarvam response generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from bm25_retrieval import build_index, get_top_k
from llm_generator import ESCALATE_MESSAGE, generate_response

SCORE_THRESHOLD = 1.0
DATASET_PATH = Path(__file__).resolve().parent / "data" / "complaints_preprocessed.json"

app = FastAPI(title="AI-Assisted Customer Support API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

bm25: BM25Okapi | None = None
documents: list[dict[str, Any]] = []


class QueryRequest(BaseModel):
    query: str
    mode: str = "strict"


@app.on_event("startup")
def startup_event() -> None:
    """Load env variables and build BM25 index once."""
    global bm25, documents

    load_dotenv()
    if not DATASET_PATH.is_file():
        raise RuntimeError(f"Dataset not found: {DATASET_PATH}")

    bm25, documents = build_index(DATASET_PATH)
    print(f"[startup] BM25 index ready. documents={len(documents)}")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/generate-response")
def generate_support_response(payload: QueryRequest) -> dict[str, Any]:
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if bm25 is None:
        raise HTTPException(status_code=500, detail="BM25 index is not initialized.")

    try:
        docs, scores = get_top_k(query, bm25, documents, k=3)
        print(f"[generate-response] query={query!r} scores={scores} docs={len(docs)}")

        if not docs or not scores or max(scores) < SCORE_THRESHOLD:
            return {"response": ESCALATE_MESSAGE, "documents": []}

        result = generate_response(query, docs, payload.mode)
        return {"response": result, "documents": docs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate response: {e}") from e
