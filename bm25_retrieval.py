"""
BM25 retrieval over preprocessed complaint documents.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "complaints_preprocessed.json"


def load_dataset(json_path: Path | str) -> list[dict[str, Any]]:
    """
    Load the preprocessed JSON dataset.
    Each item must include 'tokens' and 'cleaned_text'.
    """
    path = Path(json_path)
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected JSON root to be a list of documents.")
    return data


def preprocess_query(query: str) -> list[str]:
    """
    Lowercase, strip punctuation, split on whitespace.
    Returns a list of tokens (empty if query is empty/whitespace-only).
    """
    if query is None:
        return []
    text = str(query).lower().strip()
    if not text:
        return []
    # Keep word characters and digits; turn everything else into space
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return [t for t in text.split() if t]


def get_top_k(
    query: str,
    bm25: BM25Okapi,
    documents: list[dict[str, Any]],
    k: int = 3,
) -> tuple[list[dict[str, Any]], list[float]]:
    """
    Return the top-k document dicts and their BM25 scores (same order).

    Edge cases:
    - Empty / whitespace-only query -> ([], [])
    - Empty document list -> ([], [])
    - k <= 0 -> ([], [])
    - k larger than corpus -> returns all documents, sorted by score
    """
    if k <= 0 or not documents:
        return [], []

    query_tokens = preprocess_query(query)
    if not query_tokens:
        return [], []

    scores = bm25.get_scores(query_tokens)
    # Pair index with score, sort by score descending
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    top_n = min(k, len(documents))
    top_indices = [idx for idx, _ in ranked[:top_n]]
    top_scores = [float(scores[idx]) for idx in top_indices]

    top_docs = [documents[idx] for idx in top_indices]
    return top_docs, top_scores


def build_index(
    json_path: Path | str | None = None,
) -> tuple[BM25Okapi, list[dict[str, Any]]]:
    """
    Load the dataset and build a BM25 index.
    Returns (bm25, documents) for use with get_top_k.
    """
    path = Path(json_path) if json_path is not None else DEFAULT_DATA_PATH
    documents = load_dataset(path)
    corpus_tokens: list[list[str]] = []
    for doc in documents:
        tokens = doc.get("tokens")
        if not isinstance(tokens, list):
            corpus_tokens.append([])
        else:
            corpus_tokens.append([str(t) for t in tokens])
    bm25 = BM25Okapi(corpus_tokens)
    return bm25, documents


def print_top_results(documents: list[dict[str, Any]], scores: list[float]) -> None:
    """Pretty-print top results and scores."""
    if not documents:
        print("No results to show (empty query, no corpus, or k=0).")
        return

    print("\nTop results:\n")
    for rank, (doc, score) in enumerate(zip(documents, scores), start=1):
        text = str(doc.get("cleaned_text", ""))
        preview = text if len(text) <= 200 else text[:200] + "…"
        print(f"  {rank}. score = {score:.4f}")
        print(f"     {preview}\n")


def main() -> None:
    json_path = DEFAULT_DATA_PATH
    if not json_path.is_file():
        print(f"Dataset not found: {json_path}")
        return

    try:
        bm25, documents = build_index(json_path)
    except ValueError as e:
        print(e)
        return

    if not documents:
        print("Dataset is empty; nothing to search.")
        return

    query = input("Enter your search query: ")
    k = 3
    top_docs, scores = get_top_k(query, bm25, documents, k=k)

    if not top_docs and not preprocess_query(query):
        print("Tip: enter some words to search (empty query returns no ranked results).")

    print_top_results(top_docs, scores)


if __name__ == "__main__":
    main()
