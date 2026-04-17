"""
Phase 3: Generate support replies with Sarvam (or simulated) LLM from BM25 context.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from rank_bm25 import BM25Okapi

from bm25_retrieval import build_index, get_top_k

# --- Tunables ---
DEFAULT_SCORE_THRESHOLD = 1.0
SARVAM_CHAT_URL = "https://api.sarvam.ai/v1/chat/completions"
DEFAULT_SARVAM_MODEL = "sarvam-105b"
ESCALATE_MESSAGE = "Please escalate this issue to a human support agent."

STRICT_TEMPERATURE = 0.2
STRICT_MAX_TOKENS = 220
FRIENDLY_TEMPERATURE = 0.7
FRIENDLY_MAX_TOKENS = 260

FINAL_RESPONSE_PROMPT = """You are a polite and empathetic customer support assistant.

Respond directly to the customer's issue using the provided context.

Strict rules:

* Do NOT explain your reasoning
* Do NOT analyze the request
* Do NOT include steps, bullet points, or meta commentary
* Do NOT repeat the context

Give ONLY the final response as if replying to the customer.
Use plain text only (no markdown, no quotes, no backticks).
Keep the reply to 1-2 short sentences.

Context:
{context}

Customer Issue:
{query}"""


def normalize_mode(mode: str) -> str | None:
    """Return 'strict' or 'friendly', or None if invalid."""
    if mode is None:
        return None
    m = str(mode).strip().lower()
    if m in ("strict", "friendly"):
        return m
    return None


def generate_response_from_prompt(prompt: str, temperature: float, max_tokens: int) -> str:
    """
    Call Sarvam chat completions. If SARVAM_API_KEY is missing, return a simulated reply.
    """
    api_key = (os.environ.get("SARVAM_API_KEY") or os.environ.get("SARVAM_API_SUBSCRIPTION_KEY") or "").strip()
    model = (os.environ.get("SARVAM_MODEL") or DEFAULT_SARVAM_MODEL).strip()

    if not api_key:
        return (
            "[Simulated API - set SARVAM_API_KEY] "
            "Here is a concise answer grounded only in the policy context above."
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    print("Calling Sarvam ai")
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        SARVAM_CHAT_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choice = data["choices"][0]
        message = choice.get("message") or {}
        content = message.get("content")
        if content:
            return clean_llm_output(str(content))

        # Some models return text in reasoning_content when content is null.
        reasoning = message.get("reasoning_content")
        if reasoning:
            return clean_llm_output(str(reasoning))

        return clean_llm_output(str(choice))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        return f"[Sarvam API HTTP {e.code}] {err_body}"
    except Exception as e:
        return f"[Sarvam API error] {e}"


def clean_llm_output(response: str) -> str:
    """
    Keep only a clean final customer-facing answer.
    Removes common analysis/step prefixes when present.
    """
    response = (response or "").strip()
    if not response:
        return response

    # Normalize whitespace early.
    response = response.replace("\r", "")
    response = response.replace("`", "").replace('"', "").replace("“", "").replace("”", "")

    starts_with_meta = response.startswith(("1.", "Step", "Analyze", "Analysis"))
    if starts_with_meta:
        response = re.sub(
            r"^\s*(?:\d+[\).\s-]*|step\s*\d*[:.\-\s]*|analyze[:\s\-]*|analysis[:\s\-]*)+",
            "",
            response,
            flags=re.IGNORECASE,
        ).strip()

        sentences = re.split(r"(?<=[.!?])\s+", response)
        for sentence in sentences:
            s = sentence.strip()
            if not s:
                continue
            lower_s = s.lower()
            words = re.findall(r"\b\w+\b", s)
            if any(
                marker in lower_s
                for marker in (
                    "analyze",
                    "analysis",
                    "step",
                    "reasoning",
                    "customer issue",
                    "strict rules",
                    "context",
                )
            ):
                continue
            if len(words) < 5:
                continue
            if not s[0].isupper():
                continue
            start_idx = response.find(s)
            response = response[start_idx:].strip() if start_idx >= 0 else s
            break

    # Drop common list/bullet artifacts and analysis/meta lines.
    cleaned_lines: list[str] = []
    for raw_line in response.splitlines():
        line = raw_line.strip().strip('"').strip("'").strip()
        if not line:
            continue
        line_lower = line.lower()
        if re.match(r"^(?:\*|-|\d+[\).])\s*$", line):
            continue
        if re.match(r"^(?:\*|-|\d+[\).])\s*\"?.*", line):
            line = re.sub(r"^(?:\*|-|\d+[\).])\s*", "", line).strip()
            line_lower = line.lower()
        if any(
            marker in line_lower
            for marker in (
                "analyze",
                "analysis",
                "step",
                "strict rules",
                "customer issue",
                "context:",
            )
        ):
            continue
        cleaned_lines.append(line)

    response = " ".join(cleaned_lines).strip()
    response = re.sub(r"\s+", " ", response).strip()
    if not response:
        return response

    # Remove common trailing commentary that starts after a dash.
    response = re.sub(
        r"\s+-\s+(?:this|that|it)\s+is\b.*$",
        "",
        response,
        flags=re.IGNORECASE,
    ).strip()

    # Keep content starting from first support-style sentence if present.
    support_start = re.search(
        r"(we\b|we['’]re\b|please\b|sorry\b|apologize\b)",
        response,
        flags=re.IGNORECASE,
    )
    if support_start:
        response = response[support_start.start() :].strip()

    # Keep only complete sentences when the model output gets cut.
    sentence_matches = re.findall(r"[^.!?]*[.!?]", response)
    meaningful_sentences = []
    for s in sentence_matches:
        s = s.strip()
        if len(re.findall(r"\b\w+\b", s)) < 4:
            continue
        lower_s = s.lower()
        if any(
            marker in lower_s
            for marker in (
                "the customer",
                "not a perfect fit",
                "analyze",
                "analysis",
                "step",
                "context",
            )
        ):
            continue
        meaningful_sentences.append(s)
    if meaningful_sentences:
        return " ".join(meaningful_sentences[:2]).strip()

    # Fallback: trim any obvious dangling fragment after the last punctuation.
    last_punct = max(response.rfind("."), response.rfind("!"), response.rfind("?"))
    if last_punct > 0:
        return response[: last_punct + 1].strip()

    return response.strip()


def fallback_response_from_docs(docs: list[dict[str, Any]]) -> str:
    """Use top retrieved policy response as a clean fallback."""
    top = docs[0] if docs else {}
    text = str(top.get("original", {}).get("Company Response", "")).strip()
    return text or ESCALATE_MESSAGE


def is_low_quality_response(response: str) -> bool:
    """Basic quality check to avoid returning analysis-style fragments."""
    text = (response or "").strip()
    if len(text) < 20:
        return True
    lower = text.lower()
    bad_markers = (
        "the customer",
        "analyze",
        "analysis",
        "step",
        "not a perfect fit",
        "customer issue",
        "context:",
    )
    return any(marker in lower for marker in bad_markers)


def generate_response(query: str, docs: list[dict[str, Any]], mode: str = "strict") -> str:
    """
    Build a context-aware prompt from retrieved docs, then call Sarvam.
    This matches the simple backend API flow: generate_response(query, docs).
    """
    if not docs:
        return ESCALATE_MESSAGE

    normalized_mode = normalize_mode(mode) or "strict"
    context = "\n".join(
        str(doc.get("original", {}).get("Company Response", "")) for doc in docs
    )
    prompt, temperature, max_tokens = build_prompt(normalized_mode, context, query)
    answer = generate_response_from_prompt(prompt, temperature, max_tokens)
    if is_low_quality_response(answer):
        return fallback_response_from_docs(docs)
    return answer


def build_prompt(mode: str, context: str, query: str) -> tuple[str, float, int]:
    """Return (prompt, temperature, max_tokens) for the given mode."""
    prompt = FINAL_RESPONSE_PROMPT.format(context=context, query=query)
    if mode == "strict":
        return (prompt, STRICT_TEMPERATURE, STRICT_MAX_TOKENS)
    return (prompt, FRIENDLY_TEMPERATURE, FRIENDLY_MAX_TOKENS)


def generate_support_response(
    query: str,
    mode: str,
    bm25: BM25Okapi,
    documents: list[dict[str, Any]],
    *,
    k: int = 3,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> dict[str, Any]:
    """
    Retrieve top-k with BM25, then generate a response (or escalate).

    Returns a dict with:
        response, documents, mode (required)
        scores: BM25 scores for retrieved docs (empty if none); for debugging
    """
    raw_mode = str(mode).strip() if mode is not None else ""
    normalized = normalize_mode(mode)
    if normalized is None:
        return {
            "response": "Invalid mode. Please enter 'strict' or 'friendly'.",
            "documents": [],
            "mode": raw_mode or "(empty)",
            "scores": [],
        }

    docs, scores = get_top_k(query, bm25, documents, k=k)
    if not docs or max(scores) < score_threshold:
        return {
            "response": ESCALATE_MESSAGE,
            "documents": [],
            "mode": normalized,
            "scores": scores,
        }

    answer = generate_response(query, docs, normalized)

    return {
        "response": answer,
        "documents": docs,
        "mode": normalized,
        "scores": scores,
    }


def main() -> None:
    from pathlib import Path

    data_path = Path(__file__).resolve().parent / "data" / "complaints_preprocessed.json"
    if not data_path.is_file():
        print(f"Dataset not found: {data_path}")
        return

    bm25, corpus = build_index(data_path)
    if not corpus:
        print("Dataset is empty.")
        return

    query = input("Customer issue / query: ").strip()
    mode_in = input("Mode (strict / friendly): ").strip()

    print(f"\nMode requested: {mode_in!r}")

    result = generate_support_response(query, mode_in, bm25, corpus)
    print(f"BM25 scores (top 3): {result.get('scores') or '-'}")
    print(f"\nMode used: {result['mode']!r}")
    print(f"\n--- Response ---\n{result['response']}\n")
    print("--- Retrieved documents (cleaned_text) ---")
    if not result["documents"]:
        print("(none - escalation or invalid mode)")
    else:
        for i, doc in enumerate(result["documents"], start=1):
            text = str(doc.get("cleaned_text", ""))
            preview = text if len(text) <= 120 else text[:120] + "..."
            print(f"  {i}. {preview}")


if __name__ == "__main__":
    main()
