"""LLM module for generating answers with cached pipeline."""

from functools import lru_cache
from config import LLM_MODEL


@lru_cache(maxsize=1)
def _get_pipeline():
    """Cache the HuggingFace pipeline to avoid reloading the model on every request."""
    from transformers import pipeline as hf_pipeline
    return hf_pipeline("text2text-generation", model=LLM_MODEL, max_new_tokens=200, device=-1)


def _make_prompt(query: str, context: str) -> str:
    return f"Answer the question based on the provided context.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"


def _fallback_answer(query: str, context: str) -> str:
    """Extract the most relevant sentences from context."""
    sentences = context.replace("\n", " ").split(". ")
    query_words = query.lower().split()

    scored = sorted(
        ((sum(1 for w in query_words if w in s.lower()), s) for s in sentences),
        key=lambda x: x[0], reverse=True
    )
    relevant = [s[1] for s in scored if s[0] > 0][:3]

    if relevant:
        answer = ". ".join(relevant)
        return answer if answer.endswith(".") else answer + "."
    
    first = ". ".join(sentences[:2])
    return f"Based on the document: {first}." if first else "I couldn't find a direct answer. Please try rephrasing."


def generate_answer(query: str, context: str) -> str:
    """Generate an answer using the context documents and query."""
    try:
        pipe = _get_pipeline()
        result = pipe(_make_prompt(query, context), max_new_tokens=200)
        return result[0]["generated_text"]
    except Exception:
        return _fallback_answer(query, context)
