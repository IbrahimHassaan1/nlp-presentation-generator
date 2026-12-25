"""
summarizer.py
-------------
Text summarization using facebook/bart-large-cnn.
Falls back gracefully if GPU is unavailable.
"""

from typing import Optional

_summarizer = None  # lazy-load to avoid startup delays


def _get_summarizer():
    """Load summarizer pipeline once and cache it."""
    global _summarizer
    if _summarizer is None:
        try:
            from transformers import pipeline
            print("[Summarizer] Loading facebook/bart-large-cnn (first run may download ~1.6 GB)...")
            _summarizer = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                device=-1  # CPU; set to 0 for GPU
            )
            print("[Summarizer] Model loaded.")
        except Exception as e:
            raise RuntimeError(f"Failed to load summarization model: {e}")
    return _summarizer


def generate_summary(
    text: str,
    max_length: int = 130,
    min_length: int = 40,
    chunk_size: int = 900
) -> str:
    """
    Generate a concise summary of the input text.
    Handles long texts by chunking.

    Args:
        text (str): Input text to summarize.
        max_length (int): Max tokens in summary.
        min_length (int): Min tokens in summary.
        chunk_size (int): Word chunk size for long texts.

    Returns:
        str: Summary string.
    """
    if not text or len(text.strip()) < 50:
        return text.strip()

    summarizer = _get_summarizer()
    words = text.split()

    # If short enough, summarize directly
    if len(words) <= chunk_size:
        result = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True
        )
        return result[0]["summary_text"]

    # Chunk long texts, summarize each, then merge
    print(f"[Summarizer] Long text detected ({len(words)} words). Chunking...")
    chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
    partial_summaries = []

    for idx, chunk in enumerate(chunks):
        print(f"[Summarizer] Summarizing chunk {idx + 1}/{len(chunks)}...")
        result = summarizer(
            chunk,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True
        )
        partial_summaries.append(result[0]["summary_text"])

    merged = " ".join(partial_summaries)

    # Final summarization pass over merged summaries
    if len(partial_summaries) > 1:
        print("[Summarizer] Final merge pass...")
        final = summarizer(
            merged,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True
        )
        return final[0]["summary_text"]

    return merged


def bullet_summarize(text: str, num_bullets: int = 4) -> list:
    """
    Generate a list of bullet-point sentences from a summary.

    Args:
        text (str): Input text.
        num_bullets (int): Number of bullet points to return.

    Returns:
        list[str]: List of bullet point strings.
    """
    summary = generate_summary(text)
    # Split on sentence boundaries
    import re
    sentences = re.split(r'(?<=[.!?])\s+', summary)
    bullets = [s.strip() for s in sentences if len(s.strip()) > 10]
    return bullets[:num_bullets] if len(bullets) >= num_bullets else bullets
