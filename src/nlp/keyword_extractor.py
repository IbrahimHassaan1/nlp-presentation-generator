"""
keyword_extractor.py
--------------------
Multi-strategy keyword extraction:
  1. YAKE (preferred — statistical, no model needed)
  2. TF-IDF (fallback for corpora)
  3. Regex-based (last resort)
"""

import re
from typing import List, Dict
from collections import Counter


# ── YAKE (preferred) ──────────────────────────────────────────────────────────

def extract_keywords_yake(text: str, top_n: int = 10) -> List[str]:
    """
    Extract keywords using YAKE (Yet Another Keyword Extractor).
    Statistical, language-agnostic, no training needed.

    Args:
        text (str): Input text.
        top_n (int): Number of keywords to return.

    Returns:
        list[str]: Top keywords.
    """
    try:
        import yake
        kw_extractor = yake.KeywordExtractor(
            lan="en",
            n=2,            # allow bigrams
            dedupLim=0.7,
            top=top_n,
            features=None
        )
        keywords = kw_extractor.extract_keywords(text)
        return [kw for kw, score in keywords]
    except ImportError:
        print("[Keywords] YAKE not installed. Falling back to regex. Run: pip install yake")
        return extract_keywords_simple(text, top_n)


# ── TF-IDF (good for corpora) ─────────────────────────────────────────────────

def extract_keywords_tfidf(documents: List[str], top_n: int = 10) -> List[str]:
    """
    Extract top keywords across a corpus using TF-IDF.

    Args:
        documents (list[str]): List of texts.
        top_n (int): Number of keywords.

    Returns:
        list[str]: Top keywords.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=500
        )
        tfidf_matrix = vectorizer.fit_transform(documents)
        feature_names = vectorizer.get_feature_names_out()
        mean_scores = tfidf_matrix.mean(axis=0).A1
        top_indices = mean_scores.argsort()[::-1][:top_n]
        return [feature_names[i] for i in top_indices]
    except ImportError:
        print("[Keywords] sklearn not installed. Falling back to simple extraction.")
        return extract_keywords_simple(" ".join(documents), top_n)


# ── Simple regex fallback ──────────────────────────────────────────────────────

STOPWORDS = {
    "the", "a", "an", "is", "in", "of", "and", "to", "for", "on",
    "that", "this", "with", "are", "was", "as", "at", "be", "by",
    "it", "its", "not", "or", "we", "they", "have", "has", "from",
    "can", "do", "about", "which", "also", "been", "than", "more",
    "our", "their", "into", "these", "use", "using", "used"
}


def extract_keywords_simple(text: str, top_n: int = 10) -> List[str]:
    """
    Simple frequency-based keyword extraction with stopword removal.

    Args:
        text (str): Input text.
        top_n (int): Number of keywords.

    Returns:
        list[str]: Top keywords.
    """
    words = re.findall(r'\b[a-z][a-z\-]{2,}\b', text.lower())
    filtered = [w for w in words if w not in STOPWORDS and len(w) > 3]
    freq = Counter(filtered)
    return [word for word, _ in freq.most_common(top_n)]


# ── Main API ──────────────────────────────────────────────────────────────────

def extract_keywords(text: str, top_n: int = 10, method: str = "yake") -> List[str]:
    """
    Extract keywords from text. Tries YAKE first, falls back automatically.

    Args:
        text (str): Input text.
        top_n (int): Number of keywords.
        method (str): 'yake', 'tfidf', or 'simple'.

    Returns:
        list[str]: Extracted keywords.
    """
    if not text or len(text.strip()) < 20:
        return []

    if method == "yake":
        kws = extract_keywords_yake(text, top_n)
    elif method == "tfidf":
        kws = extract_keywords_tfidf([text], top_n)
    else:
        kws = extract_keywords_simple(text, top_n)

    print(f"[Keywords] Extracted {len(kws)} keywords: {kws[:5]}...")
    return kws
