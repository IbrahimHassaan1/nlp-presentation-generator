"""
kaggle_loader.py
----------------
Download and load datasets from Kaggle into the GraphRAG pipeline.

Supported dataset formats:
  - CSV  (must have a text column)
  - JSON (list of {"text": ..., "keywords": [...]} OR flat text)
  - TXT  (plain text, one document per line or full file)

Setup (one-time):
  1. Go to https://www.kaggle.com/settings → Account → API → Create New Token
  2. Save the downloaded kaggle.json to ~/.kaggle/kaggle.json
  3. chmod 600 ~/.kaggle/kaggle.json   (Linux/Mac)
  
  OR set environment variables:
    KAGGLE_USERNAME=...
    KAGGLE_KEY=...

Recommended datasets for this project:
  - "Cornell-University/arxiv"           → arxiv-metadata-oai-snapshot.json
  - "snap/amazon-fine-food-reviews"      → Reviews.csv (text field)
  - "uciml/news-aggregator-dataset"      → uci-news-aggregator.csv
  - "nikhilmittal/pubmed-biomedical-text"→ biomedical papers
"""

import os
import json
import csv
from typing import List, Dict, Optional
from pathlib import Path


# ── Kaggle Download ────────────────────────────────────────────────────────────

def download_dataset(
    dataset_slug: str,
    download_path: str = "data/kaggle",
    unzip: bool = True
) -> str:
    """
    Download a Kaggle dataset by its slug (owner/dataset-name).

    Args:
        dataset_slug (str): e.g. "Cornell-University/arxiv"
        download_path (str): Local folder to save files.
        unzip (bool): Whether to unzip after download.

    Returns:
        str: Path to the downloaded data folder.
    """
    try:
        import kaggle
    except ImportError:
        raise ImportError(
            "Kaggle package not installed. Run: pip install kaggle\n"
            "Then set up your API token at https://www.kaggle.com/settings"
        )

    os.makedirs(download_path, exist_ok=True)
    print(f"[Kaggle] Downloading dataset: {dataset_slug}")
    print(f"[Kaggle] Saving to: {download_path}")

    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        dataset_slug,
        path=download_path,
        unzip=unzip,
        quiet=False
    )
    print(f"[Kaggle] Download complete.")
    return download_path


def list_kaggle_files(folder: str) -> List[str]:
    """List all downloadable files in a local Kaggle data folder."""
    path = Path(folder)
    if not path.exists():
        return []
    return [str(f) for f in path.rglob("*") if f.is_file()]


# ── Dataset Loaders ────────────────────────────────────────────────────────────

def load_csv(
    filepath: str,
    text_column: str = "text",
    title_column: Optional[str] = None,
    max_rows: int = 500
) -> List[Dict]:
    """
    Load a CSV file and extract documents.

    Args:
        filepath (str): Path to CSV file.
        text_column (str): Column name containing document text.
        title_column (str|None): Optional column for document titles.
        max_rows (int): Max number of rows to load.

    Returns:
        list[dict]: List of {"title": ..., "text": ..., "keywords": []} dicts.
    """
    documents = []
    print(f"[Loader] Loading CSV: {filepath} (column='{text_column}')")

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []

        if text_column not in headers:
            # Try to auto-detect text column
            candidates = [h for h in headers if any(
                kw in h.lower() for kw in ["text", "abstract", "body", "content", "summary", "description"]
            )]
            if candidates:
                text_column = candidates[0]
                print(f"[Loader] Auto-detected text column: '{text_column}'")
            else:
                raise ValueError(
                    f"Column '{text_column}' not found. Available: {headers}"
                )

        for i, row in enumerate(reader):
            if i >= max_rows:
                break
            text = row.get(text_column, "").strip()
            if len(text) < 50:
                continue
            title = row.get(title_column, f"Document {i+1}") if title_column else f"Document {i+1}"
            documents.append({"title": title, "text": text, "keywords": []})

    print(f"[Loader] Loaded {len(documents)} documents from CSV.")
    return documents


def load_json(filepath: str, max_rows: int = 500) -> List[Dict]:
    """
    Load a JSON file of documents.

    Accepts two formats:
      1. List of {"text": ..., "keywords": [...], "title": ...}
      2. arXiv-style: {"id": ..., "title": ..., "abstract": ...}

    Args:
        filepath (str): Path to JSON file.
        max_rows (int): Max documents to load.

    Returns:
        list[dict]: Normalized document list.
    """
    print(f"[Loader] Loading JSON: {filepath}")
    documents = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        # Handle both JSON array and newline-delimited JSON (NDJSON)
        content = f.read().strip()

    if content.startswith("["):
        data = json.loads(content)
    else:
        # NDJSON
        data = [json.loads(line) for line in content.splitlines() if line.strip()]

    for i, item in enumerate(data[:max_rows]):
        # Normalize
        text = (
            item.get("text") or
            item.get("abstract") or
            item.get("body") or
            item.get("content") or
            item.get("summary") or ""
        ).strip()

        if len(text) < 50:
            continue

        title = item.get("title", f"Document {i+1}")
        keywords = item.get("keywords", item.get("categories", []))
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.split(",")]

        documents.append({"title": title, "text": text, "keywords": keywords})

    print(f"[Loader] Loaded {len(documents)} documents from JSON.")
    return documents


def load_txt(filepath: str, split_by: str = "newline") -> List[Dict]:
    """
    Load a plain text file as documents.

    Args:
        filepath (str): Path to .txt file.
        split_by (str): 'newline' = one doc per line; 'file' = whole file as one doc.

    Returns:
        list[dict]: Document list.
    """
    print(f"[Loader] Loading TXT: {filepath}")
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    if split_by == "file":
        return [{"title": Path(filepath).stem, "text": content, "keywords": []}]

    lines = [l.strip() for l in content.splitlines() if len(l.strip()) > 50]
    documents = [{"title": f"Line {i+1}", "text": l, "keywords": []} for i, l in enumerate(lines)]
    print(f"[Loader] Loaded {len(documents)} documents from TXT.")
    return documents


# ── Auto-detect and load ──────────────────────────────────────────────────────

def load_dataset(filepath: str, **kwargs) -> List[Dict]:
    """
    Auto-detect file format and load accordingly.

    Args:
        filepath (str): Path to the data file.
        **kwargs: Passed to the specific loader.

    Returns:
        list[dict]: Loaded documents.
    """
    ext = Path(filepath).suffix.lower()
    if ext == ".csv":
        return load_csv(filepath, **kwargs)
    elif ext in (".json", ".jsonl", ".ndjson"):
        return load_json(filepath, **kwargs)
    elif ext == ".txt":
        return load_txt(filepath, **kwargs)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: .csv, .json, .txt")


# ── Auto-inject keywords if missing ───────────────────────────────────────────

def enrich_with_keywords(documents: List[Dict], top_n: int = 8) -> List[Dict]:
    """
    For any document without keywords, auto-extract them using YAKE.

    Args:
        documents (list[dict]): Document list.
        top_n (int): Keywords per document.

    Returns:
        list[dict]: Documents with keywords filled in.
    """
    from src.nlp.keyword_extractor import extract_keywords

    enriched = 0
    for doc in documents:
        if not doc.get("keywords"):
            doc["keywords"] = extract_keywords(doc["text"], top_n=top_n)
            enriched += 1

    if enriched:
        print(f"[Loader] Auto-extracted keywords for {enriched} documents.")
    return documents


# ── Recommended Kaggle Datasets ───────────────────────────────────────────────

RECOMMENDED_DATASETS = {
    "arxiv": {
        "slug": "Cornell-University/arxiv",
        "description": "1.7M+ arXiv scientific papers with titles & abstracts",
        "text_column": "abstract",
        "format": "json"
    },
    "pubmed": {
        "slug": "owaiskhan9654/pubmed-abstracts",
        "description": "PubMed biomedical paper abstracts",
        "text_column": "abstract",
        "format": "csv"
    },
    "news": {
        "slug": "rmisra/news-headlines-dataset-for-sarcasm-detection",
        "description": "News headlines dataset",
        "text_column": "headline",
        "format": "json"
    },
    "wiki": {
        "slug": "jkkphys/english-wikipedia-articles-20170820-sqlite",
        "description": "Wikipedia articles",
        "text_column": "text",
        "format": "csv"
    }
}


def print_recommended_datasets():
    """Print a list of recommended Kaggle datasets for this project."""
    print("\n📊 Recommended Kaggle Datasets:")
    print("=" * 55)
    for name, info in RECOMMENDED_DATASETS.items():
        print(f"\n  [{name}]")
        print(f"  Slug   : {info['slug']}")
        print(f"  Desc   : {info['description']}")
        print(f"  Format : {info['format']}")
    print("\n  Usage:")
    print("  >>> from src.data.kaggle_loader import download_dataset, load_dataset")
    print("  >>> download_dataset('Cornell-University/arxiv', 'data/kaggle')")
    print("  >>> docs = load_dataset('data/kaggle/arxiv-metadata-oai-snapshot.json')")
    print()
