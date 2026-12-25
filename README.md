# 🎤📊 Speech-Driven Literature Review Generator — GraphRAG NLP Pipeline

**NLP Module 25CSAI05H | British University in Egypt**

---

## 🧠 What it does

Converts a **spoken query** (or typed text) into a **fully formatted PowerPoint presentation** by:

```
Audio/Text → Whisper STT → YAKE Keywords → GraphRAG Retrieval → BART Summary → PPTX Slides
```

---

## 📁 Project Structure

```
nlp_presentation_generator/
├── data/
│   ├── papers.json              ← Built-in sample NLP papers dataset
│   └── kaggle/                  ← Kaggle datasets go here
│
├── src/
│   ├── speech/
│   │   └── speech_to_text.py    ← Whisper transcription
│   ├── nlp/
│   │   ├── summarizer.py        ← BART-large-CNN summarization
│   │   ├── keyword_extractor.py ← YAKE / TF-IDF / regex keywords
│   │   └── graphrag.py          ← NetworkX knowledge graph + retrieval
│   ├── presentation/
│   │   └── ppt_generator.py     ← Styled python-pptx slide builder
│   ├── data/
│   │   └── kaggle_loader.py     ← Kaggle API download + CSV/JSON/TXT loader
│   └── pipeline/
│       └── main_pipeline.py     ← Full end-to-end pipeline + CLI
│
├── notebooks/
│   └── GraphRAG_NLP_Pipeline.ipynb  ← ⭐ Google Colab notebook (run this!)
│
├── outputs/                     ← Generated PPTX and graph PNG
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Option 1 — Google Colab (Recommended)
Open `notebooks/GraphRAG_NLP_Pipeline.ipynb` in Google Colab and run all cells.

### Option 2 — Local

```bash
# 1. Install dependencies
pip install -r requirements.txt

# Also install ffmpeg for Whisper:
# Ubuntu: sudo apt install ffmpeg
# Mac:    brew install ffmpeg

# 2. Run with text query (no audio needed)
python src/pipeline/main_pipeline.py --text "deep learning transformers NLP"

# 3. Run with audio file
python src/pipeline/main_pipeline.py --audio data/sample_audio.wav

# 4. Run with Kaggle dataset
python src/pipeline/main_pipeline.py \
    --text "transformer attention mechanism" \
    --dataset data/kaggle/arxiv-metadata-oai-snapshot.json \
    --title "Transformer Survey"
```

---

## 🗂️ Using Kaggle Datasets

### Step 1 — Get API Token
1. Go to [kaggle.com/settings](https://www.kaggle.com/settings) → **Account** → **API** → **Create New Token**
2. Save `kaggle.json` to `~/.kaggle/kaggle.json`
3. `chmod 600 ~/.kaggle/kaggle.json`

### Step 2 — Download a Dataset

```python
from src.data.kaggle_loader import download_dataset, load_dataset, print_recommended_datasets

# See what's available
print_recommended_datasets()

# Download arXiv papers (1.7M scientific papers)
download_dataset("Cornell-University/arxiv", "data/kaggle")

# Load the data
documents = load_dataset("data/kaggle/arxiv-metadata-oai-snapshot.json", max_rows=500)
```

### Recommended Datasets

| Dataset | Slug | Best for |
|---------|------|----------|
| arXiv papers (1.7M) | `Cornell-University/arxiv` | Scientific literature |
| PubMed abstracts | `owaiskhan9654/pubmed-abstracts` | Biomedical NLP |
| BBC News | `pariza/bbc-news-summary` | News summarization |
| News Headlines | `rmisra/news-headlines-dataset-for-sarcasm-detection` | NLP classification |

---

## 🧩 Module Overview

### `speech_to_text.py`
- **Whisper** (`base` / `small` / `medium` model)
- `transcribe_audio(path)` → transcribed string
- `transcribe_from_text(text)` → bypass for testing

### `keyword_extractor.py`
- **YAKE** (statistical, no training required) ← primary
- **TF-IDF** (good for corpora)
- **Regex + frequency** (fallback)
- `extract_keywords(text, top_n=10)` → list

### `graphrag.py`
- `GraphRAG.build_graph(documents)` → builds NetworkX graph
- `GraphRAG.query(keywords, top_k=5)` → BFS retrieval
- `GraphRAG.visualize()` → saves graph PNG
- `GraphRAG.save_graph()` / `load_graph()` → JSON persistence

### `summarizer.py`
- `generate_summary(text)` → handles long texts via chunking
- `bullet_summarize(text, num_bullets=4)` → list of bullets

### `ppt_generator.py`
- Dark navy/teal theme
- `add_content_slide(title, bullets)` → styled slide
- `add_keyword_slide(keywords)` → keyword grid
- `add_thank_you_slide()` → closing slide

### `kaggle_loader.py`
- `download_dataset(slug, path)` → downloads from Kaggle
- `load_dataset(filepath)` → auto-detects CSV/JSON/TXT
- `enrich_with_keywords(documents)` → auto-extracts missing keywords

---

## 📐 Evaluation Metrics

```python
from rouge_score import rouge_scorer
scorer = rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'])
scores = scorer.score(reference_text, generated_summary)
```

---

## 💡 Impress Your Examiners

Highlight in your report:
- **Graph-based retrieval** vs traditional flat-vector RAG
- **Multi-modal pipeline** (speech input → slide output)
- **Kaggle dataset integration** showing real-world scalability
- **ROUGE evaluation** validating summary quality
