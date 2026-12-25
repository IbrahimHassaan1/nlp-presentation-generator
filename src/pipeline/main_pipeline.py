"""
main_pipeline.py
----------------
Full end-to-end pipeline:
  Audio / Text → Keywords → GraphRAG Retrieval → Summarization → Slides

Usage:
  python src/pipeline/main_pipeline.py --audio data/sample_audio.wav
  python src/pipeline/main_pipeline.py --text "deep learning NLP transformers"
  python src/pipeline/main_pipeline.py --text "..." --dataset data/kaggle/arxiv.json
"""

import sys
import os
import json
import argparse
import time

# Make sure src/ is on path when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))


def banner(msg: str):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def run_pipeline(
    audio_path: str = None,
    query_text: str = None,
    dataset_path: str = None,
    dataset_format: str = "auto",
    text_column: str = "text",
    output_path: str = "outputs/generated_presentation.pptx",
    whisper_model: str = "base",
    num_keywords: int = 10,
    top_k_docs: int = 5,
    presentation_title: str = "Literature Review",
    save_graph: bool = True,
    visualize_graph: bool = False,
):
    """
    Run the full pipeline.

    Args:
        audio_path (str|None): Path to audio file (WAV/MP3). If None, query_text is used.
        query_text (str|None): Text query (bypasses speech-to-text).
        dataset_path (str|None): Path to dataset file (CSV/JSON/TXT). If None, loads data/papers.json.
        dataset_format (str): 'auto', 'csv', 'json', 'txt'.
        text_column (str): Column name for text in CSV datasets.
        output_path (str): Where to save the PPTX.
        whisper_model (str): Whisper model size.
        num_keywords (int): Number of keywords to extract.
        top_k_docs (int): Number of docs to retrieve from graph.
        presentation_title (str): Slide deck title.
        save_graph (bool): Save graph to JSON for future reuse.
        visualize_graph (bool): Save graph PNG visualization.
    """
    start = time.time()

    # ── Step 0: Load documents ────────────────────────────────────────────────
    banner("Step 0 — Loading Dataset")

    if dataset_path:
        from src.data.kaggle_loader import load_dataset, enrich_with_keywords
        documents = load_dataset(dataset_path, text_column=text_column)
        documents = enrich_with_keywords(documents)
    else:
        # Load built-in sample
        default_path = os.path.join(os.path.dirname(__file__), "../../data/papers.json")
        if os.path.exists(default_path):
            with open(default_path, "r", encoding="utf-8") as f:
                documents = json.load(f)
            print(f"[Pipeline] Loaded {len(documents)} docs from data/papers.json")
        else:
            print("[Pipeline] No dataset found. Using inline demo data.")
            documents = _demo_documents()

    if not documents:
        print("[Pipeline] No documents loaded. Exiting.")
        return

    # ── Step 1: Speech → Text ─────────────────────────────────────────────────
    banner("Step 1 — Speech to Text")

    if audio_path:
        from src.speech.speech_to_text import transcribe_audio
        transcript = transcribe_audio(audio_path, model_size=whisper_model)
    elif query_text:
        from src.speech.speech_to_text import transcribe_from_text
        transcript = transcribe_from_text(query_text)
    else:
        print("[Pipeline] No audio or text query provided. Using default topic.")
        transcript = "deep learning transformers attention mechanism neural networks"

    print(f"\n[Pipeline] Transcript: {transcript[:200]}...")

    # ── Step 2: Keyword Extraction ────────────────────────────────────────────
    banner("Step 2 — Keyword Extraction")
    from src.nlp.keyword_extractor import extract_keywords
    keywords = extract_keywords(transcript, top_n=num_keywords)
    print(f"[Pipeline] Keywords: {keywords}")

    # ── Step 3: GraphRAG Build + Query ────────────────────────────────────────
    banner("Step 3 — GraphRAG Retrieval")
    from src.nlp.graphrag import GraphRAG
    graph = GraphRAG()
    graph.build_graph(documents)

    retrieved_text = graph.query(keywords, top_k=top_k_docs)

    if save_graph:
        graph.save_graph("outputs/graph_state.json")

    if visualize_graph:
        graph.visualize("outputs/knowledge_graph.png")

    top_nodes = graph.get_top_nodes(top_n=5)
    print(f"[Pipeline] Top hub nodes: {top_nodes}")

    # ── Step 4: Summarization ─────────────────────────────────────────────────
    banner("Step 4 — Summarization")
    from src.nlp.summarizer import generate_summary, bullet_summarize

    if retrieved_text:
        bullets = bullet_summarize(retrieved_text, num_bullets=5)
        full_summary = generate_summary(retrieved_text)
    else:
        print("[Pipeline] No retrieved text — summarizing transcript directly.")
        bullets = bullet_summarize(transcript, num_bullets=5)
        full_summary = generate_summary(transcript)

    print(f"[Pipeline] Summary: {full_summary[:200]}...")

    # ── Step 5: Slide Generation ──────────────────────────────────────────────
    banner("Step 5 — Generating Presentation")
    from src.presentation.ppt_generator import PPTGenerator

    main_topic = keywords[0].title() if keywords else "NLP Overview"
    sub_topics = keywords[1:4]

    ppt = PPTGenerator(
        title=presentation_title,
        subtitle="Speech-Driven Literature Review · GraphRAG Pipeline"
    )

    # Keyword slide
    ppt.add_keyword_slide(keywords, query=transcript[:80])

    # Main content slide
    ppt.add_content_slide(
        title=f"Key Findings: {main_topic}",
        bullets=bullets,
        source="GraphRAG Retrieved Documents"
    )

    # Per-sub-topic slides (if enough keywords)
    for sub in sub_topics:
        sub_text = graph.query([sub], top_k=2)
        if sub_text:
            sub_bullets = bullet_summarize(sub_text, num_bullets=4)
            if sub_bullets:
                ppt.add_content_slide(
                    title=f"Topic: {sub.title()}",
                    bullets=sub_bullets,
                    source=f"Retrieved for '{sub}'"
                )

    # Full summary slide
    ppt.add_summary_slide(
        topic="Overview Summary",
        summary=full_summary,
        source="BART-Large-CNN Summarization"
    )

    # Thank you
    ppt.add_thank_you_slide()

    path = ppt.save(output_path)

    # ── Done ──────────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    banner(f"✅ Done in {elapsed:.1f}s")
    print(f"  Presentation: {path}")
    print(f"  Slides generated: {ppt.slide_count}")
    print(f"  Documents used: {len(documents)}")
    print(f"  Keywords found: {keywords}")
    print()


def _demo_documents():
    """Built-in fallback demo documents."""
    return [
        {"title": "Attention Is All You Need", "text": "Transformers use self-attention mechanisms to process sequences in parallel, eliminating recurrence entirely. Multi-head attention captures different representation subspaces simultaneously, enabling superior modeling of long-range dependencies in NLP tasks.", "keywords": ["transformer", "attention", "self-attention", "nlp", "parallel"]},
        {"title": "BERT: Pre-training of Deep Bidirectional Transformers", "text": "BERT introduces bidirectional pre-training using masked language modeling and next sentence prediction. Fine-tuning on downstream tasks achieves state-of-the-art results in question answering, text classification, and named entity recognition.", "keywords": ["bert", "pretraining", "bidirectional", "fine-tuning", "language model"]},
        {"title": "GPT-3: Language Models are Few-Shot Learners", "text": "Large language models with billions of parameters can perform few-shot learning without gradient updates. In-context learning from prompts enables GPT-3 to tackle translation, QA, and code generation tasks.", "keywords": ["gpt", "few-shot", "language model", "in-context learning", "prompt"]},
        {"title": "Graph Neural Networks Survey", "text": "GNNs generalize deep learning to graph-structured data using message passing between nodes. Applications include molecular property prediction, social network analysis, and knowledge graph reasoning.", "keywords": ["gnn", "graph", "message passing", "knowledge graph", "neural network"]},
        {"title": "Retrieval-Augmented Generation", "text": "RAG combines dense retrieval with sequence-to-sequence generation to ground language model outputs in retrieved documents. This reduces hallucination and improves factual accuracy in open-domain QA.", "keywords": ["rag", "retrieval", "generation", "hallucination", "open-domain"]},
        {"title": "Deep Learning for NLP", "text": "Deep neural networks have revolutionized natural language processing by learning hierarchical representations from raw text. CNNs, RNNs, and Transformers each offer different inductive biases for sequence modeling.", "keywords": ["deep learning", "nlp", "rnn", "cnn", "representation learning"]},
        {"title": "Knowledge Graphs in NLP", "text": "Knowledge graphs encode entities and relations as structured triples, enabling semantic search, question answering, and fact verification. Integration with neural models bridges symbolic and subsymbolic AI.", "keywords": ["knowledge graph", "entity", "relation", "semantic", "question answering"]},
        {"title": "Summarization with BART", "text": "BART is a denoising autoencoder for pretraining sequence-to-sequence models. It excels at abstractive summarization, achieving state-of-the-art ROUGE scores on CNN/DailyMail and XSum benchmarks.", "keywords": ["bart", "summarization", "abstractive", "rouge", "seq2seq"]},
    ]


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Speech-Driven Literature Review Presentation Generator"
    )
    parser.add_argument("--audio",    type=str, help="Path to audio file (WAV/MP3)")
    parser.add_argument("--text",     type=str, help="Text query (bypasses speech-to-text)")
    parser.add_argument("--dataset",  type=str, help="Path to dataset file (CSV/JSON/TXT)")
    parser.add_argument("--col",      type=str, default="text", help="Text column for CSV datasets")
    parser.add_argument("--output",   type=str, default="outputs/generated_presentation.pptx")
    parser.add_argument("--model",    type=str, default="base", help="Whisper model size")
    parser.add_argument("--title",    type=str, default="Literature Review")
    parser.add_argument("--keywords", type=int, default=10)
    parser.add_argument("--topk",     type=int, default=5)
    parser.add_argument("--visualize", action="store_true", help="Save graph visualization PNG")
    args = parser.parse_args()

    run_pipeline(
        audio_path=args.audio,
        query_text=args.text,
        dataset_path=args.dataset,
        text_column=args.col,
        output_path=args.output,
        whisper_model=args.model,
        presentation_title=args.title,
        num_keywords=args.keywords,
        top_k_docs=args.topk,
        visualize_graph=args.visualize,
    )
