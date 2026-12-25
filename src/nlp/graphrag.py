"""
graphrag.py
-----------
Graph-based Retrieval Augmented Generation (GraphRAG).

Architecture:
  - Nodes = keywords / concepts
  - Edges = co-occurrence in same document, weighted by frequency
  - Retrieval = BFS/neighbor expansion from query keywords → collect source texts
"""

import json
from typing import List, Dict, Optional
from collections import defaultdict


class GraphRAG:
    """
    A lightweight GraphRAG system using NetworkX.
    
    Supports:
      - Building a graph from a list of documents
      - Querying by keyword to retrieve relevant texts
      - Saving / loading the graph to JSON
    """

    def __init__(self):
        try:
            import networkx as nx
            self.graph = nx.Graph()
        except ImportError:
            raise ImportError("NetworkX not installed. Run: pip install networkx")

        self._edge_texts: Dict[tuple, List[str]] = defaultdict(list)  # edge → source texts

    # ── Build ─────────────────────────────────────────────────────────────────

    def build_graph(self, documents: List[Dict]) -> None:
        """
        Build knowledge graph from a list of document dicts.

        Each document must have:
          - "text" (str): The document content
          - "keywords" (list[str]): Pre-extracted keywords

        Args:
            documents (list[dict]): List of {"text": ..., "keywords": [...]} dicts.
        """
        print(f"[GraphRAG] Building graph from {len(documents)} documents...")
        import networkx as nx

        for doc in documents:
            keywords = [k.lower().strip() for k in doc.get("keywords", [])]
            text = doc.get("text", "")
            title = doc.get("title", "")

            # Add keyword nodes
            for kw in keywords:
                if not self.graph.has_node(kw):
                    self.graph.add_node(kw, count=0)
                self.graph.nodes[kw]["count"] = self.graph.nodes[kw].get("count", 0) + 1

            # Add edges between co-occurring keywords
            for i in range(len(keywords)):
                for j in range(i + 1, len(keywords)):
                    u, v = keywords[i], keywords[j]
                    edge_key = (min(u, v), max(u, v))
                    if self.graph.has_edge(u, v):
                        self.graph[u][v]["weight"] += 1
                    else:
                        self.graph.add_edge(u, v, weight=1)
                    # Store the source text on this edge
                    self._edge_texts[edge_key].append({"title": title, "text": text})

        print(f"[GraphRAG] Graph built: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges.")

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(
        self,
        keywords: List[str],
        top_k: int = 5,
        depth: int = 2
    ) -> str:
        """
        Retrieve relevant text based on keyword matches using BFS expansion.

        Args:
            keywords (list[str]): Query keywords.
            top_k (int): Max number of source documents to return.
            depth (int): BFS expansion depth (1 = direct neighbors only).

        Returns:
            str: Concatenated relevant texts.
        """
        keywords = [k.lower().strip() for k in keywords]
        visited_nodes = set()
        collected_texts = []

        for kw in keywords:
            if kw not in self.graph:
                continue
            # BFS
            frontier = {kw}
            for _ in range(depth):
                next_frontier = set()
                for node in frontier:
                    if node in visited_nodes:
                        continue
                    visited_nodes.add(node)
                    neighbors = list(self.graph.neighbors(node))
                    # Sort neighbors by edge weight (relevance)
                    neighbors.sort(
                        key=lambda n: self.graph[node][n].get("weight", 0),
                        reverse=True
                    )
                    for neighbor in neighbors[:5]:
                        edge_key = (min(node, neighbor), max(node, neighbor))
                        for doc in self._edge_texts.get(edge_key, []):
                            if doc not in collected_texts:
                                collected_texts.append(doc)
                        next_frontier.add(neighbor)
                frontier = next_frontier

        if not collected_texts:
            print("[GraphRAG] No matching documents found for keywords.")
            return ""

        # Deduplicate and limit
        seen_texts = set()
        unique_texts = []
        for doc in collected_texts:
            if doc["text"] not in seen_texts:
                seen_texts.add(doc["text"])
                unique_texts.append(doc)
            if len(unique_texts) >= top_k:
                break

        retrieved = "\n\n".join(
            [f"[{d.get('title', 'Document')}] {d['text']}" for d in unique_texts]
        )
        print(f"[GraphRAG] Retrieved {len(unique_texts)} relevant documents.")
        return retrieved

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_graph(self, path: str = "graph_state.json") -> None:
        """Save graph to JSON for reuse."""
        import networkx as nx
        data = nx.node_link_data(self.graph)
        data["edge_texts"] = {
            f"{k[0]}||{k[1]}": v for k, v in self._edge_texts.items()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[GraphRAG] Graph saved to {path}")

    def load_graph(self, path: str = "graph_state.json") -> None:
        """Load previously saved graph."""
        import networkx as nx
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        edge_texts_raw = data.pop("edge_texts", {})
        self.graph = nx.node_link_graph(data)
        self._edge_texts = {
            tuple(k.split("||")): v for k, v in edge_texts_raw.items()
        }
        print(f"[GraphRAG] Graph loaded: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges.")

    # ── Utilities ─────────────────────────────────────────────────────────────

    def get_top_nodes(self, top_n: int = 10) -> List[tuple]:
        """Return the most connected (hub) nodes in the graph."""
        degrees = sorted(
            self.graph.degree(), key=lambda x: x[1], reverse=True
        )
        return degrees[:top_n]

    def visualize(self, output_path: str = "graph.png") -> None:
        """Save a visualization of the graph (requires matplotlib)."""
        try:
            import matplotlib.pyplot as plt
            import networkx as nx

            plt.figure(figsize=(14, 10))
            pos = nx.spring_layout(self.graph, k=0.5, seed=42)
            degrees = dict(self.graph.degree())
            node_sizes = [300 + degrees[n] * 100 for n in self.graph.nodes()]
            nx.draw_networkx(
                self.graph, pos,
                node_size=node_sizes,
                node_color="#4A90D9",
                font_size=8,
                font_color="white",
                edge_color="#cccccc",
                alpha=0.85
            )
            plt.title("GraphRAG Knowledge Graph", fontsize=14)
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(output_path, dpi=150)
            plt.close()
            print(f"[GraphRAG] Graph visualization saved to {output_path}")
        except Exception as e:
            print(f"[GraphRAG] Could not visualize: {e}")
