"""
Build the graph from edge_list and compute graph features.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .feature_defs import compute_graph_features

EDGE_PATH = Path("data/edge_list.parquet")
GRAPH_NODE_PATH = Path("data/node_graph_features.parquet")
ADJ_LIST_PATH = Path("data/edge_list.parquet")  # reuse canonical edge list


def main() -> None:
    if not EDGE_PATH.exists():
        from src.data.preprocess import main as preprocess_main
        print("Edge list not found. Running preprocess...")
        preprocess_main()

    edges = pd.read_parquet(EDGE_PATH)
    graph_feats, _ = compute_graph_features(edges)
    GRAPH_NODE_PATH.parent.mkdir(parents=True, exist_ok=True)
    graph_feats.to_parquet(GRAPH_NODE_PATH, index=False)
    print(f"Wrote graph node features to {GRAPH_NODE_PATH}")


if __name__ == "__main__":
    main()

