from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import networkx as nx
import numpy as np
import pandas as pd

from src.models.baseline import score_addresses as baseline_score
from src.explain.shap_explain import reasons_for_address
from src.explain.gnn_explain import explain_neighborhood

FEATURE_PATH = Path("data/address_features.parquet")
GRAPH_NODE_PATH = Path("data/node_graph_features.parquet")
EDGE_PATH = Path("data/edge_list.parquet")
LABELS_PATH = Path("examples/sample_labels.csv")
MODEL_DIR = Path("models")


def _ensure_artifacts() -> None:
    if not FEATURE_PATH.exists() or not EDGE_PATH.exists():
        from src.data.preprocess import main as preprocess_main
        preprocess_main()
    if not GRAPH_NODE_PATH.exists():
        from src.features.build_graph import main as build_graph_main
        build_graph_main()


def _load_features() -> pd.DataFrame:
    base = pd.read_parquet(FEATURE_PATH)
    graph = pd.read_parquet(GRAPH_NODE_PATH) if GRAPH_NODE_PATH.exists() else pd.DataFrame(columns=["address"])
    df = base.merge(graph, on="address", how="left").fillna(0)
    return df


def _load_graph() -> nx.Graph:
    edges = pd.read_parquet(EDGE_PATH)
    G = nx.Graph()
    for _, row in edges.iterrows():
        u = row["from"]
        v = row["to"]
        w = float(row.get("value_eth", 0.0) or 0.0)
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
        else:
            G.add_edge(u, v, weight=w)
    return G


def _score_with_supervised(df: pd.DataFrame, model_name: str = "xgb") -> pd.DataFrame | None:
    try:
        if model_name == "xgb" and (MODEL_DIR / "xgb.pkl").exists():
            model = joblib.load(MODEL_DIR / "xgb.pkl")
        elif (MODEL_DIR / "rf.pkl").exists():
            model = joblib.load(MODEL_DIR / "rf.pkl")
            model_name = "rf"
        else:
            return None
        X = df.drop(columns=["address", "first_seen", "last_seen"], errors="ignore")
        prob = model.predict_proba(X.values)[:, 1]
        out = df[["address"]].copy()
        out["anomaly_score"] = prob
        out["model"] = model_name
        return out
    except Exception:
        return None


def score_addresses(addresses: List[str]) -> Dict[str, Dict[str, object]]:
    _ensure_artifacts()
    df = _load_features()
    G = _load_graph()

    # Filter feature rows for requested addresses
    subset = df[df["address"].isin(addresses)].copy()
    # If some addresses missing, we won't fetch remote in this demo; they will be skipped
    if subset.empty:
        # Return error-like message
        return {addr: {"error": "Address not found in local data. Provide API key to fetch or generate data."} for addr in addresses}

    # Try supervised
    sup = _score_with_supervised(subset)
    if sup is None:
        # Fallback unsupervised
        unsup = baseline_score(subset)
        scores_df = unsup
    else:
        scores_df = sup

    # Explanations and neighbors
    results: Dict[str, Dict[str, object]] = {}
    scored = scores_df.set_index("address")
    for addr in addresses:
        if addr not in scored.index:
            results[addr] = {"error": "Address not found in local data"}
            continue
        score = float(scored.loc[addr, "anomaly_score"])
        model = str(scored.loc[addr, "model"])
        # Reasons (simple rule-based for demo)
        row = subset[subset["address"] == addr].drop(columns=["address"], errors="ignore")
        reasons = reasons_for_address(None, row, k=3)
        # Neighbors
        subgraph = explain_neighborhood(G, addr, top_k=5)
        results[addr] = {"score": score, "model": model, "top_reasons": reasons, "neighbors": subgraph.get("edges", [])}
    return results

