"""
Feature computation utilities: per-address features and graph features.
"""

from __future__ import annotations

from typing import Dict, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from community import community_louvain  # python-louvain


def compute_graph_features(edge_df: pd.DataFrame) -> Tuple[pd.DataFrame, nx.Graph]:
    """
    Build a directed multigraph and compute graph features on undirected projection for simplicity.
    """
    G = nx.DiGraph()
    for _, row in edge_df.iterrows():
        u = row["from"]
        v = row["to"]
        w = float(row.get("value_eth", 0.0) or 0.0)
        if not G.has_edge(u, v):
            G.add_edge(u, v, weight=0.0, count=0)
        G[u][v]["weight"] += w
        G[u][v]["count"] += 1

    # Undirected for some features
    UG = nx.Graph()
    for u, v, data in G.edges(data=True):
        w = data.get("weight", 1.0)
        if UG.has_edge(u, v):
            UG[u][v]["weight"] += w
        else:
            UG.add_edge(u, v, weight=w)

    # PageRank
    try:
        pr = nx.pagerank(UG, weight="weight")
    except Exception:
        pr = {n: 0.0 for n in UG.nodes()}

    # Clustering coeff
    try:
        cc = nx.clustering(UG, weight="weight")
    except Exception:
        cc = {n: 0.0 for n in UG.nodes()}

    # Community (Louvain)
    try:
        com = community_louvain.best_partition(UG, weight="weight", random_state=42)
    except Exception:
        com = {n: -1 for n in UG.nodes()}

    # Triangle count
    try:
        tri = nx.triangles(UG)
    except Exception:
        tri = {n: 0 for n in UG.nodes()}

    # Two-hop density approx
    two_hop_density: Dict[str, float] = {}
    for n in UG.nodes():
        nbrs = set(UG.neighbors(n))
        two_hop = set()
        for m in nbrs:
            two_hop.update(UG.neighbors(m))
        two_hop.discard(n)
        # density among two-hop neighbors
        sub = UG.subgraph(two_hop | nbrs).copy()
        possible = len(sub) * (len(sub) - 1) / 2 if len(sub) > 1 else 1.0
        two_hop_density[n] = float(sub.number_of_edges()) / possible if possible else 0.0

    # Degrees
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    rows = []
    for n in UG.nodes():
        rows.append(
            {
                "address": n,
                "pagerank": pr.get(n, 0.0),
                "clustering_coeff": cc.get(n, 0.0),
                "community_id": com.get(n, -1),
                "triangle_count": tri.get(n, 0),
                "two_hop_density": two_hop_density.get(n, 0.0),
                "in_degree": in_deg.get(n, 0),
                "out_degree": out_deg.get(n, 0),
            }
        )
    feat_df = pd.DataFrame(rows)
    return feat_df, G

