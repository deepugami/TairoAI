"""
GNN explanation: use GNNExplainer if available; else local neighborhood importance.
"""

from __future__ import annotations

from typing import Dict, List

import networkx as nx
import pandas as pd


def explain_neighborhood(G: nx.Graph, address: str, top_k: int = 5) -> Dict[str, List[Dict[str, object]]]:
    if address not in G:
        return {"nodes": [], "edges": []}
    # Top neighbors by edge weight
    nbrs = []
    for nbr in G.neighbors(address):
        w = G[address][nbr].get("weight", 1.0)
        nbrs.append({"address": nbr, "weight": float(w)})
    nbrs_sorted = sorted(nbrs, key=lambda x: x["weight"], reverse=True)[:top_k]
    edges = [{"source": address, "target": n["address"], "weight": n["weight"]} for n in nbrs_sorted]
    nodes = [{"address": address}] + [{"address": n["address"]} for n in nbrs_sorted]
    return {"nodes": nodes, "edges": edges}

