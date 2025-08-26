from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.preprocess import main as preprocess_main
from src.features.build_graph import main as build_graph_main


def test_preprocess_and_features(tmp_path: Path) -> None:
    # Run preprocess (writes to data/)
    preprocess_main()
    assert Path("data/edge_list.parquet").exists()
    assert Path("data/address_features.parquet").exists()

    # Build graph features
    build_graph_main()
    assert Path("data/node_graph_features.parquet").exists()

    # Basic sanity checks
    addr_df = pd.read_parquet("data/address_features.parquet")
    assert "address" in addr_df.columns and len(addr_df) > 0
    assert addr_df["tx_count_total"].ge(0).all()

