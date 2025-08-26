from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.models.baseline import main as baseline_main
from src.models.train import main as train_main


def test_models_train_artifacts() -> None:
    # Ensure features exist
    if not Path("data/address_features.parquet").exists():
        from src.data.preprocess import main as preprocess_main
        preprocess_main()

    # Unsupervised trains quickly
    baseline_main()
    assert (Path("models/iforest.pkl")).exists()
    assert (Path("models/autoencoder.pt")).exists()

    # Supervised if labels provided
    # We provide examples/sample_labels.csv in repo
    train_main()
    # At least RF present
    assert (Path("models/rf.pkl")).exists()

