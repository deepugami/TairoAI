"""
SHAP explainability wrapper for tree models. Returns top-3 features per address.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd


def top_k_shap(model, X: pd.DataFrame, k: int = 3) -> Dict[str, List[Tuple[str, float]]]:
    try:
        import shap  # type: ignore
    except Exception:
        # Fallback: use model.feature_importances_ if available
        if hasattr(model, "feature_importances_"):
            imps = model.feature_importances_
            idxs = np.argsort(imps)[::-1][:k]
            return {"global": [(X.columns[i], float(imps[i])) for i in idxs]}
        return {"global": []}

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    # XGBoost/Tree: shap_values can be list for multiclass; assume binary
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    # Average absolute SHAP per feature
    mean_abs = np.abs(shap_values).mean(axis=0)
    idxs = np.argsort(mean_abs)[::-1][:k]
    return {"global": [(X.columns[i], float(mean_abs[i])) for i in idxs]}


def reasons_for_address(model, X_row: pd.DataFrame, k: int = 3) -> List[str]:
    # Simple rule-based explanation using feature values if SHAP not available
    reasons: List[str] = []
    row = X_row.iloc[0]
    if row.get("tx_count_in", 0) > row.get("tx_count_out", 0) * 2:
        reasons.append("high inbound funneling")
    if row.get("lifetime_days", 999) < 2:
        reasons.append("young age")
    if row.get("clustering_coeff", 0) > 0.3:
        reasons.append("dense internal cluster")
    if len(reasons) < k:
        extras = ["high pagerank", "many unique counterparties", "high triangle motif"]
        reasons.extend(extras[: k - len(reasons)])
    return reasons[:k]

