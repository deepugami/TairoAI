# 2–3 Minute Demo Script

1. Start the stack:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data.preprocess
python -m src.features.build_graph
python -m src.models.baseline
python -m src.models.train
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

2. Open the dashboard:
- Visit `http://localhost:8000/static/index.html`
- The input box has sample sybil addresses: `0x...0101, 0x...0102`.
- Click “Score”.

3. Explain the results:
- Show the suspicious scores for sybil addresses (higher).
- Expand on reasons: “young age”, “high inbound funneling”, “dense internal cluster”.
- The force graph highlights neighbors (top edge weights).

4. Show evaluation artifacts:
- Open `data/rf_pr_curve.png` and `data/rf_confusion_matrix.png`.
- Mention Precision@50 target (≈0.6 on synthetic examples).

5. Optional: GNN
- If PyG installed, run `python -m src.models.gnn_model` to generate `data/node_embeddings.parquet`.

Talking points:
- Handcrafted behavioral and topology features capture Sybil patterns.
- Models: unsupervised baseline for cold-start and supervised if labels exist.
- Explainability: SHAP for trees, neighborhood explanations for graph.
- API and dashboard enable triage and investigation workflow.
- Ethics: Use “suspicious score”; datasets are noisy; avoid public accusations.

