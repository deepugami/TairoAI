## Tairo AI — Sybil / Fake-Wallet & Transaction Detector (EVM)

An end-to-end technical overview written for clarity and easy understanding. It explains how data flows through the system, what features and models are used, how scoring works, and how to run and extend the project. The goal is to help you reason about the “why” behind each component, not just the “how”.

### What this project is
- Detects potential Sybil behavior on Ethereum-like EVM chains by producing a per-address suspicious score.
- Works offline with synthetic examples or connects to BigQuery/Alchemy/Etherscan for real data.
- Ships a FastAPI scoring service and a minimal static D3 dashboard.

What is a “Sybil” here? In simple terms, a Sybil setup is a cluster of wallets controlled by the same party that behave in a coordinated way to gain unfair benefits (e.g., airdrops, incentives) or to hide flows. This project does not claim truth; it assigns a suspiciousness score based on patterns like many wallets sending to a single collector, unusually dense internal activity, or very new addresses making sudden movements. Treat outputs as decision-support, not ground truth.

### Tech stack
- Backend: FastAPI, Uvicorn (Python 3.10+)
- Data & ML: pandas, numpy, scikit-learn, PyTorch (Autoencoder), XGBoost (optional), SHAP, networkx + python-louvain
- Optional GNN: PyTorch Geometric (with runtime fallback if absent)
- EVM access: Google BigQuery (public datasets), Alchemy/Etherscan HTTP APIs
- Frontend: Static HTML + D3 force-directed graph
- Packaging: Docker (python:3.10-slim), docker-compose

---

## Repository layout (key files)

- `src/api/app.py`: FastAPI app (routes, static mounting)
- `src/api/scoring.py`: Orchestrates feature/graph artifact loading, model scoring, explanations
- `src/data/preprocess.py`: Canonical edge list + per-address features (from sample/synthetic)
- `src/data/bigquery_extract.py`: Example BigQuery SQL extraction and fallbacks
- `src/data/alchemy_fetch.py`: Per-address history via Alchemy/Etherscan, normalization
- `src/data/synth_testnet/`: Hardhat scripts for local synthetic Sybil clusters
- `src/features/build_graph.py`: Graph feature generation pipeline
- `src/features/feature_defs.py`: PageRank, clustering, Louvain, triangle motifs, two-hop density
- `src/models/baseline.py`: IsolationForest + Autoencoder training and scoring
- `src/models/train.py`: RandomForest/XGBoost supervised training (if labels provided)
- `src/models/gnn_model.py`: GraphSAGE prototype (optional), fallback embeddings
- `src/explain/shap_explain.py`: SHAP (trees) + rule-based explanation fallback
- `src/explain/gnn_explain.py`: Top-K neighbor subgraph for explanation/dashboard
- `src/dashboard/static/index.html`: D3 visualization and table; posts to `/score`
- `src/tests/`: API, features, and models smoke tests
- `Dockerfile`, `docker-compose.yml`: Container build/run of the API + static dashboard
- `requirements.txt`: Dependency versions

---

## End-to-end workflow
1. Ingestion (getting data)
   - You can start with public Ethereum data from BigQuery, pull specific wallet histories from Alchemy/Etherscan, or generate synthetic data locally. Synthetic data lets you demo the system without any paid keys.
2. Preprocessing (making data consistent)
   - Raw sources have different shapes. We convert them into one clean edge list (who sent to whom, when, how much). Then we compute basic per-address totals and statistics. These “features” make behavior measurable.
3. Graph features (adding network context)
   - Wallets do not act alone; they interact. We build a transaction graph so each address gets network-based features like PageRank and local clustering. This captures structures that are hard to see with only per-wallet stats.
4. Modeling (turning features into scores)
   - Without labels, we use anomaly detection (IsolationForest + Autoencoder) to measure how unusual an address looks. If labels exist, we also train supervised models (RandomForest/XGBoost) to learn from known examples.
5. Serving (using the system)
   - A simple API computes or loads artifacts and returns scores and short, human-friendly reasons. The dashboard calls the API and displays both a table and a small neighbor graph.

Data artifacts
- `data/edge_list.parquet`: Canonical transaction edges
- `data/address_features.parquet`: Per-address features
- `data/node_graph_features.parquet`: Graph features by address
- `data/node_embeddings.parquet`: GNN/fallback embeddings (optional)
- `models/*.pkl|*.pt`: Trained model artifacts

---

## EVM data components

### BigQuery (`src/data/bigquery_extract.py`)
- Public datasets contain recent on-chain activity (native ETH transfers and token transfers). We provide example SQL that selects sender, receiver, ETH value (converted from Wei), block/time, and token fields for token transfers.
- We merge “transactions” and “token_transfers” into one unified table so downstream code can treat both ETH and token activity in a single pass.
- If you cannot access BigQuery, the script falls back to a local sample parquet or triggers synthetic generation.

### Alchemy/Etherscan (`src/data/alchemy_fetch.py`)
- For a specific wallet, you can fetch a list of transfers directly from hosted APIs. The script retries politely when rate-limited.
- The raw formats differ (field names, encodings, hex numbers). We normalize them into the same columns used everywhere else: `from`, `to`, `value_eth`, `token_address`, `tx_hash`, `block_number`, `timestamp`.
- This is useful when you want to refresh or score targeted addresses that are not in the sample dataset.

### Synthetic
- The Python generator creates a group of addresses that send to each other and funnel value into a “collector” wallet. This simulates coordinated behavior.
- Hardhat scripts can spin up a local chain so you can generate realistic, high-volume data without any external services.

---

## Feature engineering
Per-address (behavioral/temporal):
- Activity counts: `tx_count_total`, `tx_count_in`, `tx_count_out`, and `unique_counterparties`. These show how busy an address is and how many distinct peers it interacts with.
- Value statistics: `avg/median/std value_eth`. These summarize typical transfer sizes and variability.
- Lifetime: `first_seen`, `last_seen`, `lifetime_days`. Very “young” addresses that suddenly do many transfers can be suspicious.
- Timing: `tx_interarrival_mean`, `tx_interarrival_std`. Bursty or highly regular patterns can stand out.
- Degrees and tokens: (`in_degree`, `out_degree`) approximate influence; `token_count` shows breadth across token contracts.

Why these help:
- Many inbound, few outbound transfers can indicate a funnel into a collector.
- Dense interactions within a small set of addresses can indicate coordinated clusters.
- Extremely young addresses with heavy activity may be newly created for a campaign.

Graph features (via NetworkX + Louvain):
- `pagerank`: whether an address is central or influential in the network.
- `clustering_coeff`: how interconnected an address’s neighbors are (dense local communities can be a Sybil hint).
- `community_id`: community label from Louvain; many Sybils sit in the same community.
- `triangle_count` and `two_hop_density`: local structure density around the node.

---

## Models

### Unsupervised baseline (`src/models/baseline.py`)
- IsolationForest learns to isolate “normal” points efficiently. If a point (address) is isolated very quickly, it is likely unusual.
- The Autoencoder learns to compress and reconstruct typical behavior. If an address’s features are hard to reconstruct, its reconstruction error goes up.
- We min–max normalize both scores and take a 50/50 blend. This balances a tree-based view (IForest) with a neural view (AE), reducing reliance on just one method.
- Tip: the IForest contamination setting is kept modest to avoid over-flagging in small demos.

### Supervised (`src/models/train.py`)
- When you have labels (e.g., curated lists of likely Sybils/benign), we train RandomForest and try XGBoost. These models often perform well on tabular features.
- We split into train/test, handle class imbalance (e.g., `class_weight` or `scale_pos_weight`), and save diagnostics like PR curves and confusion matrices so you can sanity-check thresholds.
- The scoring API prefers supervised models if available because they encode your domain knowledge.

### GNN prototype (`src/models/gnn_model.py`)
- If PyTorch Geometric is installed, we train a tiny GraphSAGE model to produce node embeddings by encouraging connected nodes to have similar representations (simple link reconstruction loss). This injects neighborhood signals beyond handcrafted features.
- If PyG is not installed, we fall back to a fast random projection of numeric features. This keeps the pipeline running everywhere.

---

## Explainability
- For tree models, we can compute SHAP values to see which features contribute most to scores. This is helpful to understand why a model thinks an address is risky.
- When SHAP is not available (or for unsupervised modes), we use simple, readable rules: many inbound vs outbound transfers (funneling), very short lifetime (new), and high clustering (dense local cluster). These are easy to communicate.
- We also return a small neighborhood (top neighbors by edge weight) so you can visually inspect who interacts with whom. The dashboard renders this as a small force-directed graph.

---

## API and dashboard

Endpoints (FastAPI):
- `GET /health`: readiness probe
- `POST /score`: body `{ "addresses": ["0x..."] }` → per-address `{ score, model, top_reasons, neighbors }`
- Serves static dashboard at `/static/index.html`

Request/response example:
```json
{
  "addresses": ["0x0000000000000000000000000000000000000101"]
}
```
```json
{
  "0x...0101": {
    "score": 0.87,
    "model": "xgb",
    "top_reasons": ["high inbound funneling", "young age", "dense internal cluster"],
    "neighbors": [{"source":"0x...0101","target":"0x...0102","weight":12}]
  }
}
```

Key code (API entry):
```python
# src/api/app.py
@app.post("/score")
def score(req: ScoreRequest) -> Dict[str, Any]:
    if not req.addresses:
        raise HTTPException(status_code=400, detail="addresses list must not be empty")
    results = score_addresses(req.addresses)
    return results
```

Scoring orchestration:
```python
# src/api/scoring.py
def score_addresses(addresses: List[str]) -> Dict[str, Dict[str, object]]:
    _ensure_artifacts()
    df = _load_features()
    G = _load_graph()
    subset = df[df["address"].isin(addresses)].copy()
    sup = _score_with_supervised(subset)
    scores_df = sup if sup is not None else baseline_score(subset)
    ...  # reasons + neighborhood
    return results
```

Dashboard (`src/dashboard/static/index.html`)
- Enter one or more addresses separated by commas and click “Score”. The page POSTs to `/score`, shows scores and quick reasons, and draws edges from each address to its heaviest neighbors.
- You can drag nodes to inspect shapes. Thick edges indicate stronger (heavier) interactions.

---

## Docker & deployment

`Dockerfile`
- Based on `python:3.10-slim`, installs build tools and requirements
- Copies `src/` and `examples/`, exposes port 8000
- Cmd: `uvicorn src.api.app:app --host 0.0.0.0 --port 8000`

`docker-compose.yml`
- Builds the image, publishes `8000:8000`
- Passes optional `ALCHEMY_API_KEY` / `ETHERSCAN_API_KEY`
- Mounts `./examples` for convenience

---

## Security and privacy considerations
- Input validation: `/score` requires a non-empty address list. You can add further checks (e.g., hex format) if exposing broadly.
- Secrets: API keys (Alchemy/Etherscan) are passed via environment variables. Avoid committing them to source control; use `.env` files or secret managers in production.
- Data provenance: BigQuery public data and API responses should be treated as untrusted inputs. Keep serialization simple (parquet/JSON) and validate fields.
- Dashboard CSP: a strict Content-Security-Policy reduces the chance of running unwanted scripts in the browser.
- Authentication and rate limiting: the demo is open by default. If you deploy publicly, add auth (tokens/OAuth) and rate limits at a reverse proxy or API gateway.
- Logging: add access logs and model decision logs when moving to production to support audits and debugging.
- Model artifacts: models and scalers are loaded from disk. In production, restrict file permissions and consider a model registry.
- Ethics: scores are indicators, not proofs. Combine with domain review before any action.

---

## How the models are trained
- Unsupervised: we train IsolationForest and an Autoencoder on numeric features. After training, we save artifacts in `models/` so scoring is fast later. The combined score reflects both “hard to isolate” and “hard to reconstruct”.
- Supervised: if labels exist, we train RF and XGBoost. We tune for class imbalance and save curves to help pick thresholds. The API uses these models automatically when their `.pkl` files are present.
- GNN: optional embeddings capture graph structure beyond handcrafted features. They can be concatenated with features in future models.

---

## Running and testing

Quickstart (local):
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data.preprocess
python -m src.features.build_graph
python -m src.models.baseline
python -m src.models.train
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000/static/index.html
```

Docker:
```bash
docker-compose up --build
# API at http://localhost:8000
```

Tests:
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. pytest -q
```

---

## Extensibility tips
- Add new features in `src/data/preprocess.py` and `src/features/feature_defs.py`
- Introduce additional models under `src/models/` and route them in `src/api/scoring.py`
- Expand explanations in `src/explain/` to integrate SHAP values or GNN explainers
- Replace the static dashboard or wire to a richer frontend; the API contract is simple

---

## Appendix: selected code highlights

Preprocessing (canonicalize + features):
```python
# src/data/preprocess.py
def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["from", "to", "value_eth", "token_address", "tx_hash", "block_number", "timestamp"]
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA
    out = df[cols].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out["block_number"] = pd.to_numeric(out["block_number"], errors="coerce").astype("Int64")
    out["value_eth"] = pd.to_numeric(out["value_eth"], errors="coerce").fillna(0.0).astype(float)
    out = out.dropna(subset=["from", "to"]).reset_index(drop=True)
    return out
```

Graph features:
```python
# src/features/feature_defs.py
def compute_graph_features(edge_df: pd.DataFrame) -> Tuple[pd.DataFrame, nx.Graph]:
    G = nx.DiGraph()
    for _, row in edge_df.iterrows():
        u = row["from"]; v = row["to"]; w = float(row.get("value_eth", 0.0) or 0.0)
        if not G.has_edge(u, v):
            G.add_edge(u, v, weight=0.0, count=0)
        G[u][v]["weight"] += w; G[u][v]["count"] += 1
    UG = nx.Graph()
    for u, v, data in G.edges(data=True):
        w = data.get("weight", 1.0)
        if UG.has_edge(u, v): UG[u][v]["weight"] += w
        else: UG.add_edge(u, v, weight=w)
    ...
```

Unsupervised scoring (IForest + AE):
```python
# src/models/baseline.py
iforest_scores = -iforest.decision_function(X.values)
iforest_scores = (iforest_scores - iforest_scores.min()) / (iforest_scores.max() - iforest_scores.min() + 1e-8)
Xs = scaler.transform(X.values)
with torch.no_grad():
    recon = ae(torch.from_numpy(Xs.astype(np.float32))).numpy()
recon_err = ((Xs - recon) ** 2).mean(axis=1)
recon_norm = (recon_err - recon_err.min()) / (recon_err.max() - recon_err.min() + 1e-8)
scores = 0.5 * iforest_scores + 0.5 * recon_norm
```

Supervised training (RF):
```python
# src/models/train.py
rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1)
rf.fit(X_train, y_train)
y_prob_rf = rf.predict_proba(X_test)[:, 1]
joblib.dump(rf, MODEL_DIR / "rf.pkl")
```

Scoring endpoint contract:
```python
# src/api/app.py
class ScoreRequest(BaseModel):
    addresses: List[str]
```

---

This document complements `README.md` by focusing on architecture, data flow, components, and key code paths to help you understand, operate, and extend the system quickly.

---

## Educational glossary of technical terms

- **Supervised learning**: Train models using inputs paired with known labels (e.g., address labeled benign/sybil). The model learns to predict labels for new inputs.
- **Unsupervised learning**: Learn structure/patterns from unlabeled data (e.g., anomalies) without explicit class labels.
- **Anomaly detection**: Identify rare or unusual observations that deviate from the majority (here: suspicious wallet behavior).
- **IsolationForest**: Tree-based anomaly detector that isolates observations by random splits; fewer splits → more anomalous.
- **Autoencoder (AE)**: Neural network trained to reconstruct its input. High reconstruction error often indicates unusual patterns.
- **RandomForest (RF)**: Ensemble of decision trees trained on bootstrapped samples; predictions aggregated (classification/regression).
- **XGBoost**: Gradient-boosted decision trees; strong performance on tabular data; supports class imbalance controls.
- **GNN / GraphSAGE**: Neural networks operating on graphs; GraphSAGE aggregates neighbor information to produce node embeddings.
- **Link reconstruction objective**: Unsupervised graph training signal where embeddings are optimized to reconstruct observed edges.
- **PageRank**: Measures node importance by recursive influence from neighbors; weighted here by edge weights.
- **Clustering coefficient**: How densely a node’s neighbors are interconnected (triangle density around a node).
- **Louvain community detection**: Heuristic to partition a graph into communities by maximizing modularity.
- **Triangle count**: Number of triangles a node participates in (indicative of local connectivity).
- **Two-hop density**: Density of edges among a node’s neighbors and neighbors-of-neighbors (local neighborhood cohesion).
- **SHAP**: SHapley Additive exPlanations; attribute feature contributions to model predictions (especially tree models).
- **Min–max normalization**: Rescales values into [0, 1] via (x − min) / (max − min).
- **Reconstruction error**: Difference between input and autoencoder output; used as an anomaly signal.
- **Precision@K**: Fraction of true positives among the top K scored items.
- **ROC AUC / PR AUC**: Area under ROC and Precision–Recall curves; threshold-independent performance summaries.
- **FastAPI**: Python web framework for building APIs with type hints and automatic OpenAPI docs.
- **Uvicorn**: ASGI server used to run FastAPI apps in production.
- **Parquet**: Columnar, compressed on-disk data format optimized for analytics workloads.
- **NetworkX**: Python library for graph analysis and algorithms.
- **PyTorch Geometric (PyG)**: PyTorch extension for graph deep learning; provides layers like GraphSAGE/GCN.
- **D3 force-directed graph**: Visualization where node positions emerge from simulated physical forces among nodes/edges.
- **Content-Security-Policy (CSP)**: HTTP header to restrict sources of scripts/styles to reduce XSS risk.
- **EVM**: Ethereum Virtual Machine; runtime for smart contracts used by Ethereum-like chains.
- **ERC-20/721/1155**: Common token standards for fungible tokens, NFTs, and multi-token standards on EVM.
- **Hardhat**: Ethereum development environment for local chains, testing, and scripting.
- **Google BigQuery**: Serverless data warehouse with public Ethereum datasets accessible via SQL.
- **Alchemy / Etherscan**: Hosted APIs for blockchain data (RPC and higher-level endpoints).

---

## Libraries used: purpose, how we use them, trade-offs, and alternatives

### fastapi
- What it is: A high-performance Python web framework built on ASGI and Starlette, with automatic OpenAPI docs and strong typing.
- How we use it: Defines the API in `src/api/app.py`. We declare a `ScoreRequest` using `pydantic` and implement `/health` and `/score`. We also mount the static dashboard directory.
- Why it fits: Clear type hints, fast JSON handling, and auto-generated docs at `/docs` make it ideal for a lightweight ML scoring service.
- Trade-offs: More opinionated than Flask; you need an ASGI server (like Uvicorn). Async handlers require care to avoid blocking calls.
- Alternatives: Flask (+ flask-restx for OpenAPI), Starlette (lower-level), Django REST Framework (heavier), Sanic (async-first).

### uvicorn[standard]
- What it is: A lightning-fast ASGI server to run async Python apps.
- How we use it: Entrypoint for the API both locally and in Docker (`uvicorn src.api.app:app --host 0.0.0.0 --port 8000`).
- Why it fits: Minimal setup, good defaults, production-friendly when paired with process managers.
- Trade-offs: For heavy CPU-bound work, consider multiple workers or a task queue; otherwise requests can block.
- Alternatives: Hypercorn, Gunicorn (with `uvicorn.workers.UvicornWorker`), Daphne.

### pydantic
- What it is: Data validation/parsing based on type hints (we use v2 via `BaseModel`).
- How we use it: Defines the request model `ScoreRequest` (list of addresses). Ensures clean, validated inputs to the scoring logic.
- Why it fits: Ensures API contracts are enforced and self-documented; great developer ergonomics.
- Trade-offs: Some runtime overhead; migrating between major versions can require small code changes.
- Alternatives: dataclasses + marshmallow, attrs, msgspec (very fast), or plain dataclasses with manual validation.

### pandas
- What it is: The standard DataFrame library for Python.
- How we use it: Reading/writing parquet artifacts, grouping transactions, computing features, merging tables (e.g., base features with graph features).
- Why it fits: Very productive for small-to-medium datasets and quick iteration.
- Trade-offs: Not ideal for very large datasets in-memory; groupbys can be slow at scale.
- Alternatives: Polars (faster, lazy and parallel), Dask DataFrame (out-of-core / cluster), PySpark (big data), DuckDB (SQL over files).

### numpy
- What it is: Core numerical array library.
- How we use it: Vectorized math for features, feeding ML models (sklearn, PyTorch), random projections in the GNN fallback.
- Why it fits: Universal glue for numeric work in Python ML stacks.
- Trade-offs: Care with NaNs/dtypes; broadcasting mistakes can be subtle.
- Alternatives: JAX (autodiff, accelerators), CuPy (GPU arrays), Array API-compatible libs.

### scikit-learn
- What it is: A mature ML library for classical models and preprocessing.
- How we use it: IsolationForest, RandomForest, StandardScaler, train/test split, and evaluation metrics in `src/models/*`.
- Why it fits: Stable, well-known, and great for tabular features.
- Trade-offs: Training on huge datasets can be slow; limited GPU support; some models sensitive to feature scaling.
- Alternatives: LightGBM/CatBoost (GBDTs with great performance), statsmodels (stat inference), RAPIDS cuML (GPU, sklearn-like).

### xgboost (optional)
- What it is: High-performance gradient-boosted decision trees.
- How we use it: Optional supervised model in `src/models/train.py` when labels exist; we set `scale_pos_weight` for imbalance.
- Why it fits: Often top-performing on tabular problems; robust to different feature scales.
- Trade-offs: Installation can be tricky on some OSes; training time can grow with trees/rows.
- Alternatives: LightGBM (fast hist-based, very strong), CatBoost (handles categorical features well), sklearn’s HistGradientBoosting.

### shap (optional)
- What it is: Explainability toolkit using Shapley values, especially optimized for tree models.
- How we use it: To compute top features driving predictions globally; we also provide rule-based fallbacks when SHAP is unavailable.
- Why it fits: Helps users trust and interpret scores by showing “why”.
- Trade-offs: Can be slow/heavy on large datasets; requires compatible model types.
- Alternatives: LIME (local surrogate models), ELI5/treeinterpreter (trees), Captum (deep learning models).

### networkx
- What it is: Graph algorithms in pure Python.
- How we use it: Build the undirected projection and compute PageRank, clustering coefficient, triangles, and two-hop density.
- Why it fits: Easy API and good for small-to-medium graphs like demos and samples.
- Trade-offs: Not designed for very large graphs; pure Python can be slow at scale.
- Alternatives: igraph (C core, faster), graph-tool (C++/Boost, very fast), Networkit; for GNNs, PyTorch Geometric or DGL.

### python-louvain (`community`)
- What it is: Implementation of the Louvain community detection algorithm.
- How we use it: Assigns each address to a community as a graph feature (`community_id`).
- Why it fits: Simple integration over `networkx` graphs with a single function call.
- Trade-offs: Louvain can be unstable across runs; use `random_state` for reproducibility.
- Alternatives: Leiden (leidenalg via igraph) often more stable and higher-quality partitions; Networkit.

### matplotlib, seaborn (optional)
- What it is: Plotting libraries; matplotlib is the base, seaborn adds statistical styling.
- How we use it: Save PR curves and confusion matrices during supervised training.
- Why it fits: Works headless in containers; ubiquitous and reliable.
- Trade-offs: Verbose APIs; interactivity is limited without extra tools.
- Alternatives: Plotly (interactive), Altair (declarative), Bokeh/HoloViews, mplfinance for finance-specific plots.

### pyarrow
- What it is: Apache Arrow/Parquet implementation for Python.
- How we use it: Efficient parquet IO for edges, features, and embeddings.
- Why it fits: Columnar, compressed, and fast; interoperable with many tools.
- Trade-offs: Binary wheels can be large; dtype conversions need attention.
- Alternatives: fastparquet; CSV (simple but larger/slower), Feather for fast local interchange.

### google-cloud-bigquery (optional)
- What it is: Official BigQuery Python client.
- How we use it: Run the sample SQL queries and export unified transfers to parquet when credentials are available.
- Why it fits: Simple API and good integration with pandas.
- Trade-offs: Requires credentials and billing-enabled project; quotas and costs apply.
- Alternatives: `pandas-gbq`, direct REST calls via `requests/httpx`, or Spark with the BigQuery connector if you already use Spark.

### sqlalchemy (optional)
- What it is: SQL toolkit/ORM.
- How we could use it: Persist engineered features or scores to a database if integrating with a larger system.
- Why it fits: Database-agnostic and widely supported.
- Trade-offs: Adds complexity when a simple file is enough.
- Alternatives: direct drivers (psycopg2, mysqlclient), SQLModel (Pydantic + SQLAlchemy), Tortoise ORM (async).

### web3 (optional)
- What it is: Web3.py for Ethereum JSON-RPC.
- How we could use it: Fetch raw transactions or traces directly from an RPC node for custom pipelines.
- Why it fits: Standard Python interface to EVM nodes.
- Trade-offs: Careful pagination and rate limits; raw RPC can be verbose.
- Alternatives: Hosted APIs (Alchemy, Infura), or use TypeScript `ethers` if working in JS.

### requests, httpx
- What it is: HTTP clients; `requests` is synchronous, `httpx` supports sync and async.
- How we use it: Call Alchemy/Etherscan endpoints with timeouts and simple retry/backoff.
- Why it fits: Batteries-included, readable code for HTTP tasks.
- Trade-offs: For high concurrency, prefer async (`httpx`, `aiohttp`) or batching.
- Alternatives: aiohttp (async), urllib3 (low-level), curl via subprocess for ad hoc tasks.

### torch (PyTorch)
- What it is: Deep learning framework.
- How we use it: Implement a small Autoencoder to measure reconstruction error; optionally run a mini GraphSAGE.
- Why it fits: Simple, flexible API and rich ecosystem (PyG, Captum, etc.).
- Trade-offs: CPU training can be slow on very large data; reproducibility requires seeding and care.
- Alternatives: TensorFlow/Keras (mature, production tools), JAX/Flax (jit/grad, accelerators).

### torch-geometric (optional)
- What it is: GNN library on top of PyTorch.
- How we use it: Optional GraphSAGE encoder that learns embeddings by reconstructing edges.
- Why it fits: Clean message-passing abstractions and many layers/operators.
- Trade-offs: Wheels depend on PyTorch/OS; install can be tricky. Not required—falls back automatically.
- Alternatives: DGL (Deep Graph Library), Spektral (Keras), PyTorch Geometric Temporal for time-aware graphs.

### joblib
- What it is: Lightweight serialization and simple parallel tools.
- How we use it: Save/load sklearn models and scalers (`.pkl`), making scoring fast without retraining.
- Why it fits: One-liner persistence for sklearn pipelines.
- Trade-offs: Pickle-based formats are Python-specific and not secure against untrusted files.
- Alternatives: pickle/cloudpickle/dill directly; MLFlow or ONNX for cross-language/model management.

### pytest, pytest-cov
- What it is: Python testing framework and coverage plugin.
- How we use it: Tests under `src/tests/` cover the API, feature generation, and model training. We disable plugin autoloading for reproducibility.
- Why it fits: Concise tests, fixtures, and good ecosystem.
- Trade-offs: Very dynamic; keep tests simple and explicit.
- Alternatives: unittest (stdlib), nose2, coverage.py alone, tox/nox to orchestrate envs.

### black, flake8
- What it is: Code formatter (black) and linter (flake8).
- How we use it: Maintain a consistent code style and catch basic issues early.
- Why it fits: Reduces diffs and bikeshedding; improves readability.
- Trade-offs: Black’s opinions are strong; flake8 needs plugins for deeper checks.
- Alternatives: ruff (fast linter + formatter), pylint (deep checks), autopep8/yapf (formatters).


---

## Interview Q&A: High-impact questions and detailed topic bank

### Top 20 high-impact questions (with compact, high-signal answers)

- Give a 2-minute summary of your project and the ML problem it solves.
  - This system scores blockchain wallet addresses for potential Sybil behavior. It ingests on-chain activity (BigQuery/APIs/synthetic), engineers per-address and graph features, trains unsupervised baselines (IsolationForest + Autoencoder) and optional supervised models (RandomForest/XGBoost) if labels exist, and serves a FastAPI endpoint with a small D3 dashboard. Outputs are suspiciousness scores, brief reasons, and a small neighbor subgraph to support human triage. We explicitly frame results as “potentially suspicious,” not definitive judgments.

- What target variable (label) would you use if you made this supervised? How would you collect labels?
  - Label is “suspicious Sybil behavior” (1) vs “benign” (0) at the wallet level. Labels can be collected from: internal investigation outcomes; curated blocklists; heuristic rules verified by analysts (e.g., known faucets/sybil farms); and active learning loops where investigators confirm or reject top-K results. To reduce noise, require multi-signal agreement and periodic human review.

- Why choose anomaly detection (IF + AE) as baseline? Pros/cons.
  - Pros: Works without labels; robust to label noise; highlights unusual patterns; fast to stand up. Cons: Scores are relative to the dataset; thresholds need calibration; can flag rare-but-benign behavior; less directly explainable than trees. Blending IF (tree view) and AE (continuous reconstruction view) reduces single-model bias.

- Describe the feature set; three most predictive and why.
  - Per-address activity (in/out counts, unique counterparties, values, lifetime, interarrival), graph stats (PageRank, clustering coefficient, community, triangles/two-hop). Three impactful features: (1) tx_count_in vs tx_count_out ratio (funneling indicator); (2) clustering_coeff (dense cluster around an address); (3) lifetime_days (very young but active addresses are suspicious). Together they capture funneling, coordination, and recency bursts.

- How do you evaluate anomaly detection with scarce labels? Metrics and why.
  - Use Precision@K on investigator-reviewed sets, manual spot checks, and rule-based proxies; track ROC/PR AUC where labels exist; compare top-K hit rates over time. Precision@K maps to analyst capacity; PR AUC is better than ROC AUC under heavy imbalance; calibration plots help pick thresholds.

- How do graph features (PageRank, clustering coefficient, triangle count) help detect Sybils?
  - Sybils often transact within tight clusters (high clustering/triangles) and funnel to a central node (higher PageRank/weighted degree). These metrics reveal coordination structures that simple per-address stats can miss.

- How would you tune IsolationForest contamination?
  - Start with expected prevalence (e.g., 1–5%), validate via Precision@K and analyst feedback, then run sensitivity sweeps (0.5–10%). Monitor stability over time and adjust per segment (e.g., time windows or clusters) to avoid global bias.

- If supervised and unsupervised disagree, how do you reconcile?
  - Use a calibrated ensemble: weighted average or stacker with reliability weights (e.g., supervised dominates where training coverage is good; otherwise rely on unsupervised). Flag disagreements for manual review and feed outcomes back as labels.

- How did you ensure explainability for non-technical stakeholders?
  - Provide rule-based reasons (funneling/young/dense cluster), SHAP feature importance for tree models, and a small neighbor graph. Keep language simple, avoid jargon, and add confidence/uncertainty notes.

- Deployment pipeline (local → docker → cloud).
  - Local: venv + uvicorn. Docker: build with `python:3.10-slim`, run uvicorn, mount examples. Cloud: container registry + orchestrator (ECS/Kubernetes) with env secrets, health checks, autoscaling, and log/metric shipping.

- Main failure modes and business implications.
  - False positives: benign addresses flagged → analyst time wasted, potential friction with users. False negatives: real Sybils missed → economic loss/abuse. Data drift: thresholds degrade → monitoring and periodic retraining required.

- How to improve precision@K for top-K suspicious addresses.
  - Add temporal windows; enrich with token semantics; integrate GNN embeddings; threshold per community; post-filter via simple rules (e.g., known exchanges); tune contamination; use re-ranking with supervised model on analyst-reviewed data.

- Pre-processing steps for BigQuery/Alchemy.
  - Convert values to ETH; normalize addresses; parse timestamps UTC; unify hex block numbers; deduplicate by `(from,to,tx_hash,timestamp)`; fill missing with defaults; enforce canonical columns; validate types.

- Autoencoder architecture and reconstruction error.
  - Small MLP: input → hidden → bottleneck → hidden → output, ReLU activations. Train on standardized features (MSE loss) to reconstruct inputs. Reconstruction error is mean squared error between standardized input and output; higher implies “unusual.”

- Integrating GNN embeddings (GraphSAGE) with tabular features.
  - Concatenate embeddings to tabular features, then feed to supervised models. Optionally reduce dimension (PCA) and reweight features; ensure consistent address indexing between embeddings and feature tables.

- Mitigating concept drift.
  - Time-based retraining; sliding window features; drift detection (KS tests, PSI); per-period recalibration of thresholds; monitor Precision@K over time; add analyst-in-the-loop feedback.

- Logging and monitoring for production API.
  - Structured request/response logs (redact PII), latency and error metrics, model version and feature drift metrics, rate-limit events, and audit logs for scored addresses. Dashboards + alerts on SLOs.

- One-week improvements and rationale.
  - Add input validation + auth + rate limiting; build per-community thresholds; add basic active learning loop for feedback; ship SHAP summaries; instrument Prometheus/Grafana; write playbook docs. These maximize reliability and user trust quickly.

- Using SHAP to explain a suspicious score.
  - Compute SHAP values for the chosen model on the address’s feature vector; show top positive contributors (e.g., high inbound/outbound ratio, young lifetime). Pair with rule-based text and the neighbor subgraph for context.

- Handling data imbalance in supervised training.
  - Use class_weight/scale_pos_weight, balanced sampling, threshold tuning for Precision@K, and evaluation with PR AUC. Optionally use focal loss via XGBoost or adjust decision thresholds per segment.


### Detailed question bank (by topic)

#### Project overview & product thinking
- Hardest technical decision?
  - Choosing to ship an unsupervised-first baseline (IF+AE) with explainable heuristics before fully supervised labeling. It traded off maximal accuracy for immediate utility and lower operational burden.
- Target user and how to act?
  - Risk/compliance analysts and fraud prevention teams. They triage top-K, request additional evidence, and decide actions (rate limits, KYC checks, or case closure).
- Measuring ROI/business value?
  - Reduction in fraud losses, analyst hours per investigation, and time-to-detection; uplift in true positive rate at a fixed K.
- Dashboard improvements for investigations?
  - Add time filtering, per-address timelines, drill-down into top counterparties, tags/notes, and exportable case packets.

#### Data ingestion & preprocessing
- Raw sources supported and normalization?
  - BigQuery transactions/token_transfers and Alchemy/Etherscan per-address records. Normalize to `from`, `to`, `value_eth`, `token_address`, `tx_hash`, `block_number`, `timestamp` with UTC times and numeric blocks.
- Handling missing/bad data?
  - Coerce timestamps to UTC, drop rows missing both `from` or `to`, set `value_eth=0` on parse errors, and deduplicate on stable keys.
- Canonicalization columns and why?
  - They capture directionality, amount, token hint, identity, and time needed for feature and graph construction.
- Scaling to full chain history?
  - Partitioned ingestion (by block range/day), columnar storage (Parquet/Delta), distributed engines (Spark/Beam), and scalable graph libraries (GraphFrames/GraphX/igraph bindings).
- Ingestion edge cases causing false suspicious patterns?
  - Partial windows (only inbound captured), token transfers without ETH values, and mixers/exchange hot wallets creating dense but benign clusters.

#### Feature engineering (tabular)
- Why `tx_count_total` and `unique_counterparties`?
  - They reflect activity level and breadth; spikes or concentration hint at campaigns.
- Detecting funneling from features alone?
  - High `tx_count_in` vs `tx_count_out`, few unique counterparties outbound, and large inbound value concentration suggest funneling.
- Time-windowed features (24h/7d/30d) tradeoffs?
  - Short windows catch bursts but can be noisy; long windows are stable but dilute recent signals. Use both and weigh recency higher.
- Normalization/transformations used?
  - Standardization for AE; min–max for blending; optional log transforms on skewed value counts.
- Sensitivity to correlated features and multicollinearity?
  - Trees are robust; AE can overweight correlated inputs. Use PCA or feature selection, or decorrelate via regularization.

#### Graph features & community detection
- Graph construction and undirected projection?
  - Build a directed multigraph for counts/weights; project to undirected for PageRank/clustering to reduce direction noise and focus on connectivity strength.
- Why Louvain? Limits/alternatives?
  - Fast and widely used; but resolution limit and stability issues exist. Alternatives: Leiden (better partitions), Infomap.
- Meaning of high clustering_coefficient?
  - The node’s neighbors are tightly connected—potential sign of coordinated wallets or communities.
- Two_hop_density computation and signal?
  - Density of edges among neighbors and their neighbors; high values can indicate tightly knit clusters beyond direct neighbors.
- Very large components scaling?
  - Sample subgraphs, use approximate algorithms, or distributed graph engines; store edges in compressed sparse formats.

#### Unsupervised modelling (IsolationForest + Autoencoder)
- IsolationForest decision function and scoring?
  - The decision function is higher for normal points; we negate and normalize so higher means more anomalous.
- Why blend IF and AE? How combine?
  - They capture different anomalies (axis-aligned splits vs continuous reconstruction). We min–max both and average.
- Choosing AE architecture?
  - Start with input → 64 → 16 → 64 → input, tune bottleneck by validation on reconstruction errors and stability.
- Setting contamination and measuring robustness?
  - Grid search small ranges, check Precision@K and drift over time; adjust per data segment.
- AE error dominated by one feature—meaning and fix?
  - Indicates scaling imbalance or outliers; fix via scaling, clipping, feature weighting, or robust losses.

#### Supervised modelling (RandomForest / XGBoost)
- Labeling strategies?
  - Use curated lists, investigator outcomes, and rule-triggered candidates validated by humans. Augment with synthetic positives.
- Extreme class imbalance?
  - Class weights, resampling, threshold tuning, and evaluation with PR AUC.
- Why class_weight/scale_pos_weight? Tradeoffs?
  - Shifts decision boundary toward positives; may increase false positives; tune for Precision@K.
- Highest importance features and validation?
  - Often inbound/outbound ratios, clustering, lifetime. Validate with permutation importance and SHAP consistency.
- Preventing leakage?
  - Strict temporal splits; exclude future-derived features; freeze feature definitions at scoring time.

#### GNN & embeddings
- Why GNN/GraphSAGE?
  - Captures higher-order neighborhood patterns beyond hand-crafted features; useful for cluster-like behaviors.
- Training embeddings with link reconstruction?
  - Optimize similarity for observed edges (dot-product or contrastive loss) to learn structure-aware embeddings.
- Fallback when PyG isn’t available?
  - Random projection of numeric features; or use Node2Vec on the graph if available.
- Explaining a GNN’s contribution?
  - Use neighborhood saliency/graph masks, compare with/without embedding features, or proxy with rule-based neighborhood stats.

#### Explainability & interpretability
- Using SHAP for a flagged address?
  - Compute SHAP on the model; present top contributors with plain-language labels and signs (increases/decreases risk), plus uncertainty notes.
- Rule-based explanations when SHAP isn’t available?
  - Inbound funneling, young age, dense cluster, high PageRank, many unique counterparties; map to simple thresholds.
- Presenting uncertainty?
  - Include score bands, confidence intervals where possible, and flags indicating low-data contexts.
- Neighborhood subgraph explanation?
  - Return top-K heaviest edges and annotate nodes with simple stats for quick visual review.

#### Evaluation & metrics
- Why ROC AUC can mislead under imbalance; better metric?
  - ROC can look good even when precision is poor. PR AUC, Precision@K, and recall at analyst capacity align better with operations.
- Computing Precision@K and business relevance?
  - Sort by score, take top K, compute fraction of true positives. Matches finite analyst queues.
- Offline eval with synthetic injected clusters?
  - Inject known patterns into historical windows and check recovery/precision; vary strength and topology.
- Validating thresholds in production?
  - Shadow deploy, measure false-positive rates and analyst acceptance; set tiered thresholds (investigate/monitor/benign).

#### Deployment, API & MLOps
- /score POST contract and input validation?
  - `{addresses: [string...]}`; ensure non-empty, valid hex format, deduplicate entries; cap list size.
- Serving models efficiently—sync or queued?
  - Sync for low-latency single requests; async/queued for batch scoring; warm-load artifacts and reuse.
- Containerization and orchestration?
  - Docker + docker-compose for dev; Kubernetes/ECS for prod with HPA, liveness/readiness probes.
- Model artifacts/versioning?
  - Store `.pkl`/`.pt` with version tags; record model+feature versions in responses; consider MLFlow/registry.
- Auth, rate limiting, logging?
  - JWT/API keys at gateway, per-IP rate limits, structured logs with correlation IDs.

#### Scalability, performance & data engineering
- Huge graphs—approaches?
  - Sampling (graphSAGE neighborhood), approximate algorithms, distributed compute (Spark GraphFrames), and sparse matrices.
- Efficient PageRank/Louvain at scale?
  - Use power iteration with sparse ops; for Louvain, leverage C++/igraph or Leiden; parallelize over partitions.
- Storage format and why?
  - Parquet/Arrow for columnar compression and fast scans; supports schema evolution.
- Near-real-time feature refreshes?
  - Micro-batches with streaming ingest, incremental feature updates, cached artifacts with TTL.

#### Testing, validation & reliability
- Unit/integration tests?
  - Tests ensure preprocess writes files, graph features exist, models train and artifacts save, and API returns a well-formed response.
- Testing API under rate limits?
  - Mock API clients with 429 responses; assert backoff and retry logic; cap request rates in integration tests.
- Example pytest for feature builder?
  - Build a tiny synthetic edge list and assert computed features (e.g., counts, lifetime) match expectations.

#### Security, privacy & ethics
- Handling API keys in Docker?
  - Use env vars or secrets managers; never bake secrets into images; rotate regularly.
- Privacy concerns with neighbor graphs?
  - Limit depth and weights; aggregate/blur sensitive values; add robots/noindex and access controls.
- Reducing unfair blacklisting?
  - Conservative thresholds; human-in-the-loop review; appeal workflows; periodic bias audits.
- Documenting model limitations?
  - Maintain a model card: data sources, assumptions, known failure cases, and appropriate use guidelines.

#### Algorithmic / math depth
- Why IsolationForest isolates anomalies faster?
  - Random splits isolate sparse points in fewer steps on average; path length is shorter for anomalies. Complexity is near-linear in sample size.
- AE reconstruction error math and normalization?
  - Error = mean((x_std − x_hat_std)^2) over features; min–max scale errors across the dataset to [0,1] before blending.
- Weighted PageRank update equation?
  - p_{t+1}(v) = α Σ_{u→v} (w_{uv}/Σ_{u→*} w_{u*}) p_t(u) + (1−α)/N.
- Two_hop_density outline?
  - Gather neighbors and neighbors-of-neighbors; induce subgraph; compute |E| / (|V|·(|V|−1)/2).

#### Coding / practical tasks
- Canonicalize a transaction row?
  - Ensure required columns; coerce types; default missing values; drop rows missing `from` or `to`.
- Triangle_count for a node?
  - Count connected neighbor pairs within the node’s neighborhood.
- Simple AE forward pass in PyTorch?
  - Define encoder/decoder MLP; forward(x): return decoder(encoder(x)).

#### Improvement / research directions
- Next modeling approach with more compute?
  - Temporal GNN with attention over rolling windows; contrastive pretraining; sequence models over event streams.
- Incorporate temporal GNNs or sequence models?
  - Use TGAT/Temporal Graph Networks or Transformers on sorted per-address sequences.
- Active learning loop?
  - Send top uncertain cases to analysts; incorporate feedback into supervised retraining and threshold tuning.

#### Behavioral / team fit
- Personal contribution vs what to improve?
  - Core pipeline design, feature set, and baseline models; next: production hardening, labeling ops, and richer explanations.
- Bug you hit and next step?
  - Parquet dtype mismatch—fixed by explicit dtype coercion in canonicalization, then added unit tests.


