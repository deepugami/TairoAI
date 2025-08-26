# Tairo AI — Sybil / Fake-Wallet & Transaction Detector (EVM)

A reproducible MVP for detecting potential Sybil behavior on Ethereum-like EVM chains. Includes:
- Ingestion (BigQuery public dataset, Alchemy/Etherscan optional, and synthetic Hardhat data)
- Preprocessing and feature engineering (behavioral, graph, temporal)
- Baseline detectors: IsolationForest and Autoencoder (unsupervised), RandomForest/XGBoost (supervised if labels)
- GNN prototype via PyTorch Geometric (with fallback unsupervised embeddings if PyG not available)
- Explainability via SHAP and graph local subgraph explanations
- FastAPI scoring API and a minimal D3 dashboard
- Docker setup and CI
- Small dataset and labels to run locally without paid APIs

Use “suspicious score” to describe outputs. Do not label individuals or publish accusations.

## Quickstart (Local Demo)

Prereqs:
- Python 3.10+
- Node 18+ (optional for Hardhat synthesis)
- Docker (optional)
- Optional: Google Cloud SDK / BigQuery access (public dataset)
- Optional: Alchemy/Etherscan API keys (env vars `ALCHEMY_API_KEY` or `ETHERSCAN_API_KEY`)

Recommended: Create a venv.

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Generate sample data and features (parquet auto-created if missing):
```bash
python -m src.data.preprocess
python -m src.features.build_graph
```

Train models:
```bash
# Unsupervised baselines (IsolationForest + Autoencoder)
python -m src.models.baseline
# Supervised (RandomForest / XGBoost) if examples/sample_labels.csv present
python -m src.models.train
# Optional GNN prototype (falls back if PyG not installed)
python -m src.models.gnn_model
```

Run API:
```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000 and http://localhost:8000/static/index.html
```

Or via Docker:
```bash
docker-compose up --build
# API at http://localhost:8000, dashboard at http://localhost:8000/static/index.html
```

Run tests:
```bash
pytest -q
```

## Data Ingestion

- BigQuery: see `src/data/bigquery_extract.py` for a sample SQL and export to Parquet.
  - If credentials unavailable, script falls back to `examples/sample_transactions.parquet` or generates synthetic.
- Alchemy/Etherscan: `src/data/alchemy_fetch.py` fetches per-address transactions using `ALCHEMY_API_KEY` or `ETHERSCAN_API_KEY`. Handles rate-limit politely.
- Synthetic (no external services): Hardhat scripts in `src/data/synth_testnet`. Creates dense intra-cluster transactions and a collector wallet to simulate Sybil clusters.

### BigQuery quick notes
- Enable BigQuery API and access the public dataset `bigquery-public-data.crypto_ethereum`.
- The script demonstrates queries over `transactions` and `token_transfers`.
- Use `GOOGLE_APPLICATION_CREDENTIALS` to point to your credentials JSON.

## Feature Engineering

Key per-address features:
- first_seen, last_seen, lifetime_days
- tx_count_total, tx_count_in, tx_count_out
- unique_counterparties
- in_degree, out_degree
- avg/median/std value_eth
- token_count
- avg_gas_used, avg_gas_price
- tx_interarrival_mean/std (burstiness)
- reused_nonces_ratio (if available, else NaN)

Graph features (via NetworkX + Louvain):
- pagerank, clustering_coeff, community_id
- motif counts: triangle_count, two_hop_density (approx.)

Artifacts saved to:
- `data/address_features.parquet`
- `data/edge_list.parquet`
- `data/node_graph_features.parquet`

## Models

- Unsupervised baselines `src/models/baseline.py`: IsolationForest and Dense Autoencoder (PyTorch). Produces anomaly scores in [0,1].
- Supervised `src/models/train.py`: RandomForest and XGBoost if labels exist in `examples/sample_labels.csv`. Saves metrics (precision@k, ROC/PR curves).
- GNN `src/models/gnn_model.py`: GraphSAGE/GCN with PyTorch Geometric if installed. Fallback: unsupervised embeddings using simple network stats.

Artifacts saved under `models/` and embeddings to `data/node_embeddings.parquet`.

## Explainability

- SHAP for tree models: `src/explain/shap_explain.py`. Top-3 feature attributions.
- GNNExplainer or neighborhood analysis: `src/explain/gnn_explain.py`.

## API

FastAPI endpoints:
- `GET /health`
- `POST /score` with payload:
```json
{
  "addresses": ["0x0000000000000000000000000000000000000101"]
}
```
Returns:
```json
{
  "address": {
    "score": 0.87,
    "model": "xgb",
    "top_reasons": ["high inbound funneling", "young age", "dense internal cluster"],
    "neighbors": [{"address":"0x000...0102","edge_weight":12}]
  }
}
```
The API loads artifacts if available; otherwise, it computes features and runs unsupervised baseline.

Also serves dashboard at `/static/index.html`.

## Dashboard

A minimal static D3 force-directed graph and table showing suspicious addresses and explanations. Build is not needed; static files are served by the API.

## Hardhat Synthetic Data

In `src/data/synth_testnet`:
1. Install:
```bash
npm init -y
npm install --save-dev hardhat @nomicfoundation/hardhat-toolbox
npx hardhat
```
2. Start node:
```bash
npx hardhat node
```
3. Generate sybils:
```bash
node src/data/synth_testnet/create_sybils.js
```

## Installing PyTorch Geometric (optional)

PyG often requires special wheels. This project will fallback to non-GNN embeddings if PyG is not installed. If you want GNN:
- Install torch that matches your system (CPU is fine), then install `torch-geometric` per their OS instructions.
- If installation fails, continue; GNN will fallback.

## Evaluation & Metrics

- Precision@k (k=50, 100), ROC AUC, PR AUC, F1, confusion matrix
- False-positive analysis saved to `data/false_positives.csv`
- Baseline target for examples: precision@50 ≈ 0.6 on synthetic labels

## Ethics & Legal

- Use “suspicious score” and “potential Sybil behavior”.
- Do not publicly accuse or doxx individuals.
- Datasets are noisy; high scores do not prove wrongdoing.
- Consider rate limits, privacy compliance, and local laws.
- Manual triage is essential before any enforcement or action.

## Design Choices

- Favor simple, explainable features and classical baselines first.
- Optional GNN enriches with topology but is not required for demo.
- Static dashboard minimizes build friction while showing key visuals.

## Installation Guide (Windows/macOS/Linux)

### Prerequisites
- Python 3.11 or 3.12 (3.11 recommended on Windows for prebuilt wheels)
- Git
- Optional: Docker, Node 18+ (for Hardhat synthetic generator)

### Setup (shell commands)
Windows (PowerShell):
```powershell
cd sybil-detector
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip setuptools wheel
pip install -r requirements.txt
```
macOS/Linux (bash):
```bash
cd sybil-detector
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
pip install -r requirements.txt
```

If Windows wheels fail to build (e.g., pandas/scipy):
```powershell
python -m pip install -U pip setuptools wheel
pip install --prefer-binary numpy==1.26.4 pandas==2.2.2 scipy==1.16.1 scikit-learn==1.5.1
pip install -r requirements.txt
```

### Run the pipeline
```bash
python -m src.data.preprocess
python -m src.features.build_graph
python -m src.models.baseline
python -m src.models.train
python -m src.models.gnn_model
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000/static/index.html` and click “Score”.

### Docker (optional)
```bash
docker-compose up --build
```

### Tests
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. pytest -q
```

## Getting Wallet Data

You can run completely offline using the included synthetic/sample data. For real data, pick one of the following:

### A) Google BigQuery (public Ethereum dataset)
- Enable BigQuery API and set `GOOGLE_APPLICATION_CREDENTIALS` to your service-account JSON.
- `src/data/bigquery_extract.py` contains example SQL over:
  - `bigquery-public-data.crypto_ethereum.transactions`
  - `bigquery-public-data.crypto_ethereum.token_transfers`
- Usage:
```bash
python -m src.data.bigquery_extract --project_id YOUR_GCP_PROJECT --dest data/bq_export.parquet
```
If credentials are missing, the script falls back to `examples/sample_transactions.parquet` or generates synthetic data.

### B) Alchemy/Etherscan (per-address history)
- Set one of:
  - `ALCHEMY_API_KEY`
  - `ETHERSCAN_API_KEY`
- Usage:
```bash
python -m src.data.alchemy_fetch --address 0x0000000000000000000000000000000000000101 --out data/fetched/0x0101.parquet
```
This returns normalized transfers suitable for merging into the edge list.

### C) Synthetic testnet (Hardhat)
Generates dense Sybil-like clusters locally with no external APIs.
```bash
npm init -y
npm install --save-dev hardhat @nomicfoundation/hardhat-toolbox ethers
npx hardhat
npx hardhat node
node src/data/synth_testnet/create_sybils.js
```
You can export local chain data via RPC tracing to feed `src/data/preprocess.py`.

## Protocol Scope (what’s being tested)

- Target: Ethereum (EVM) base-layer activity — native ETH transfers and ERC-20/721/1155 token transfers.
- Not tied to a single dApp/DeFi protocol; detects wallet-level Sybil patterns (clusters, funneling, burstiness) independent of specific apps.
- Demo uses synthetic clusters and small samples; point to mainnet/testnet via BigQuery/APIs as needed.

## Detection Features and Formulas

Notation: for address `a`, let `T_out(a)` be outgoing tx set, `T_in(a)` incoming; `val(tx)` is ETH value (if token transfer has no ETH value, token counts still contribute to behavioral/graph features).

Per-address features:
- `tx_count_out = |T_out(a)|`, `tx_count_in = |T_in(a)|`, `tx_count_total = tx_count_out + tx_count_in`
- `unique_counterparties = |{to(tx): tx∈T_out(a)} ∪ {from(tx): tx∈T_in(a)}|`
- `avg_value_eth = mean({val(tx): tx∈T_out(a)∪T_in(a)})`, `median_value_eth`, `std_value_eth`
- `token_count = # distinct token_address interacted with (in or out)`
- `first_seen = min(timestamp)`, `last_seen = max(timestamp)`, `lifetime_days = (last_seen − first_seen)/86400`
- Interarrivals (sorted by time on outgoing): `Δ_i = t_i − t_{i−1}`; `tx_interarrival_mean = mean(Δ_i)`, `tx_interarrival_std = std(Δ_i)`
- Degrees: `in_degree = tx_count_in`, `out_degree = tx_count_out`

Graph features (undirected projection with weighted edges):
- PageRank `pagerank(a)` with edge weights = aggregated value (fallback to count)
- Clustering coefficient `C(a)` (weighted)
- Louvain community `community_id(a)`
- Triangle motif count `triangle_count(a)`
- Two-hop density (approx): for `N(a) = neighbors(a) ∪ neighbors(neighbors(a))`, `density = |E(N(a))| / (|N(a)|·(|N(a)|−1)/2)`

Unsupervised anomaly score (default):
- IsolationForest on standardized features: `s_iforest = minmax(−decision_function(X))`
- Dense Autoencoder reconstruction error: `s_ae = minmax(MSE(X, X_hat))`
- Final: `score_unsup = 0.5·s_iforest + 0.5·s_ae`

Supervised score (if `examples/sample_labels.csv` present):
- RandomForest and optionally XGBoost on handcrafted features; probability of class 1 is the suspicious score.

GNN prototype:
- If PyTorch Geometric is available: GraphSAGE encoder with simple link-reconstruction objective to produce embeddings.
- Fallback: random-projection embeddings of features (no PyG required).

Rule-based reasons (API explanations):
- High inbound funneling: `tx_count_in > 2 * tx_count_out`
- Young address: `lifetime_days < 2`
- Dense internal cluster: `clustering_coeff > 0.3`
Top neighbors are returned by heaviest incident edges.

