# Real-Time Crypto Volatility Detection

An end-to-end streaming ML research system that moves public Coinbase market ticks through Kafka, deterministic replay, feature engineering, model evaluation, MLflow tracking, and Evidently drift analysis.

![Pipeline overview](docs/media/pipeline-overview.png)

This began as an individual Carnegie Mellon University Operationalizing AI project in Fall 2025. The public release keeps the implemented system, model evidence, and operational lessons while removing assignment-only material and private data. It does not place trades, include trading credentials, or claim production forecasting performance.

## What is implemented

- Public Coinbase Advanced Trade WebSocket ingestion for BTC-USD and ETH-USD.
- Kafka topics for raw ticks and engineered features, with optional NDJSON mirrors.
- Timestamp-aware deterministic replay and 60-second forward-volatility labels.
- A 23-feature streaming pipeline spanning returns, spread, activity, imbalance, cross-asset signals, and multi-timescale volatility.
- Logistic regression and XGBoost training with MLflow experiment logging.
- Evidently drift reports comparing earlier and later windows.
- Model cards, evaluation records, a small EDA notebook, and a loopback-only Docker Compose stack.

## Evidence, with the caveat that matters

The same roughly 12-hour BTC-USD/ETH-USD capture produced very different conclusions under two evaluation designs.

| Evaluation | Logistic regression | XGBoost | Rolling-volatility heuristic |
| --- | ---: | ---: | ---: |
| Rotating contiguous blocks | **0.7002** | 0.6926 | 0.6846 |
| Chronological later-window holdout | 0.1959 | 0.1094 | **0.2309** |

Values are PR-AUC. The rotating-block result shows that the engineered features can separate labels when regimes are distributed across the splits. The chronological holdout is the more sobering result: performance falls and the simple heuristic wins. That gap is the main finding, not an inconvenience to hide. It shows regime sensitivity and the limits of a short capture.

![Evaluation comparison](docs/media/evaluation-comparison.png)

See [docs/evaluation.md](docs/evaluation.md) and [reports/evaluation-summary.json](reports/evaluation-summary.json) for the exact records and interpretation.

## Quick verification

Requirements: Python 3.11 or newer.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ci.txt
python -m pytest
python scripts/replay.py --simulate 5000 --out-path work/simulated-features.parquet
```

The test suite uses synthetic data and does not require Coinbase, Kafka, or a stored model.

## Run the local streaming stack

Install the full research dependencies first:

```powershell
python -m pip install -r requirements.txt
docker compose -f docker/compose.yaml up -d
```

Kafka and MLflow bind to `127.0.0.1` by default. The stack is for a developer workstation, not an internet-facing deployment.

Capture public ticks:

```powershell
python scripts/ws_ingest.py `
  --pair BTC-USD --pair ETH-USD `
  --minutes 15 `
  --mirror-dir data/raw/session1 `
  --kafka-bootstrap localhost:19092
```

Replay them into labeled features:

```powershell
python scripts/replay.py `
  --raw-glob "data/raw/session1/*.ndjson" `
  --out-path data/processed/features.parquet
```

Train a model and log the run to local MLflow:

```powershell
python models/train.py `
  --features-path data/processed/features.parquet `
  --model-type logreg `
  --split-strategy chronological `
  --tracking-uri http://localhost:5000
```

Serialized Python models can execute code while loading. `models/infer.py` refuses to load a joblib file unless `--trust-model` is supplied. Use that flag only for an artifact you created or independently verified.

## Repository map

```text
features/      streaming feature computation and Kafka feature consumer
models/        training and trust-gated inference
scripts/       public ingest, replay, Kafka checks, drift reporting, media generation
docker/        loopback-only Kafka, MLflow, and ingestor services
docs/          architecture, feature contract, evaluation, and GenAI disclosure
reports/       compact checked-in evaluation evidence; generated outputs stay ignored
tests/         deterministic feature, replay, evidence, and release-boundary checks
```

## Boundaries

- Research and educational use only; this is not financial advice or a trading system.
- The checked-in metrics are tied to one limited 2025 capture and the documented split procedures.
- Raw Coinbase data, trained model binaries, MLflow stores, predictions, and generated drift reports are not committed.
- The original course prompt and submission package are not part of this public release.
- GenAI contributed to implementation and documentation. The reviewed disclosure is in [docs/genai-usage.md](docs/genai-usage.md).

## License

Original code, documentation, and generated diagrams in this repository are released under the [MIT License](LICENSE). Third-party packages and public market data remain subject to their own terms.
