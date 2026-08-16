# Architecture

The system keeps live ingestion, deterministic replay, feature computation, model training, and monitoring separable. That makes the same feature contract available to both the Kafka path and an offline evidence path.

```text
Coinbase public WebSocket
        |
        v
scripts/ws_ingest.py ---- optional NDJSON mirror
        |
        v
Kafka: ticks.raw
        |
        +----> features/featurizer.py ----> Kafka: ticks.features
        |                   |
        |                   +----> Parquet features
        |
        +----> scripts/replay.py --------> deterministic labeled Parquet
                                            |
                                            +----> models/train.py ----> MLflow
                                            +----> models/infer.py
                                            +----> scripts/run_evidently.py
```

## Data contracts

`ticks.raw` preserves the public exchange event plus an ingestion timestamp. `dict_to_tick` normalizes flat and nested Coinbase ticker payloads, rejects missing timestamps, and ignores non-finite numeric values.

`ticks.features` contains the public-safe fields listed in [feature-spec.md](feature-spec.md). The live consumer and replay path share `TickFeaturePipeline`; this is the main mechanism for keeping online and offline features aligned.

## Labeling

Replay calculates midprice returns per product and then measures the standard deviation of returns within the next 60 seconds. A row is positive when that future volatility is at or above a selected percentile threshold. The threshold is dataset-specific and must not be treated as a universal market constant.

## Local infrastructure boundary

The supplied Compose file runs Kafka, MLflow, and the ingestor on one developer workstation. Published ports bind to `127.0.0.1`. Kafka remains plaintext inside the private Compose network, and MLflow has no application authentication; neither service is configured for shared-network or production use.

The ingestor image copies only its runtime source and requirement files. `.dockerignore` excludes local environments, data, model files, reports, Git metadata, and development output.

## Failure modes that still matter

- WebSocket reconnects can duplicate or skip events unless exchange sequence handling is strengthened.
- Kafka feature consumption is at-least-once, not exactly-once.
- Feature buffers assume mostly ordered event timestamps.
- The public feed and short capture cover too few market regimes for production claims.
- Python model serialization is unsafe for untrusted artifacts.
- Drift detection describes distribution changes; it does not prove degraded or improved financial usefulness.
