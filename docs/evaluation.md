# Evaluation

## Scope

The checked-in numbers come from a roughly 12-hour public Coinbase BTC-USD and ETH-USD capture collected on November 14-15, 2025. Raw ticks, trained models, predictions, and MLflow state are intentionally omitted from the public repository.

PR-AUC is the primary metric because the positive class is defined as the high-volatility tail. Best F1 and its threshold were selected from each scored test slice. Those thresholds are retrospective evidence, not recommended live settings.

## Two evaluation designs

### Rotating contiguous blocks

The capture is divided into contiguous two-percent time blocks assigned in a repeating train/train/train/validation/test pattern. This distributes different periods through every split while preserving local continuity inside each block.

| Detector | PR-AUC | Best F1 | Threshold |
| --- | ---: | ---: | ---: |
| Logistic regression | **0.7002** | **0.6662** | 0.8198 |
| Tuned XGBoost | 0.6926 | 0.6496 | 0.8734 |
| Rolling-volatility heuristic | 0.6846 | 0.6482 | 0.3782 |

This split is useful for comparing implementations across the capture. It is not a clean future-regime test because later and earlier blocks both appear in training and evaluation.

### Chronological later-window holdout

The earlier 60 percent is training data, the next 20 percent is validation data, and the latest 20 percent is held out for testing.

| Detector | PR-AUC | Best F1 | Threshold |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.1959 | 0.3266 | 0.3912 |
| Tuned XGBoost | 0.1094 | 0.1997 | 0.2146 |
| Rolling-volatility heuristic | **0.2309** | 0.3255 | 0.4298 |

The models lose most of their apparent advantage, and the heuristic wins. The later window contained a different volatility regime, which is exactly the condition a live detector must survive.

## Interpretation

The project demonstrates streaming infrastructure, replay, feature engineering, experiment tracking, and honest model comparison. It does not establish a deployable financial prediction system.

The next meaningful experiment is not another broad hyperparameter sweep. It is a longer, multi-session dataset with explicit walk-forward evaluation, split-local threshold selection, leakage checks for overlapping horizons, and a cost model for false alarms and missed spikes.

Exact machine-readable values are in [`reports/evaluation-summary.json`](../reports/evaluation-summary.json).
