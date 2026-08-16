"""Train baseline + ML models for volatility spike detection."""
# pyright: reportMissingImports=false

from __future__ import annotations

import json
import logging
import pathlib
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import mlflow
import numpy as np
import pandas as pd
import typer
from reportlab.lib.pagesizes import LETTER  # type: ignore[import-not-found]
from reportlab.pdfgen import canvas  # type: ignore[import-not-found]
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DEFAULT_XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "max_depth": 4,
    "n_estimators": 800,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
    "min_child_weight": 2,
    "random_state": 42,
    "n_jobs": 0,
}

XGB_PARAM_GRID = {
    "learning_rate": [0.03, 0.05],
    "max_depth": [3, 4],
    "n_estimators": [400, 700],
    "subsample": [0.85],
    "colsample_bytree": [0.7, 0.85],
    "min_child_weight": [1, 3],
}



FEATURE_COLUMNS = [
    "rolling_return_std",
    "rolling_return_mean",
    "spread_bps",
    "trade_intensity",
    "volume_sum",
    "abs_return_mean",
    "signed_volume_intensity",
    "directional_volume_ratio",
    "l1_imbalance",
    "cross_return_diff",
    "cross_vol_ratio",
    "std_ratio_short_long",
    "abs_return_max_10s",
    "aggressor_ratio",
    "bid_size_delta",
    "ask_size_delta",
    "spread_change_bps",
    "rolling_return_skew",
    "volatility_trend",
    "volatility_trend_pct",
    "imbalance_velocity",
    "midprice_velocity",
    "return_1",
]


@dataclass
class DatasetSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


app = typer.Typer(help="Train baseline + logistic regression detector and log to MLflow.")


def load_dataset(path: pathlib.Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Features file not found: {path}")
    df = pd.read_parquet(path)
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    return df


def chronological_splits(df: pd.DataFrame) -> DatasetSplit:
    df = df.sort_values("event_time").reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    return DatasetSplit(
        train=df.iloc[:train_end],
        val=df.iloc[train_end:val_end],
        test=df.iloc[val_end:],
    )


def balanced_time_splits(
    df: pd.DataFrame,
    pattern: tuple[str, ...] = ("train", "train", "train", "val", "test"),
    chunk_fraction: float = 0.02,
) -> DatasetSplit:
    df = df.sort_values("event_time").reset_index(drop=True)
    n = len(df)
    chunk_size = max(1000, int(n * chunk_fraction))
    labels = [pattern[(i // chunk_size) % len(pattern)] for i in range(n)]
    df = df.assign(_split=labels)
    splits = {name: df[df["_split"] == name].drop(columns="_split") for name in set(pattern)}
    return DatasetSplit(
        train=splits.get("train", pd.DataFrame()),
        val=splits.get("val", pd.DataFrame()),
        test=splits.get("test", pd.DataFrame()),
    )


def compute_baseline_threshold(train: pd.DataFrame) -> float:
    series = train["rolling_return_std"].dropna()
    if series.empty:
        return 0.0
    return float(series.quantile(0.9))


def prepare_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = df[FEATURE_COLUMNS].fillna(0.0).to_numpy(dtype=np.float32)
    y = df["label"].astype(int).to_numpy()
    return x, y


def train_logistic_model(X: np.ndarray, y: np.ndarray) -> Pipeline:
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    penalty="l2",
                ),
            ),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def train_xgb_model(X: np.ndarray, y: np.ndarray, extra_params: dict | None = None) -> XGBClassifier:
    params = DEFAULT_XGB_PARAMS.copy()
    if extra_params:
        params.update(extra_params)
    pos = y.sum()
    neg = len(y) - pos
    params["scale_pos_weight"] = float(neg / pos) if pos > 0 else 1.0
    model = XGBClassifier(**params)
    model.fit(X, y)
    return model


def tune_xgb_hyperparams(
    train_X: np.ndarray,
    train_y: np.ndarray,
    val_X: np.ndarray,
    val_y: np.ndarray,
) -> tuple[dict, float]:
    best_params: dict = {}
    best_score = -np.inf
    for combo in ParameterGrid(XGB_PARAM_GRID):
        model = train_xgb_model(train_X, train_y, combo)
        val_scores = model.predict_proba(val_X)[:, 1]
        score = average_precision_score(val_y, val_scores)
        if score > best_score:
            best_score = score
            best_params = combo.copy()
    return best_params, best_score


def evaluate(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    if len(np.unique(y_true)) < 2:
        raise ValueError("Evaluation data must contain both positive and negative labels")
    pr_auc = float(average_precision_score(y_true, scores))
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1_scores = (2 * precision * recall) / np.clip(precision + recall, 1e-8, None)
    best_idx = int(np.nanargmax(f1_scores))
    best_threshold = float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) else 0.5
    return {
        "pr_auc": pr_auc,
        "best_f1": float(np.nanmax(f1_scores)),
        "best_threshold": best_threshold,
    }


def write_eval_pdf(metrics: dict[str, float], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=LETTER)
    width, height = LETTER
    y = height - 72
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, y, "Model Evaluation Summary")
    y -= 36
    c.setFont("Helvetica", 12)
    for key, value in metrics.items():
        c.drawString(72, y, f"{key}: {value:.4f}")
        y -= 18
    c.showPage()
    c.save()


@app.command()
def main(
    features_path: pathlib.Path = typer.Option(pathlib.Path("data/processed/features.parquet"), help="Input features parquet"),
    artifacts_dir: pathlib.Path = typer.Option(pathlib.Path("models/artifacts"), help="Directory to store model artifacts"),
    eval_pdf: pathlib.Path = typer.Option(pathlib.Path("reports/model_eval.pdf"), help="Path to store evaluation PDF"),
    metrics_json: pathlib.Path = typer.Option(pathlib.Path("reports/model_eval.json"), help="Path to dump metrics as JSON"),
    tracking_uri: str | None = typer.Option(None, help="MLflow tracking URI"),
    model_type: str = typer.Option("logreg", help="Which model to train: xgboost or logreg"),
    tune_xgb: bool = typer.Option(False, "--tune-xgb/--no-tune-xgb", help="Run a simple grid search before final XGBoost training"),
    split_strategy: str = typer.Option("balanced", help="Split strategy: balanced or chronological"),
    log_level: str = typer.Option("INFO", help="Logging level"),
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    df = load_dataset(features_path)
    split_strategy = split_strategy.lower()
    if split_strategy == "chronological":
        splits = chronological_splits(df)
    elif split_strategy == "balanced":
        splits = balanced_time_splits(df)
    else:
        raise ValueError("split_strategy must be 'balanced' or 'chronological'")
    if any(part.empty for part in (splits.train, splits.val, splits.test)):
        raise ValueError("Split strategy produced an empty train, validation, or test partition")
    baseline_tau = compute_baseline_threshold(splits.train)

    train_X, train_y = prepare_xy(splits.train)
    val_X, val_y = prepare_xy(splits.val)
    test_X, test_y = prepare_xy(splits.test)

    model_type = model_type.lower()
    if model_type not in {"xgboost", "logreg"}:
        raise ValueError("model_type must be 'xgboost' or 'logreg'")

    train_matrix = np.vstack([train_X, val_X])
    train_labels = np.concatenate([train_y, val_y])

    tuning_details: dict[str, float | dict | str] = {}
    if model_type == "xgboost":
        xgb_params: dict | None = None
        if tune_xgb:
            best_params, best_score = tune_xgb_hyperparams(train_X, train_y, val_X, val_y)
            logging.info("Best XGBoost params from search (val PR-AUC %.4f): %s", best_score, best_params)
            xgb_params = best_params
            tuning_details = {"val_pr_auc": best_score, "best_params": best_params}
        model = train_xgb_model(train_matrix, train_labels, xgb_params)
    else:
        model = train_logistic_model(train_matrix, train_labels)

    probs = model.predict_proba(test_X)[:, 1]
    metrics = evaluate(test_y, probs)

    baseline_series = splits.test["rolling_return_std"].fillna(0.0).to_numpy()
    denom = np.max(baseline_series) - np.min(baseline_series)
    if denom > 0:
        baseline_scores = (baseline_series - np.min(baseline_series)) / denom
    else:
        baseline_scores = np.zeros_like(baseline_series)
    baseline_metrics = evaluate(test_y, baseline_scores)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_filename = "xgb_classifier.joblib" if model_type == "xgboost" else "log_reg_pipeline.joblib"
    model_path = artifacts_dir / model_filename
    joblib.dump(model, model_path)

    metrics_payload = {
        "model": metrics,
        "baseline": baseline_metrics,
        "baseline_tau": baseline_tau,
        "model_type": model_type,
        "tuning": tuning_details,
    }
    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(metrics_payload, indent=2))
    write_eval_pdf({**metrics, "baseline_pr_auc": baseline_metrics["pr_auc"]}, eval_pdf)

    tracking = tracking_uri or "mlruns"
    mlflow.set_tracking_uri(tracking)
    with mlflow.start_run(run_name=f"{model_type}-volatility"):
        log_params = {"features": FEATURE_COLUMNS, "baseline_tau": baseline_tau, "model_type": model_type}
        if tuning_details.get("best_params"):
            flat_best = {f"best_{k}": v for k, v in tuning_details["best_params"].items()}  # type: ignore[arg-type]
            log_params.update(flat_best)
            mlflow.log_metric("xgb_tune_val_pr_auc", float(tuning_details["val_pr_auc"]))
        mlflow.log_params(log_params)
        mlflow.log_metrics(metrics)
        mlflow.log_metric("baseline_pr_auc", baseline_metrics["pr_auc"])
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(metrics_json))
        mlflow.log_artifact(str(eval_pdf))

    logging.info("Training complete | PR-AUC=%.4f | baseline PR-AUC=%.4f", metrics["pr_auc"], baseline_metrics["pr_auc"])


if __name__ == "__main__":
    app()
