"""Run inference with the trained volatility classifier."""

from __future__ import annotations

import logging
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import typer

from models.train import FEATURE_COLUMNS

app = typer.Typer(help="Score feature parquet files with the trained model.")


@app.command()
def main(
    features_path: pathlib.Path = typer.Option(pathlib.Path("data/processed/features.parquet"), help="Input features parquet"),
    model_path: pathlib.Path = typer.Option(pathlib.Path("models/artifacts/log_reg_pipeline.joblib"), help="Trained sklearn pipeline"),
    out_path: pathlib.Path = typer.Option(pathlib.Path("reports/predictions.parquet"), help="Output predictions parquet"),
    threshold: float = typer.Option(0.5, help="Decision threshold for classification"),
    trust_model: bool = typer.Option(
        False,
        "--trust-model",
        help="Confirm that the joblib artifact is trusted; Python model files can execute code while loading",
    ),
    log_level: str = typer.Option("INFO", help="Python logging level"),
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if not features_path.exists():
        raise FileNotFoundError(f"Features parquet not found: {features_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if not trust_model:
        raise typer.BadParameter(
            "Refusing to load a serialized model without --trust-model. "
            "Use only artifacts you created or independently verified."
        )

    df = pd.read_parquet(features_path)
    X = df[FEATURE_COLUMNS].fillna(0.0).to_numpy()
    clf = joblib.load(model_path)
    scores = clf.predict_proba(X)[:, 1]
    preds = (scores >= threshold).astype(int)

    result = df[["product_id", "event_time"]].copy()
    result["score"] = scores
    result["prediction"] = preds
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_path, index=False)
    logging.info("Wrote %s predictions to %s", len(result), out_path)


if __name__ == "__main__":
    app()
