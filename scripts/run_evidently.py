"""Generate Evidently drift reports for engineered features."""

from __future__ import annotations

import logging
import pathlib
import sys

import pandas as pd
import typer
from evidently.legacy.metric_preset import DataDriftPreset
from evidently.legacy.pipeline.column_mapping import ColumnMapping
from evidently.legacy.report import Report

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


app = typer.Typer(help="Create Evidently reports comparing early vs late windows.")


@app.command()
def main(
    features_path: pathlib.Path = typer.Option(pathlib.Path("data/processed/features.parquet"), help="Parquet file with features"),
    split_ratio: float = typer.Option(0.5, help="Fraction of rows to treat as reference"),
    html_out: pathlib.Path = typer.Option(pathlib.Path("reports/evidently/volatility_report.html"), help="Output HTML report"),
    json_out: pathlib.Path = typer.Option(pathlib.Path("reports/evidently/volatility_report.json"), help="Output JSON report"),
    log_level: str = typer.Option("INFO", help="Python logging level"),
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    if not features_path.exists():
        raise FileNotFoundError(f"Features parquet not found: {features_path}")
    if not 0.05 <= split_ratio <= 0.95:
        raise typer.BadParameter("split_ratio must be between 0.05 and 0.95")

    df = pd.read_parquet(features_path)
    df = df.sort_values("event_time")
    split_idx = int(len(df) * split_ratio)
    reference = df.iloc[:split_idx].reset_index(drop=True)
    current = df.iloc[split_idx:].reset_index(drop=True)
    if reference.empty or current.empty:
        raise ValueError("Reference or current window is empty")

    column_mapping = ColumnMapping(
        numerical_features=[
            "midprice",
            "return_1",
            "spread_bps",
            "rolling_return_std",
            "rolling_return_mean",
            "trade_intensity",
            "volume_sum",
            "midprice_return",
            "future_sigma",
        ],
        categorical_features=["product_id"],
        datetime="event_time",
        target="label",
    )

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=column_mapping)

    html_out.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(html_out))
    report.save_json(str(json_out))
    logging.info("Saved Evidently reports to %s and %s", html_out, json_out)


if __name__ == "__main__":
    app()
