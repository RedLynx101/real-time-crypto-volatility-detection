"""Replay raw tick data to regenerate features deterministically."""

from __future__ import annotations

import json
import logging
import pathlib
import random
import sys
from collections.abc import Iterable, Iterator

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
import typer  # type: ignore[import-not-found]

from features.pipeline import TickFeaturePipeline, dict_to_tick

app = typer.Typer(help="Replay NDJSON ticks or simulate data to produce features.")


def iter_ticks(paths: Iterable[pathlib.Path]) -> Iterator[dict]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                yield json.loads(line)


def simulate_ticks(count: int, pairs: list[str]) -> Iterator[dict]:
    rng = random.Random(13)
    # Keep synthetic replays reproducible across machines and invocation times.
    now = pd.Timestamp("2025-11-15T00:00:00Z")
    last_prices = {pair: rng.uniform(20000, 40000) for pair in pairs}
    for i in range(count):
        pair = pairs[i % len(pairs)]
        drift = rng.gauss(0, 20)
        last_prices[pair] = max(100, last_prices[pair] + drift)
        price = last_prices[pair]
        payload = {
            "channel": "ticker",
            "product_id": pair,
            "timestamp": (now + pd.Timedelta(seconds=i)).isoformat(),
            "price": price,
            "best_bid": price - rng.uniform(0.5, 1.5),
            "best_ask": price + rng.uniform(0.5, 1.5),
            "last_size": abs(rng.gauss(0.1, 0.05)),
            "side": "buy" if drift >= 0 else "sell",
            "sequence": i,
        }
        yield payload


def build_features(ticks: Iterable[dict], window_seconds: int, min_points: int) -> list[dict]:
    pipeline = TickFeaturePipeline(window_seconds=window_seconds, min_points=min_points)
    records: list[dict] = []
    for payload in ticks:
        tick = dict_to_tick(payload)
        feature = pipeline.ingest(tick)
        if feature:
            records.append(feature)
    return records


def _future_sigma_for_group(group: pd.DataFrame, horizon_ns: int) -> pd.Series:
    times = group["event_time"].astype("int64").to_numpy()
    returns = group["midprice_return"].to_numpy()
    n = len(group)
    sigma = np.full(n, np.nan, dtype=float)
    j = 0
    for i in range(n):
        if j < i + 1:
            j = i + 1
        t_i = times[i]
        while j < n and times[j] - t_i <= horizon_ns:
            j += 1
        window = returns[i + 1 : j]
        if window.size >= 2:
            valid = window[~np.isnan(window)]
            if valid.size >= 2:
                sigma[i] = float(valid.std(ddof=1))
    return pd.Series(sigma, index=group.index, dtype="float64")


def add_labels(
    df: pd.DataFrame,
    horizon_seconds: int,
    threshold: float | None,
    threshold_percentile: float,
) -> tuple[pd.DataFrame, float]:
    df = df.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df = df.sort_values(["product_id", "event_time"]).reset_index(drop=True)
    df["midprice_return"] = df.groupby("product_id")["midprice"].pct_change().fillna(0.0)

    horizon_ns = int(horizon_seconds * 1_000_000_000)
    future_sigma = pd.Series(np.nan, index=df.index, dtype="float64")
    for _, group in df.groupby("product_id", sort=False):
        sigma_vals = _future_sigma_for_group(group, horizon_ns)
        future_sigma.loc[group.index] = sigma_vals
    df["future_sigma"] = future_sigma

    if threshold is not None:
        tau = threshold
    else:
        valid = df["future_sigma"].dropna()
        if valid.empty:
            raise ValueError("Unable to derive tau: future_sigma is empty")
        tau = float(valid.quantile(threshold_percentile))

    df["label"] = (df["future_sigma"] >= tau).astype("Int64")
    return df, tau


@app.command()
def main(
    raw_glob: str = typer.Option("data/raw/*.ndjson", help="Glob of NDJSON files"),
    out_path: pathlib.Path = typer.Option(pathlib.Path("data/processed/features.parquet"), help="Output Parquet path"),
    window_seconds: int = typer.Option(60, help="Rolling window used by the feature pipeline"),
    min_points: int = typer.Option(5, help="Minimum ticks before emitting features"),
    simulate: int = typer.Option(0, help="If >0, ignore files and simulate N ticks"),
    simulate_pairs: list[str] = typer.Option(["BTC-USD", "ETH-USD"], help="Pairs to simulate"),
    horizon_seconds: int = typer.Option(60, help="Future volatility horizon"),
    threshold: float | None = typer.Option(None, help="Override volatility threshold tau"),
    threshold_percentile: float = typer.Option(
        0.9,
        min=0.0,
        max=1.0,
        help="Percentile to derive tau when --threshold is not provided",
    ),
    log_level: str = typer.Option("INFO", help="Python logging level"),
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if simulate > 0:
        logging.info("Simulating %s synthetic ticks for %s", simulate, simulate_pairs)
        tick_iter = simulate_ticks(simulate, simulate_pairs)
    else:
        raw_path = pathlib.Path(raw_glob)
        if raw_path.is_file():
            paths = [raw_path]
        elif raw_path.is_dir():
            paths = sorted(raw_path.glob("*.ndjson"))
        else:
            paths = sorted(pathlib.Path().glob(raw_glob))
        if not paths:
            raise FileNotFoundError(f"No NDJSON files matched pattern {raw_glob}")
        logging.info("Replaying %s raw files", len(paths))
        tick_iter = iter_ticks(paths)

    features = build_features(tick_iter, window_seconds=window_seconds, min_points=min_points)
    if not features:
        raise RuntimeError("No features produced; ensure raw data exists")

    df = pd.DataFrame(features)
    observed_hz = float(df["trade_intensity"].median())
    df, tau = add_labels(
        df,
        horizon_seconds=horizon_seconds,
        threshold=threshold,
        threshold_percentile=threshold_percentile,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logging.info(
        "Wrote %s feature rows to %s | tau=%.6f | estimated tick rate %.2f Hz",
        len(df),
        out_path,
        tau,
        observed_hz,
    )


if __name__ == "__main__":
    app()
