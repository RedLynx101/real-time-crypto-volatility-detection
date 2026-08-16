from __future__ import annotations

import pandas as pd

from scripts.replay import add_labels, build_features, simulate_ticks


def test_synthetic_replay_is_deterministic() -> None:
    first = build_features(simulate_ticks(180, ["BTC-USD", "ETH-USD"]), 60, 5)
    second = build_features(simulate_ticks(180, ["BTC-USD", "ETH-USD"]), 60, 5)

    assert first == second
    assert len(first) > 100


def test_timestamp_aware_labeling_returns_a_bounded_threshold() -> None:
    records = build_features(simulate_ticks(240, ["BTC-USD", "ETH-USD"]), 60, 5)
    labeled, threshold = add_labels(
        pd.DataFrame(records),
        horizon_seconds=60,
        threshold=None,
        threshold_percentile=0.9,
    )

    assert threshold >= 0
    assert set(labeled["label"].dropna().astype(int).unique()) <= {0, 1}
    assert labeled["future_sigma"].notna().any()
