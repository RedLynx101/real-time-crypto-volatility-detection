from __future__ import annotations

import datetime as dt

import pytest

from features.pipeline import TickFeaturePipeline, dict_to_tick


def test_nested_coinbase_payload_is_normalized() -> None:
    tick = dict_to_tick(
        {
            "channel": "ticker",
            "timestamp": "2025-11-15T12:00:00Z",
            "events": [
                {
                    "tickers": [
                        {
                            "product_id": "BTC-USD",
                            "price": "92000.5",
                            "best_bid": "92000.0",
                            "best_ask": "92001.0",
                            "best_bid_quantity": "1.2",
                            "best_ask_quantity": "0.8",
                            "side": "BUY",
                        }
                    ]
                }
            ],
        }
    )

    assert tick.product_id == "BTC-USD"
    assert tick.ts.tzinfo is not None
    assert tick.midprice == pytest.approx(92000.5)
    assert tick.order_imbalance == pytest.approx(0.2)


@pytest.mark.parametrize(
    "payload",
    [
        {"product_id": "BTC-USD", "price": "1"},
        {"timestamp": "2025-11-15T12:00:00Z", "product_id": "../../tmp", "price": "1"},
        {"timestamp": "not-a-time", "product_id": "BTC-USD", "price": "1"},
    ],
)
def test_invalid_payloads_are_rejected(payload: dict) -> None:
    with pytest.raises(ValueError):
        dict_to_tick(payload)


def test_pipeline_emits_finite_features_after_minimum_points() -> None:
    pipeline = TickFeaturePipeline(window_seconds=60, min_points=5)
    emitted = []
    start = dt.datetime(2025, 11, 15, tzinfo=dt.UTC)

    for index in range(8):
        tick = dict_to_tick(
            {
                "timestamp": (start + dt.timedelta(seconds=index)).isoformat(),
                "product_id": "ETH-USD",
                "price": 3200 + index,
                "best_bid": 3199.5 + index,
                "best_ask": 3200.5 + index,
                "last_size": 0.25,
                "side": "buy",
            }
        )
        feature = pipeline.ingest(tick)
        if feature:
            emitted.append(feature)

    assert len(emitted) == 4
    assert emitted[-1]["product_id"] == "ETH-USD"
    assert emitted[-1]["trade_intensity"] > 0
    assert emitted[-1]["rolling_return_std"] >= 0
