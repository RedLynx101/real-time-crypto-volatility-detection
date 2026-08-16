"""Shared feature computation utilities for streaming and replay jobs."""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import re
from collections import defaultdict, deque

import numpy as np  # type: ignore[import-not-found]

PRODUCT_ID_PATTERN = re.compile(r"^[A-Z0-9]{2,12}-[A-Z0-9]{2,12}$")


@dataclasses.dataclass
class Tick:
    product_id: str
    ts: dt.datetime
    best_bid: float | None
    best_ask: float | None
    best_bid_size: float | None
    best_ask_size: float | None
    price: float | None
    last_size: float | None
    side: str | None
    raw: dict

    @property
    def midprice(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2
        return self.price

    @property
    def spread(self) -> float | None:
        if self.best_bid is None or self.best_ask is None or self.best_bid == 0:
            return None
        mid = self.midprice
        if mid in (None, 0):
            return None
        return (self.best_ask - self.best_bid) / mid

    @property
    def order_imbalance(self) -> float | None:
        bid = self.best_bid_size
        ask = self.best_ask_size
        if bid in (None, 0) and ask in (None, 0):
            return None
        bid = bid or 0.0
        ask = ask or 0.0
        denom = bid + ask
        if denom == 0:
            return None
        return (bid - ask) / denom


class RollingWindow:
    def __init__(self, window_seconds: int) -> None:
        self.window_seconds = window_seconds
        self.data: deque[tuple[float, float, float, float, float]] = deque()

    def add(
        self,
        ts: dt.datetime,
        midprice: float,
        ret: float,
        size: float,
        signed_size: float,
    ) -> None:
        ts_epoch = ts.timestamp()
        self.data.append((ts_epoch, midprice, ret, size, signed_size))
        cutoff = ts_epoch - self.window_seconds
        while self.data and self.data[0][0] < cutoff:
            self.data.popleft()

    def to_array(self) -> np.ndarray:
        if not self.data:
            return np.empty((0, 5))
        return np.array(self.data, dtype=float)

    def stats(self) -> dict:
        arr = self.to_array()
        if arr.size == 0:
            return {
                "rolling_return_std": None,
                "rolling_return_mean": None,
                "trade_count": 0,
                "volume_sum": 0.0,
                "signed_volume_sum": 0.0,
                "abs_return_mean": None,
                "abs_return_max": None,
            }
        returns = arr[:, 2]
        valid_returns = returns[~np.isnan(returns)]
        std = float(valid_returns.std(ddof=1)) if valid_returns.size > 1 else 0.0
        mean = float(valid_returns.mean()) if valid_returns.size > 0 else 0.0
        abs_returns = np.abs(valid_returns) if valid_returns.size > 0 else np.empty(0)
        abs_mean = float(abs_returns.mean()) if abs_returns.size > 0 else 0.0
        abs_max = float(abs_returns.max()) if abs_returns.size > 0 else 0.0
        skew = 0.0
        if abs_mean > 0 and valid_returns.size > 2:
            demeaned = valid_returns - mean
            m3 = float(np.mean(demeaned**3))
            denom = (std**3) if std not in (None, 0.0) else (abs_mean**3 + 1e-12)
            skew = m3 / (denom + 1e-12)
        return {
            "rolling_return_std": std,
            "rolling_return_mean": mean,
            "trade_count": int(arr.shape[0]),
            "volume_sum": float(arr[:, 3].sum()),
            "signed_volume_sum": float(arr[:, 4].sum()),
            "abs_return_mean": abs_mean,
            "abs_return_max": abs_max,
            "rolling_return_skew": skew,
        }


class SignedWindow:
    def __init__(self, window_seconds: int) -> None:
        self.window_seconds = window_seconds
        self.data: deque[tuple[float, float]] = deque()

    def add(self, ts: dt.datetime, value: float) -> None:
        ts_epoch = ts.timestamp()
        self.data.append((ts_epoch, value))
        cutoff = ts_epoch - self.window_seconds
        while self.data and self.data[0][0] < cutoff:
            self.data.popleft()

    def stats(self) -> dict:
        if not self.data:
            return {"count": 0, "mean": 0.0, "sum": 0.0}
        arr = np.array([val for _, val in self.data], dtype=float)
        return {
            "count": int(arr.size),
            "mean": float(arr.mean()),
            "sum": float(arr.sum()),
        }


class TickFeaturePipeline:
    def __init__(
        self,
        window_seconds: int = 60,
        min_points: int = 5,
    ) -> None:
        self.window_seconds = window_seconds
        self.min_points = min_points
        self.buffers: dict[str, RollingWindow] = defaultdict(lambda: RollingWindow(window_seconds))
        self.long_buffers: dict[str, RollingWindow] = defaultdict(lambda: RollingWindow(300))
        self.burst_buffers: dict[str, RollingWindow] = defaultdict(lambda: RollingWindow(10))
        self.aggressor_buffers: dict[str, SignedWindow] = defaultdict(lambda: SignedWindow(window_seconds))
        self.prev_midprice: dict[str, float] = {}
        self.prev_midprice_time: dict[str, dt.datetime] = {}
        self.last_returns: dict[str, float] = {}
        self.last_stats: dict[str, dict] = {}
        self.prev_imbalance: dict[str, float] = {}
        self.prev_book: dict[str, dict] = {}

    def ingest(self, tick: Tick) -> dict | None:
        mid = tick.midprice
        if mid is None or not math.isfinite(mid) or mid <= 0:
            return None
        prev = self.prev_midprice.get(tick.product_id)
        pct_return = (mid - prev) / prev if prev not in (None, 0) and prev is not None else 0.0
        self.prev_midprice[tick.product_id] = mid
        size_value = tick.last_size if tick.last_size not in (None, 0.0) else 1.0
        direction = 1.0 if pct_return > 0 else -1.0 if pct_return < 0 else 0.0
        signed_size = size_value * direction

        buffer = self.buffers[tick.product_id]
        buffer.add(
            ts=tick.ts,
            midprice=mid,
            ret=pct_return,
            size=size_value,
            signed_size=signed_size,
        )

        long_buffer = self.long_buffers[tick.product_id]
        long_buffer.add(
            ts=tick.ts,
            midprice=mid,
            ret=pct_return,
            size=size_value,
            signed_size=signed_size,
        )

        burst_buffer = self.burst_buffers[tick.product_id]
        burst_buffer.add(
            ts=tick.ts,
            midprice=mid,
            ret=pct_return,
            size=size_value,
            signed_size=signed_size,
        )

        side_value = 0.0
        if tick.side:
            if tick.side.lower() == "buy":
                side_value = 1.0
            elif tick.side.lower() == "sell":
                side_value = -1.0
        elif tick.price is not None and tick.best_ask is not None and tick.best_bid is not None:
            if tick.price >= tick.best_ask:
                side_value = 1.0
            elif tick.price <= tick.best_bid:
                side_value = -1.0
        self.aggressor_buffers[tick.product_id].add(tick.ts, side_value)

        stats = buffer.stats()
        if stats["trade_count"] < self.min_points:
            return None

        long_stats = self.long_buffers[tick.product_id].stats()
        burst_stats = self.burst_buffers[tick.product_id].stats()
        aggressor_stats = self.aggressor_buffers[tick.product_id].stats()

        other_returns = [
            value for pid, value in self.last_returns.items() if pid != tick.product_id and value is not None
        ]
        cross_return_diff = pct_return - (float(np.mean(other_returns)) if other_returns else 0.0)

        other_stds = [
            stat["rolling_return_std"]
            for pid, stat in self.last_stats.items()
            if pid != tick.product_id and stat.get("rolling_return_std") not in (None, 0.0)
        ]
        if other_stds:
            peer_std = float(np.mean(other_stds))
            cross_vol_ratio = stats["rolling_return_std"] / peer_std if peer_std > 0 else 1.0
        else:
            cross_vol_ratio = 1.0

        std_long = long_stats["rolling_return_std"]
        std_ratio = (
            stats["rolling_return_std"] / std_long if std_long not in (None, 0.0) else 0.0
        )

        spread = tick.spread
        prev_book = self.prev_book.get(tick.product_id)
        best_bid_size = tick.best_bid_size or 0.0
        best_ask_size = tick.best_ask_size or 0.0
        current_spread_bps = spread * 1e4 if (spread is not None) else None
        bid_size_delta = 0.0
        ask_size_delta = 0.0
        spread_change_bps = 0.0
        if prev_book:
            bid_size_delta = best_bid_size - prev_book.get("bid_size", 0.0)
            ask_size_delta = best_ask_size - prev_book.get("ask_size", 0.0)
            prev_spread = prev_book.get("spread_bps")
            if current_spread_bps is not None and prev_spread is not None:
                spread_change_bps = current_spread_bps - prev_spread
        self.prev_book[tick.product_id] = {
            "bid_size": best_bid_size,
            "ask_size": best_ask_size,
            "spread_bps": current_spread_bps if current_spread_bps is not None else (prev_book.get("spread_bps") if prev_book else None),
        }

        long_std = long_stats["rolling_return_std"]
        volatility_trend = 0.0
        volatility_trend_pct = 0.0
        if long_std not in (None, 0.0) and stats["rolling_return_std"] is not None:
            volatility_trend = stats["rolling_return_std"] - long_std
            volatility_trend_pct = volatility_trend / long_std

        prev_imb = self.prev_imbalance.get(tick.product_id)
        imbalance_velocity = 0.0
        if tick.order_imbalance is not None and prev_imb is not None:
            imbalance_velocity = tick.order_imbalance - prev_imb
        self.prev_imbalance[tick.product_id] = tick.order_imbalance if tick.order_imbalance is not None else prev_imb

        prev_mid_value = prev if prev is not None else mid
        prev_ts = self.prev_midprice_time.get(tick.product_id)
        mid_vel = 0.0
        if prev_ts:
            delta = (tick.ts - prev_ts).total_seconds()
            if delta > 0:
                mid_vel = (mid - prev_mid_value) / delta
        self.prev_midprice_time[tick.product_id] = tick.ts

        spread = tick.spread
        feature = {
            "product_id": tick.product_id,
            "event_time": tick.ts.isoformat(),
            "midprice": mid,
            "return_1": pct_return,
            "spread_bps": spread * 1e4 if spread is not None else None,
            "rolling_return_std": stats["rolling_return_std"],
            "rolling_return_mean": stats["rolling_return_mean"],
            "trade_intensity": stats["trade_count"] / self.window_seconds,
            "volume_sum": stats["volume_sum"],
            "abs_return_mean": stats["abs_return_mean"],
            "signed_volume_intensity": stats["signed_volume_sum"] / self.window_seconds,
            "directional_volume_ratio": (
                stats["signed_volume_sum"] / stats["volume_sum"] if stats["volume_sum"] not in (None, 0.0) else 0.0
            ),
            "l1_imbalance": tick.order_imbalance,
            "cross_return_diff": cross_return_diff,
            "cross_vol_ratio": cross_vol_ratio,
            "std_ratio_short_long": std_ratio,
            "abs_return_max_10s": burst_stats["abs_return_max"] if burst_stats["abs_return_max"] is not None else 0.0,
            "aggressor_ratio": aggressor_stats["mean"],
            "bid_size_delta": bid_size_delta,
            "ask_size_delta": ask_size_delta,
            "spread_change_bps": spread_change_bps,
            "rolling_return_skew": stats["rolling_return_skew"],
            "volatility_trend": volatility_trend,
            "volatility_trend_pct": volatility_trend_pct,
            "imbalance_velocity": imbalance_velocity,
            "midprice_velocity": mid_vel,
            "side": tick.side,
        }
        self.last_returns[tick.product_id] = pct_return
        self.last_stats[tick.product_id] = stats
        return feature


def dict_to_tick(payload: dict) -> Tick:
    if not isinstance(payload, dict):
        raise ValueError("Ticker payload must be a JSON object")

    base = payload
    events = payload.get("events")
    if isinstance(events, list) and events:
        first_event = events[0] if events else {}
        tickers = first_event.get("tickers") if isinstance(first_event, dict) else None
        if isinstance(tickers, list) and tickers and isinstance(tickers[0], dict):
            base = tickers[0]

    ts_val = payload.get("timestamp") or payload.get("event_time") or payload.get("time") or base.get("timestamp")
    if ts_val in (None, ""):
        raise ValueError("Ticker payload is missing a timestamp")
    if isinstance(ts_val, (int, float)):
        ts = dt.datetime.fromtimestamp(float(ts_val), tz=dt.UTC)
    else:
        try:
            ts = dt.datetime.fromisoformat(str(ts_val).replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("Ticker payload contains an invalid timestamp") from exc
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.UTC)

    def _to_float(value) -> float | None:
        if value in (None, ""):
            return None
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if math.isfinite(parsed) else None

    product_id = str(
        base.get("product_id")
        or base.get("productId")
        or payload.get("product_id")
        or ""
    ).upper()
    if not PRODUCT_ID_PATTERN.fullmatch(product_id):
        raise ValueError("Ticker payload contains an invalid product_id")

    return Tick(
        product_id=product_id,
        ts=ts,
        best_bid=_to_float(
            base.get("best_bid") or base.get("bestBid") or payload.get("best_bid") or payload.get("bestBid")
        ),
        best_ask=_to_float(
            base.get("best_ask") or base.get("bestAsk") or payload.get("best_ask") or payload.get("bestAsk")
        ),
        best_bid_size=_to_float(
            base.get("best_bid_quantity")
            or base.get("bestBidQuantity")
            or payload.get("best_bid_quantity")
            or payload.get("bestBidQuantity")
        ),
        best_ask_size=_to_float(
            base.get("best_ask_quantity")
            or base.get("bestAskQuantity")
            or payload.get("best_ask_quantity")
            or payload.get("bestAskQuantity")
        ),
        price=_to_float(base.get("price") or payload.get("price")),
        last_size=_to_float(
            base.get("last_size")
            or base.get("lastSize")
            or base.get("size")
            or payload.get("last_size")
            or payload.get("lastSize")
            or payload.get("size")
        ),
        side=base.get("side") or payload.get("side"),
        raw=payload,
    )
