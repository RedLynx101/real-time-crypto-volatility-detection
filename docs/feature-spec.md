# Feature contract

## Target

- Horizon: 60 seconds.
- Proxy: standard deviation of future midprice returns inside the timestamp-aware horizon.
- Label: `1` when `future_sigma >= tau`, otherwise `0`.
- Default threshold selection: the chosen percentile of `future_sigma` in the replay dataset.

## Core fields

| Field | Meaning |
| --- | --- |
| `product_id` | Coinbase pair identifier such as `BTC-USD` |
| `event_time` | Normalized UTC event timestamp |
| `midprice` | Mean of best bid and ask, falling back to trade price |
| `return_1` | Change from the prior midprice for the same product |
| `spread_bps` | Bid-ask spread normalized to basis points |
| `rolling_return_std` | Return standard deviation over 60 seconds |
| `rolling_return_mean` | Mean return over 60 seconds |
| `trade_intensity` | Tick count per second over the window |
| `volume_sum` | Sum of observed sizes, with a documented unit fallback when size is absent |
| `abs_return_mean` | Mean absolute return over 60 seconds |
| `abs_return_max_10s` | Largest absolute return over 10 seconds |
| `signed_volume_intensity` | Directional size divided by window length |
| `directional_volume_ratio` | Directional size divided by total size |
| `l1_imbalance` | Top-of-book bid/ask size imbalance |
| `aggressor_ratio` | Mean buy/sell aggressor signal |
| `bid_size_delta`, `ask_size_delta` | Change in top-of-book depth |
| `spread_change_bps` | Change in normalized spread |
| `cross_return_diff` | Current return minus the most recent peer-product mean |
| `cross_vol_ratio` | Current rolling volatility divided by peer volatility |
| `std_ratio_short_long` | 60-second volatility divided by 300-second volatility |
| `rolling_return_skew` | Skewness of returns in the short window |
| `volatility_trend`, `volatility_trend_pct` | Difference between short and long volatility |
| `imbalance_velocity` | Tick-to-tick change in top-of-book imbalance |
| `midprice_velocity` | Price movement per elapsed second |

`future_sigma` and `label` exist only in replay/training output. Live feature messages do not know the future target.

## Known approximations

The Coinbase ticker feed may omit trade size or aggressor side. Missing size becomes one synthetic unit so activity features remain defined; this is not actual exchange volume. Aggressor side is inferred only when the event supports it. These features should be treated as approximations, not market-microstructure ground truth.
