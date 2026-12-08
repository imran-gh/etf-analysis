# etf-analysis

Research on US-listed ETFs versus the S&P 500, plus daily market signals. Everything here is public market data and analysis code; no personal account numbers are stored in this repository.

## What runs automatically
| When | Workflow | What it does |
|---|---|---|
| Every weekday after the US close | `fetch-index.yml` | Updates S&P 500, VIX, interest rates, watchlist prices and economic data, then writes the signals in `out/` |
| Every Friday | `fetch-etf-data.yml` | Downloads prices for every US-listed ETF, reruns the ETF screen, publishes the price file as a release file |

## Where to look
- `out/MARGIN_SIGNAL.md`: today's margin / leveraged-ETF zone, with its history and the stress-test warning
- `out/MARKET_SIGNALS.md`: dip alert and recession warning
- `out/SCREEN_SUMMARY.md`: latest ETF screen (which funds and mixes beat SPY with lower volatility)
- `out/stress_other_markets.json`: how the zone rule behaved in markets it was not built on

## Scripts
- `fetch_etfs.py`, `analyze.py`, `combos_long.py`, `spy_core.py`, `screen_summary.py`, `make_dash_csv.py`: the ETF screen
- `zone_stats.py`, `margin_signal.py`, `market_signals.py`: the daily signals
- `margin_timing.py`, `margin_timing_term.py`, `margin_lowrisk.py`, `leverage_timing.py`, `stress_other_markets.py`: the studies behind the signals
- `goal_sim.py`: chance of reaching a savings goal (your numbers are passed in, never stored)
- `mix_drawdown.py`: how far a given mix is below its 1-year peak (holdings passed in, never stored)
- `get_prices.sh`: downloads the big ETF price file, which is kept as a release file so the repository stays small

## Read this before trusting any signal
The green zone was built on the S&P 500, where it has occurred in only 12 separate periods since 1962. In other markets the same signal was followed by losses of 50–80% on a 2× fund. It means better odds in US history, not safety. Historical analysis, not financial advice.
