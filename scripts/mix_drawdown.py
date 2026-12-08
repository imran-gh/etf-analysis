#!/usr/bin/env python3
"""
How far is a given mix of holdings below its 1-year peak?

Holdings are passed on the command line (value in dollars on the --asof date) and nothing is saved,
so no personal figures live in this repo. Prices come from data/watchlist_prices.csv, refreshed daily.
Example:
  python3 scripts/mix_drawdown.py --asof 2026-12-07 --holdings "VTI=2000,VGT=700,CASH=50"

Method: dollars on the as-of date are turned into share counts, then valued on every day of the last
252 trading days. Tickers not in the watchlist (and CASH) are held flat. Contributions and trades since
the as-of date are ignored: this shows how the market has moved that mix, not your exact balance.
Standard library only.
"""
import argparse, csv

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdings", required=True); ap.add_argument("--asof", required=True)
    ap.add_argument("--data", default="data/watchlist_prices.csv"); ap.add_argument("--benchmark", default="SPY")
    a = ap.parse_args()
    hold = {}
    for part in a.holdings.split(","):
        if "=" in part:
            k, v = part.split("="); hold[k.strip().upper()] = float(v)
    with open(a.data, newline="") as f:
        rd = csv.DictReader(f); datecol = rd.fieldnames[0]; cols = rd.fieldnames[1:]
        rows = [(r[datecol][:10], {c: (float(r[c]) if r[c] else None) for c in cols}) for r in rd]
    for c in cols:                                          # carry the last price over gaps
        prev = None
        for _, px in rows:
            if px[c] is None: px[c] = prev
            else: prev = px[c]
    upto = [i for i, (d, _) in enumerate(rows) if d <= a.asof]
    if not upto: raise SystemExit(f"No prices on or before {a.asof}")
    i0 = upto[-1]; p0 = rows[i0][1]
    units = {t: v / p0[t] for t, v in hold.items() if t in cols and p0.get(t)}
    flat = sum(v for t, v in hold.items() if t not in units); flat_names = [t for t in hold if t not in units]
    window = rows[-252:]
    vals = [(d, flat + sum(u * px[t] for t, u in units.items() if px[t])) for d, px in window]
    peak_d, peak_v = max(vals, key=lambda x: x[1]); last_d, last_v = vals[-1]
    v0 = sum(hold.values())
    line = (f"Your mix (holdings as of {rows[i0][0]}, prices to {last_d}): {last_v / peak_v - 1:+.1%} from its 1-year peak on {peak_d}; "
            f"{last_v / v0 - 1:+.1%} since {rows[i0][0]} from market moves alone")
    if a.benchmark in cols:
        b = [(d, px[a.benchmark]) for d, px in window if px[a.benchmark]]
        bp = max(b, key=lambda x: x[1])
        line += f". {a.benchmark}: {b[-1][1] / bp[1] - 1:+.1%} from its 1-year peak"
    if flat_names: line += f". Held flat (not in the price list): {', '.join(flat_names)}"
    print(line + ".")

if __name__ == "__main__":
    main()
