"""
Stress test: the green/yellow/red rule was built on the S&P 500 only. Does it hold in markets it
never saw? Nasdaq Composite, Nikkei 225, FTSE 100, DAX, Hang Seng (data/world_indexes.csv).
Zones use each market's own index. Price returns only (no dividends, except DAX which is a
total-return index), financing at the US T-bill rate, so results are approximate and slightly harsh.
Per $1,000:  loan = 12-month-repayment margin loan vs investing the same cash;
             lev2 = 2x daily-reset fund vs the plain index over 12 months;  lev2_abs = the 2x fund's own return.
"""
import json
import numpy as np, pandas as pd
W = pd.read_csv("data/world_indexes.csv", index_col=0, parse_dates=True).sort_index()
D = pd.read_csv("data/index_history.csv", index_col=0, parse_dates=True).sort_index()
W["SP500 (reference)"] = D["SP500"]
tb_all = (D["TBILL3M"] / 100)
MONTH, TERM = 21, 12; H = MONTH * TERM; LOAN = 1000.0; P = LOAN / TERM
out = {}
def run(name, start=None):
    px = W[name].dropna(); px = px[~px.index.duplicated()]
    if start: px = px.loc[start:]
    r = px.pct_change().dropna(); r = r[r.abs() < 0.3]
    tb = tb_all.reindex(r.index).ffill().bfill()
    R = r.values; MR = ((tb + 0.015) / 252).values
    x1 = np.cumprod(1 + R); x2 = np.cumprod(1 + 2 * R - (tb.values + 0.004) / 252 - 0.009 / 252)
    p = px.reindex(r.index); ma200 = px.rolling(200).mean().reindex(r.index); ma50 = px.rolling(50).mean().reindex(r.index)
    dd = (px / px.cummax() - 1).reindex(r.index)
    rows = []
    for i in range(250, len(R) - H):
        if r.index[i].weekday() != 4 or np.isnan(ma200.iloc[i]): continue
        z = "RED" if p.iloc[i] <= ma200.iloc[i] else ("GREEN" if (dd.iloc[i] <= -0.15 and ma50.iloc[i] > ma200.iloc[i]) else "YELLOW")
        a, loan, b, acc = LOAN, LOAN, 0.0, 0.0
        for k in range(1, H + 1):
            j = i + k; a *= 1 + R[j]; b *= 1 + R[j]; acc += loan * MR[j]
            if k % MONTH == 0:
                pay = min(P, loan) + acc; loan -= min(P, loan); acc = 0.0; b += pay
        rows.append((r.index[i], z, a - loan - b, 1000 * (x2[i + H] / x2[i] - x1[i + H] / x1[i]), x2[i + H] / x2[i] - 1, x1[i + H] / x1[i] - 1))
    df = pd.DataFrame(rows, columns=["d", "z", "loan", "lev2", "lev2_abs", "idx_abs"]).set_index("d")
    res = {}
    for z in ("GREEN", "YELLOW", "RED"):
        g = df[df.z == z]
        if len(g) < 10: continue
        ep = int((g.index.to_series().diff().dt.days > 60).sum() + 1)
        res[z] = dict(weeks=int(len(g)), episodes=ep, share=float(len(g) / len(df)),
                      loan_lost=float((g.loan <= 0).mean()), loan_mean=float(g.loan.mean()), loan_p10=float(g.loan.quantile(0.1)), loan_worst=float(g.loan.min()),
                      lev_worse=float((g.lev2 < 0).mean()), lev_mean=float(g.lev2.mean()), lev_worst=float(g.lev2.min()),
                      lev_abs_mean=float(g.lev2_abs.mean()), lev_abs_worst=float(g.lev2_abs.min()), lev_abs_up=float((g.lev2_abs > 0).mean()),
                      worst_date=str(g.lev2_abs.idxmin().date()))
    out[name] = dict(start=str(df.index[0].date()), end=str(df.index[-1].date()), zones=res)
    print(f"== {name}  {df.index[0].date()} .. {df.index[-1].date()}")
    for z, s in res.items():
        print(f"  {z:6} weeks {s['weeks']:4d} ({s['share']:4.0%}, {s['episodes']:2d} episodes) | loan: lost {s['loan_lost']:4.0%} avg {s['loan_mean']:+5.0f} p10 {s['loan_p10']:+5.0f} worst {s['loan_worst']:+5.0f}"
              f" | 2x vs index: worse {s['lev_worse']:4.0%} avg {s['lev_mean']:+5.0f} worst {s['lev_worst']:+5.0f} | 2x itself: avg {s['lev_abs_mean']:+6.1%} up {s['lev_abs_up']:4.0%} worst {s['lev_abs_worst']:+6.1%} ({s['worst_date'][:7]})")
for n in ["SP500 (reference)", "NASDAQ", "NIKKEI", "FTSE100", "DAX", "HANGSENG"]:
    run(n, "1962-01-01" if n.startswith("SP500") else None)
json.dump(out, open("out/stress_other_markets.json", "w"), indent=1)
