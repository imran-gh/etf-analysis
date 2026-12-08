"""
When to hold a leveraged S&P 500 ETF, and when to step aside.
Simulated daily-reset 2x and 3x S&P 500 total return since 1962: L*r minus fee (0.9%/yr) minus
financing on the extra (L-1) at T-bill + 0.4%. Signal is decided at the close and traded the NEXT day
(no look-ahead). Out of the market = cash earning the T-bill rate.
Trend rule: hold the leveraged fund while the S&P 500 is above its N-day average; sell when it closes
more than b% below it; buy back when it closes more than b% above it.
Rule chosen on 1962-1999 (highest return whose worst drop is no worse than plain S&P buy-and-hold),
then checked on 2000-2026.
"""
import json, itertools
import numpy as np, pandas as pd
D = pd.read_csv("data/index_history.csv", index_col=0, parse_dates=True).sort_index()
px = D["SP500"].dropna(); px = px[~px.index.duplicated()]
r = px.pct_change(); tr = D["SP500TR"].dropna().pct_change(); r.loc[tr.index] = tr
pre = r.index < tr.index[1]; r[pre] = r[pre] + 0.035 / 252
tb = (D["TBILL3M"].reindex(r.index).ffill() / 100)
def lev(L): return L * r - (L - 1) * (tb + 0.004) / 252 - (0.009 if L > 1 else 0.0003) / 252
cash = tb / 252

def signal(N, b):
    ma = px.rolling(N).mean(); up = px > ma * (1 + b); dn = px < ma * (1 - b)
    s = pd.Series(np.nan, index=px.index); s[up] = 1; s[dn] = 0
    return s.ffill().fillna(0).shift(1)          # trade next day
def run(L, N=None, b=0.0, start="1962-01-01", end=None):
    rr = lev(L)
    if N is None: out = rr
    else:
        s = signal(N, b); out = s * rr + (1 - s) * cash
    out = out.loc[start:end].dropna()
    if N is None: s_ = pd.Series(1.0, index=out.index)
    else: s_ = signal(N, b).loc[out.index]
    return out, s_
def stats(x, s):
    w = (1 + x).cumprod(); y = len(x) / 252; dd = w / w.cummax() - 1
    tr_ = dd.idxmin(); pk = w.loc[:tr_].idxmax(); after = w.loc[tr_:]; rec = after[after >= w[pk]]
    roll = w.pct_change(252).dropna()
    return dict(cagr=w.iloc[-1] ** (1 / y) - 1, vol=x.std() * np.sqrt(252), maxdd=dd.min(), maxdd_date=str(tr_.date()),
                recover_yrs=(rec.index[0] - pk).days / 365.25 if len(rec) else None,
                worst12=roll.min(), time_in=float(s.mean()), switches_per_yr=float(s.diff().abs().sum() / y / 2))
res = {}
grid = list(itertools.product([100, 150, 200, 250], [0.0, 0.01, 0.02, 0.03]))
tr_rows = []
spx_tr = stats(*run(1, None, start="1962-01-01", end="1999-12-31"))
for L in (2, 3):
    for N, b in grid:
        s = stats(*run(L, N, b, "1962-01-01", "1999-12-31"))
        tr_rows.append(dict(L=L, N=N, b=b, **s))
cand = [x for x in tr_rows if x["maxdd"] >= spx_tr["maxdd"]]
best = {L: max([x for x in cand if x["L"] == L], key=lambda x: x["cagr"], default=None) for L in (2, 3)}
print("S&P 1x 1962-1999:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in spx_tr.items()})
for L in (2, 3): print(f"chosen on 1962-1999 for {L}x:", best[L] and (best[L]["N"], best[L]["b"]), best[L] and round(best[L]["cagr"], 3), best[L] and round(best[L]["maxdd"], 3))
def show(lab, x, s):
    st = stats(x, s); rec = "—" if st["recover_yrs"] is None else f"{st['recover_yrs']:.1f}y"
    print(f"  {lab:40} {st['cagr']:6.1%} vol {st['vol']:5.1%} worst {st['maxdd']:6.1%} ({st['maxdd_date'][:7]}) recover {rec:>6} worst12m {st['worst12']:6.1%} in {st['time_in']:4.0%} switches/yr {st['switches_per_yr']:.1f}")
    return st
for lab, (a, z) in {"1962-1999 (rule chosen here)": ("1962-01-01", "1999-12-31"), "2000-2026 (test)": ("2000-01-01", None), "1962-2026 (all)": ("1962-01-01", None)}.items():
    print("==", lab)
    show("S&P 500 buy and hold", *run(1, None, start=a, end=z))
    show("2x buy and hold", *run(2, None, start=a, end=z))
    show("3x buy and hold", *run(3, None, start=a, end=z))
    show("S&P 1x with 200-day rule", *run(1, 200, 0.0, a, z))
    for L in (2, 3):
        if best[L]: show(f"{L}x with rule ({best[L]['N']}d, {best[L]['b']:.0%} buffer)", *run(L, best[L]["N"], best[L]["b"], a, z))
    show("2x with plain 200-day rule", *run(2, 200, 0.0, a, z))
# portfolio view: 80% S&P + 20% 2x-with-rule (the rule part goes to cash when off), rebalanced quarterly
def port(w2, N, b, a, z):
    x1 = lev(1); s = signal(N, b); x2 = s * lev(2) + (1 - s) * cash
    df = pd.DataFrame({"a": x1, "b": x2}).loc[a:z].dropna(); parts = []
    W = np.array([1 - w2, w2])
    for _, g in df.groupby(df.index.to_period("Q")):
        v = (1 + g).cumprod() * W; parts.append(v.sum(1).pct_change().fillna(float((1 + g.iloc[0]) @ W - 1)))
    return pd.concat(parts)
B2 = best[2] or dict(N=200, b=0.0)
print("== Portfolio: 80% S&P + 20% slice")
for a, z, lab in (("1962-01-01", None, "1962-2026"), ("2000-01-01", None, "2000-2026")):
    for w2, lab2, rule in ((0.0, "100% S&P", False), (0.2, "20% 2x always", False), (0.2, "20% 2x with rule", True)):
        if not rule:
            x1 = lev(1); x2 = lev(2); df = pd.DataFrame({"a": x1, "b": x2}).loc[a:z].dropna(); W = np.array([1 - w2, w2]); parts = []
            for _, g in df.groupby(df.index.to_period("Q")):
                v = (1 + g).cumprod() * W; parts.append(v.sum(1).pct_change().fillna(float((1 + g.iloc[0]) @ W - 1)))
            x = pd.concat(parts)
        else: x = port(w2, B2["N"], B2["b"], a, z)
        show(f"{lab} {lab2}", x, pd.Series(1.0, index=x.index))
# current signal
ma = px.rolling(B2["N"]).mean().iloc[-1]; p = px.iloc[-1]; s_now = signal(B2["N"], B2["b"]).iloc[-1]
print("NOW", px.index[-1].date(), "S&P", round(p), f"{B2['N']}d avg", round(ma), f"{p/ma-1:+.1%}", "position for next day:", "IN" if signal(B2['N'], B2['b']).shift(-1).iloc[-2] or (p > ma*(1+B2['b'])) else "OUT",
      "| buy-back level", round(ma * (1 + B2["b"])), "sell level", round(ma * (1 - B2["b"])))
json.dump(dict(best={str(k): v for k, v in best.items()}, train_grid=tr_rows), open("out/leverage_timing.json", "w"), indent=1, default=float)
