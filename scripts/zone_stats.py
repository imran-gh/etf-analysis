"""
History behind the daily zones, recomputed from the data on every run (nothing hard-coded).

S&P 500 total return, every Friday since 1962. The zone is decided at that day's close and
money goes in from the NEXT trading day.
  loan : $1,000 margin loan repaid evenly over 12 months (interest = 3-month T-bill + 1.5%)
         minus investing the same cash monthly. Positive = the loan helped.
  lev2 : $1,000 in a 2x daily-reset S&P fund (0.9% fee, financing at T-bill + 0.4%) held 12 months,
         minus $1,000 in the plain index; plus the 2x fund's own return and its worst dip on the way.
Writes out/zone_stats.json (read by margin_signal.py).
"""
import json
import numpy as np, pandas as pd

D = pd.read_csv("data/index_history.csv", index_col=0, parse_dates=True).sort_index()
px = D["SP500"].dropna(); px = px[~px.index.duplicated()]
r = px.pct_change(); tr = D["SP500TR"].dropna().pct_change(); r.loc[tr.index] = tr
pre = r.index < tr.index[1]; r[pre] = r[pre] + 0.035 / 252          # approx dividends before 1988
r = r.loc["1962-01-01":].dropna(); idx = r.index
tb = (D["TBILL3M"].reindex(idx).ffill() / 100).values
R = r.values; MR = (tb + 0.015) / 252
x1 = np.cumprod(1 + R - 0.0003 / 252)
x2 = np.cumprod(1 + 2 * R - (tb + 0.004) / 252 - 0.009 / 252)
p = px.reindex(idx).values
ma50, ma200 = px.rolling(50).mean().reindex(idx).values, px.rolling(200).mean().reindex(idx).values
dd = (px / px.cummax() - 1).reindex(idx).values
MONTH, TERM = 21, 12; H = MONTH * TERM; LOAN = 1000.0; P = LOAN / TERM

def zone(i):
    if p[i] <= ma200[i]: return "RED"
    return "GREEN" if (dd[i] <= -0.15 and ma50[i] > ma200[i]) else "YELLOW"

rows = []
for i in range(len(R) - H - 1):
    if idx[i].weekday() != 4: continue
    a, loan, b, acc = LOAN, LOAN, 0.0, 0.0
    for k in range(1, H + 1):
        j = i + k; a *= 1 + R[j]; b *= 1 + R[j]; acc += loan * MR[j]
        if k % MONTH == 0:
            pay = min(P, loan) + acc; loan -= min(P, loan); acc = 0.0; b += pay
    path = x2[i:i + H + 1] / x2[i]
    rows.append((idx[i], zone(i), a - loan - b, 1000 * (x2[i + H] / x2[i] - x1[i + H] / x1[i]),
                 x2[i + H] / x2[i] - 1, x1[i + H] / x1[i] - 1, path.min() - 1))
df = pd.DataFrame(rows, columns=["date", "zone", "loan", "lev2", "lev2_abs", "idx_abs", "lev2_dip"]).set_index("date")

out = dict(period=[str(df.index[0].date()), str(df.index[-1].date())], data_to=str(idx[-1].date()), zones={})
for z in ("GREEN", "YELLOW", "RED"):
    g = df[df.zone == z]
    out["zones"][z] = dict(
        weeks=int(len(g)), share=float(len(g) / len(df)),
        episodes=int((g.index.to_series().diff().dt.days > 60).sum() + 1),
        loan=dict(lost=float((g.loan <= 0).mean()), mean=float(g.loan.mean()), p10=float(g.loan.quantile(0.10)), worst=float(g.loan.min())),
        lev2=dict(worse=float((g.lev2 < 0).mean()), mean=float(g.lev2.mean()), worst=float(g.lev2.min()),
                  abs_mean=float(g.lev2_abs.mean()), abs_up=float((g.lev2_abs > 0).mean()), abs_worst=float(g.lev2_abs.min()),
                  dip_worst=float(g.lev2_dip.min())),
        index_abs_mean=float(g.idx_abs.mean()), index_abs_worst=float(g.idx_abs.min()))
json.dump(out, open("out/zone_stats.json", "w"), indent=1)
for z, s in out["zones"].items():
    print(f"{z:6} weeks {s['weeks']:4d} ({s['episodes']} periods) | loan: lost {s['loan']['lost']:.0%} avg {s['loan']['mean']:+.0f} p10 {s['loan']['p10']:+.0f} worst {s['loan']['worst']:+.0f}"
          f" | 2x vs index: worse {s['lev2']['worse']:.0%} avg {s['lev2']['mean']:+.0f} worst {s['lev2']['worst']:+.0f} | 2x itself: avg {s['lev2']['abs_mean']:+.1%} up {s['lev2']['abs_up']:.0%} worst {s['lev2']['abs_worst']:+.1%} dip {s['lev2']['dip_worst']:+.1%}")
