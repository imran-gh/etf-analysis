"""Margin timing with a chosen repayment term (months). Same data and zones as margin_timing.py.
Plan A: borrow $2,500 day 0, repay principal evenly over TERM months plus each month's interest.
Plan B: invest the exact same monthly cash. Outcome after TERM months (loan fully repaid)."""
import sys, json
import numpy as np, pandas as pd
TERM = int(sys.argv[1]) if len(sys.argv) > 1 else 12
D = pd.read_csv("data/index_history.csv", index_col=0, parse_dates=True).sort_index()
px = D["SP500"].dropna(); px = px[~px.index.duplicated()]
r = px.pct_change(); tr = D["SP500TR"].dropna().pct_change()
r.loc[tr.index] = tr; pre = r.index < tr.index[1]; r[pre] = r[pre] + 0.035 / 252
r = r.loc["1960-01-01":].dropna()
tb = D["TBILL3M"].reindex(r.index).ffill() / 100; MR = ((tb + 0.015) / 252).values
dd = (px / px.cummax() - 1).reindex(r.index).values
above = (px > px.rolling(200).mean()).reindex(r.index).values
R = r.values; MONTH = 21; H = TERM * MONTH; P = 2500 / TERM
def outcome(i):
    a, loan, b, acc = 2500.0, 2500.0, 0.0, 0.0
    for k in range(H):
        j = i + k + 1; a *= 1 + R[j]; b *= 1 + R[j]   # from the day after the signal day
        acc += loan * MR[j]                       # interest accrues daily, paid monthly
        if (k + 1) % MONTH == 0:
            pay = min(P, loan) + acc; loan -= min(P, loan); acc = 0.0
            b += pay                              # no-loan plan invests the same cash
    return a - loan - b
idx = r.index; S = [i for i in range(len(R) - H - 1) if idx[i].weekday() == 4]
res = pd.DataFrame({"diff": [outcome(i) for i in S], "dd": dd[S], "above": above[S]}, index=idx[S])
def f(s):
    return f"n={len(s):5d} win {(s>0).mean():4.0%} avg {s.mean():+5.0f} median {s.median():+5.0f} worst {s.min():+6.0f} ({s.idxmin().date()})"
zones = {"GREEN 15%+ down & above 200d": lambda d: (d.dd <= -0.15) & d.above,
         "NORMAL above 200d": lambda d: d.above,
         "AVOID below 200d": lambda d: ~d.above,
         "ANY time": lambda d: d.dd <= 0}
print(f"== repay over {TERM} months, outcome after {TERM} months, starts {res.index[0].date()}..{res.index[-1].date()}")
for name, z in zones.items():
    full, te = res[z(res)]["diff"], res.loc["2000":][z(res.loc["2000":])]["diff"]
    print(f"{name:30} ALL {f(full)}\n{'':30} 2000+ {f(te)}")
