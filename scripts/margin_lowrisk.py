"""
Which market conditions made a small margin loan LOWEST RISK?

Loan: $1,000 borrowed on day 0 and invested in the S&P 500 (total return); repaid evenly
over 12 months plus interest (3-month T-bill + 1.5%, like IBKR Pro). The no-loan plan
invests the same cash each month. Outcome = loan plan minus no-loan plan after 12 months,
per $1,000 borrowed (scale for other sizes).

Risk = chance of losing, 10th-percentile outcome (bad-but-plausible case), worst case.
Conditions use only data known on the start day. Starts: every Friday 1962-2025.
Rules are chosen on 1962-1999 and then checked on 2000-2025, which they never saw.
"""
import itertools, json
import numpy as np, pandas as pd

D = pd.read_csv("data/index_history.csv", index_col=0, parse_dates=True).sort_index()
px = D["SP500"].dropna(); px = px[~px.index.duplicated()]
r = px.pct_change(); tr = D["SP500TR"].dropna().pct_change()
r.loc[tr.index] = tr; pre = r.index < tr.index[1]; r[pre] = r[pre] + 0.035 / 252
r = r.loc["1962-01-01":].dropna(); idx = r.index
tb = D["TBILL3M"].reindex(idx).ffill() / 100; MR = ((tb + 0.015) / 252).values
p = px.reindex(idx)
ma50, ma200 = px.rolling(50).mean().reindex(idx), px.rolling(200).mean().reindex(idx)
feat = pd.DataFrame(index=idx)
feat["dd"] = (px / px.cummax() - 1).reindex(idx)
feat["above200"] = p > ma200
feat["above50"] = p > ma50
feat["golden"] = ma50 > ma200
feat["mom6"] = px.pct_change(126).reindex(idx)
feat["mom12"] = px.pct_change(252).reindex(idx)
feat["offlow"] = (px / px.rolling(252).min() - 1).reindex(idx)
feat["vol1m"] = (px.pct_change().rolling(21).std() * np.sqrt(252)).reindex(idx)
feat["curve"] = (D["TSY10Y"] - D["TBILL3M"]).reindex(idx).ffill()
feat["stretch"] = p / ma200 - 1

R = r.values; MONTH = 21; TERM = 12; H = TERM * MONTH; LOAN = 1000.0; P = LOAN / TERM
def outcome(i):
    a, loan, b, acc = LOAN, LOAN, 0.0, 0.0
    worst_gap = 0.0
    for k in range(H):
        j = i + k + 1; a *= 1 + R[j]; b *= 1 + R[j]; acc += loan * MR[j]   # from the day after the signal day
        if (k + 1) % MONTH == 0:
            pay = min(P, loan) + acc; loan -= min(P, loan); acc = 0.0; b += pay
        worst_gap = min(worst_gap, a - loan - acc - b)
    return a - loan - b, worst_gap
S = [i for i in range(len(R) - H - 1) if idx[i].weekday() == 4]
o = [outcome(i) for i in S]
res = feat.iloc[S].copy()
res["diff"] = [x[0] for x in o]; res["worst_during"] = [x[1] for x in o]

C = {
    "S&P above 200-day avg": lambda f: f.above200,
    "S&P below 200-day avg": lambda f: ~f.above200,
    "S&P above 50-day avg": lambda f: f.above50,
    "50-day avg above 200-day avg": lambda f: f.golden,
    "6-month return positive": lambda f: f.mom6 > 0,
    "12-month return positive": lambda f: f.mom12 > 0,
    "within 5% of the high": lambda f: f.dd > -0.05,
    "10%+ below the high": lambda f: f.dd <= -0.10,
    "15%+ below the high": lambda f: f.dd <= -0.15,
    "20%+ below the high": lambda f: f.dd <= -0.20,
    "up 10%+ from 1-year low": lambda f: f.offlow >= 0.10,
    "up 20%+ from 1-year low": lambda f: f.offlow >= 0.20,
    "calm: 1-month volatility under 15%": lambda f: f.vol1m < 0.15,
    "1-month volatility under 20%": lambda f: f.vol1m < 0.20,
    "yield curve not inverted": lambda f: f.curve > 0,
    "under 8% above 200-day avg": lambda f: f.stretch < 0.08,
}
def stats(s):
    s = s.dropna()
    if len(s) == 0: return None
    return dict(n=int(len(s)), lose=float((s <= 0).mean()), mean=float(s.mean()), median=float(s.median()),
                p10=float(s.quantile(0.10)), worst=float(s.min()), worst_date=str(s.idxmin().date()))
def episodes(mask):
    d = mask[mask].index.to_series()
    return int((d.diff().dt.days > 60).sum() + (1 if len(d) else 0))

train, test = res.loc[:"1999-12-31"], res.loc["2000-01-01":]
rows = []
names = list(C)
for k in (1, 2, 3):
    for combo in itertools.combinations(names, k):
        mtr = np.logical_and.reduce([C[c](train) for c in combo])
        mte = np.logical_and.reduce([C[c](test) for c in combo])
        mtr, mte = pd.Series(mtr, index=train.index), pd.Series(mte, index=test.index)
        if mtr.sum() < 100 or mte.sum() < 50 or episodes(mtr) < 4: continue
        a, b = stats(train["diff"][mtr]), stats(test["diff"][mte])
        rows.append(dict(rule=" + ".join(combo), k=k, train=a, test=b, ep_train=episodes(mtr), ep_test=episodes(mte),
                         share=float((mtr.sum() + mte.sum()) / len(res))))
# choose on TRAINING data only: best 10th-percentile outcome, then lowest chance of losing
rows.sort(key=lambda x: (x["train"]["p10"], -x["train"]["lose"]), reverse=True)
out = dict(baseline=dict(train=stats(train["diff"]), test=stats(test["diff"]), all=stats(res["diff"])),
           top=rows[:25], n_rules=len(rows))
singles = [x for x in rows if x["k"] == 1]
out["singles"] = singles
json.dump(out, open("out/margin_lowrisk.json", "w"), indent=1, default=float)
res.to_csv("out/margin_lowrisk_starts.csv")

f = lambda s: f"n={s['n']:4d} lose {s['lose']:4.0%} mean {s['mean']:+4.0f} p10 {s['p10']:+5.0f} worst {s['worst']:+5.0f} ({s['worst_date'][:7]})"
print("rules tested:", len(rows))
b = out["baseline"]; print(f"{'ANY TIME':70} TRAIN {f(b['train'])} | TEST {f(b['test'])}")
print("-- single conditions")
for x in singles: print(f"{x['rule']:70} TRAIN {f(x['train'])} | TEST {f(x['test'])}")
print("-- top 25 by training 10th percentile")
for x in rows[:25]: print(f"{x['rule'][:70]:70} TRAIN {f(x['train'])} | TEST {f(x['test'])} ep {x['ep_train']}/{x['ep_test']} share {x['share']:.0%}")
