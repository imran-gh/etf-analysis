"""
When did a small margin loan pay off best?

Plan A (margin): borrow $2,500 on day 0 and invest it; repay $500 per month
                 (interest at 3-month T-bill + 1.5%, like IBKR Pro); once repaid,
                 the rest of each $500 is invested.
Plan B (no margin): invest $500 per month.
Both plans spend the same cash each month; the existing portfolio is the same in
both, so only this extra money is compared. Outcome = A minus B after 12 months.

Market: S&P 500 total return (^SP500TR from 1988; before that price + 3.5%/yr
dividends, an approximation). Starts: every Friday, 1960 to 12 months ago.
Conditions at the start: drawdown from the all-time high, VIX (1990+),
price vs its 200-day average.
Rule chosen on 1960-1999, then tested on 2000-2026.
"""
import json, sys
import numpy as np, pandas as pd

D = pd.read_csv("data/index_history.csv", index_col=0, parse_dates=True).sort_index()
px = D["SP500"].dropna()
px = px[~px.index.duplicated()]
ret = px.pct_change()
tr = D["SP500TR"].dropna().pct_change()
r = ret.copy()
r.loc[tr.index] = tr                                     # real total return where available
pre = r.index < tr.index[1]
r[pre] = r[pre] + 0.035 / 252                            # approx dividends before 1988
r = r.loc["1960-01-01":].dropna()
tb = D["TBILL3M"].reindex(r.index).ffill() / 100
mrate = (tb + 0.015) / 252                               # daily margin rate

ath = px.cummax()
dd = (px / ath - 1).reindex(r.index)
ma200 = px.rolling(200).mean().reindex(r.index)
above200 = (px.reindex(r.index) > ma200)
vix = D["VIX"].reindex(r.index).ffill()

R = r.values; MR = mrate.values; n = len(R)
MONTH = 21; H = 12 * MONTH
def outcome(i):
    a_inv, loan, b_inv = 2500.0, 2500.0, 0.0
    for k in range(H):
        j = i + k + 1          # invest from the day AFTER the signal day (no look-ahead)
        a_inv *= 1 + R[j]; b_inv *= 1 + R[j]
        if loan > 0: loan *= 1 + MR[j]
        if (k + 1) % MONTH == 0:
            pay = min(500.0, loan); loan -= pay; a_inv += 500.0 - pay
            b_inv += 500.0
    return a_inv - loan - b_inv

idx = r.index
starts = [i for i in range(n - H - 1) if idx[i].weekday() == 4]
res = pd.DataFrame({
    "date": idx[starts],
    "diff": [outcome(i) for i in starts],
    "dd": dd.values[starts], "vix": vix.values[starts],
    "above200": above200.values[starts], "rate": (tb.values[starts] + 0.015),
}).set_index("date")

def summ(s):
    s = s.dropna()
    if len(s) == 0: return None
    return dict(n=int(len(s)), win=float((s > 0).mean()), mean=float(s.mean()), median=float(s.median()),
                p10=float(s.quantile(0.10)), worst=float(s.min()), worst_date=str(s.idxmin().date()))

out = {"period": [str(res.index.min().date()), str(res.index.max().date())], "all": summ(res["diff"])}
bins = [-1, -0.30, -0.20, -0.10, -0.05, 1e-9]
labels = ["30%+ down", "20-30% down", "10-20% down", "5-10% down", "within 5% of high"]
res["dd_bucket"] = pd.cut(res.dd, bins=bins, labels=labels)
out["by_drawdown"] = {str(k): summ(g["diff"]) for k, g in res.groupby("dd_bucket", observed=True)}
v = res[res.vix.notna()].copy()
v["vix_bucket"] = pd.cut(v.vix, [0, 15, 20, 30, 40, 200], labels=["under 15", "15-20", "20-30", "30-40", "over 40"])
out["by_vix"] = {str(k): summ(g["diff"]) for k, g in v.groupby("vix_bucket", observed=True)}
out["by_trend"] = {("above 200-day avg" if k else "below 200-day avg"): summ(g["diff"]) for k, g in res.groupby("above200")}

# --- rule search on 1960-1999, evaluated on 2000-2026 ---
train, test = res.loc[:"1999-12-31"], res.loc["2000-01-01":]
cands = {}
for th in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
    cands[f"S&P {int(th*100)}%+ below its high"] = lambda df, th=th: df.dd <= -th
    cands[f"S&P {int(th*100)}%+ below high and back above 200-day avg"] = lambda df, th=th: (df.dd <= -th) & df.above200
    cands[f"S&P {int(th*100)}%+ below high and below 200-day avg"] = lambda df, th=th: (df.dd <= -th) & ~df.above200
rules = []
for name, f in cands.items():
    a, b = summ(train["diff"][f(train)]), summ(test["diff"][f(test)])
    if a and b and a["n"] >= 30:
        rules.append(dict(rule=name, train=a, test=b))
base_tr, base_te = summ(train["diff"]), summ(test["diff"])
# pick by training mean, require training win rate above baseline
ok = [x for x in rules if x["train"]["win"] > base_tr["win"]]
best = sorted(ok, key=lambda x: x["train"]["mean"], reverse=True)[:5]
out["baseline"] = dict(train=base_tr, test=base_te)
out["top_rules"] = best
out["all_rules"] = rules

# VIX rule (1990+ only, so in- and out-of-sample split 1990-2007 / 2008-2026)
vt, vs = v.loc[:"2007-12-31"], v.loc["2008-01-01":]
vr = []
for th in (20, 25, 30, 35, 40):
    vr.append(dict(rule=f"VIX above {th}", train=summ(vt["diff"][vt.vix > th]), test=summ(vs["diff"][vs.vix > th])))
out["vix_rules"] = vr
out["vix_baseline"] = dict(train=summ(vt["diff"]), test=summ(vs["diff"]))

# --- conditions now ---
last = px.index[-1]
out["now"] = dict(date=str(last.date()), sp500=float(px.iloc[-1]), high=float(ath.iloc[-1]),
                  high_date=str(px.idxmax().date()), drawdown=float(px.iloc[-1] / ath.iloc[-1] - 1),
                  ma200=float(px.rolling(200).mean().iloc[-1]), above200=bool(px.iloc[-1] > px.rolling(200).mean().iloc[-1]),
                  vix=float(D["VIX"].dropna().iloc[-1]), tbill=float(D["TBILL3M"].dropna().iloc[-1]))
res.to_csv("out/margin_timing_starts.csv")
json.dump(out, open("out/margin_timing.json", "w"), indent=1, default=float)

f = lambda s: f"n={s['n']:5d} win {s['win']:4.0%} mean {s['mean']:+5.0f} median {s['median']:+5.0f} p10 {s['p10']:+5.0f} worst {s['worst']:+6.0f} ({s['worst_date']})"
print("period", out["period"]); print("ALL      ", f(out["all"]))
print("-- by drawdown at start"); [print(f"{k:18}", f(s)) for k, s in out["by_drawdown"].items()]
print("-- by VIX at start (1990+)"); [print(f"{k:18}", f(s)) for k, s in out["by_vix"].items()]
print("-- by trend"); [print(f"{k:18}", f(s)) for k, s in out["by_trend"].items()]
print("-- baseline train/test"); print(" train", f(base_tr)); print(" test ", f(base_te))
print("-- all rules (train | test)")
for x in rules: print(f"{x['rule']:55}", "TRAIN", f(x["train"]), "| TEST", f(x["test"]))
print("-- VIX rules (train 1990-2007 | test 2008-2026)")
print(" baseline", f(out["vix_baseline"]["train"]), "|", f(out["vix_baseline"]["test"]))
for x in vr:
    if x["train"] and x["test"]: print(f" {x['rule']:12}", f(x["train"]), "|", f(x["test"]))
print("NOW", out["now"])
