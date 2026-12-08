"""
Daily dip alert and recession warning (no borrowing involved).
Inputs: data/index_history.csv (S&P 500, yields) and data/macro.csv from FRED
(UNRATE, BAMLH0A0HYM2), both refreshed every weekday by GitHub Actions.
Writes out/market_signals.json and out/MARKET_SIGNALS.md.

Dip alert: how far the S&P 500 is below its all-time high. History (every Friday 1962-2025,
S&P 500 total return over the next 12 months):
   under 5% below:  avg +11%, up 78% of the time      10-20% below: avg +11%, up 77%
   20-30% below:    avg +12%, up 84%                  30%+ below:   avg +23%, up 98%
Recession warning, three checks (2 or more = warning):
   yield curve (10-year minus 3-month) inverted now or in the last 12 months;
   Sahm rule: 3-month average unemployment 0.5+ points above its low of the past 12 months;
   credit stress: high-yield bond spread 5%+ or up 1.5+ points in 3 months.
"""
import json, os
import pandas as pd

D = pd.read_csv("data/index_history.csv", index_col=0, parse_dates=True).sort_index()
px = D["SP500"].dropna(); px = px[~px.index.duplicated()]
p, h = float(px.iloc[-1]), float(px.cummax().iloc[-1]); dd = p / h - 1
date = px.index[-1]

DIP = [(-0.30, "🟣 DEEP DIP", "30%+ below the high", "next 12 months avg +23%, up 98% of the time (1962–2025)",
        "In US history the best time to add extra savings (not borrowed money). Not reliable everywhere: in Japan, deep dips were followed by weak returns for decades."),
       (-0.20, "🟢 BIG DIP", "20–30% below the high", "next 12 months avg +12%, up 84% of the time",
        "Slightly better than normal in US history, and no edge in several other markets. Fine to add spare cash beyond your emergency fund and debt payments; don't borrow for it."),
       (-0.10, "🟡 CORRECTION", "10–20% below the high", "next 12 months avg +11%, up 77% of the time — about the same as normal",
        "Keep investing as usual; no special advantage yet."),
       (-1e9, "⚪ NORMAL", "within 10% of the high", "next 12 months avg +11%, up 78% of the time",
        "Keep investing as usual.")]
for th, label, desc, stat, act in DIP:
    if dd <= th or th == -1e9:
        dip = dict(label=label, desc=desc, history=stat, action=act); break
next_levels = {f"{int(x*100)}% below": round(h * (1 - x)) for x in (0.10, 0.20, 0.30)}

checks = []
curve = (D["TSY10Y"] - D["TBILL3M"]).dropna()
c_now = float(curve.iloc[-1])
c_12 = curve.loc[curve.index[-1] - pd.Timedelta(days=365):]
checks.append(dict(name="Yield curve (10-year minus 3-month)", warn=bool((c_12 < 0).any()),
                   detail=f"{c_now:+.2f} points now; " + ("inverted within the last 12 months" if (c_12 < 0).any() else "not inverted in the last 12 months")))
macro = None
if os.path.exists("data/macro.csv"):
    macro = pd.read_csv("data/macro.csv", index_col=0, parse_dates=True).sort_index()
if macro is not None and "UNRATE" in macro and macro["UNRATE"].notna().sum() > 15:
    u = macro["UNRATE"].dropna(); u3 = u.rolling(3).mean()
    sahm = float(u3.iloc[-1] - u3.iloc[-13:-1].min())
    checks.append(dict(name="Unemployment (Sahm rule)", warn=sahm >= 0.5,
                       detail=f"{u.iloc[-1]:.1f}% unemployment ({u.index[-1]:%b %Y}); 3-month avg {sahm:+.2f} points vs its 12-month low (warning at +0.50)"))
else:
    checks.append(dict(name="Unemployment (Sahm rule)", warn=None, detail="data not available today"))
if macro is not None and "BAMLH0A0HYM2" in macro and macro["BAMLH0A0HYM2"].notna().sum() > 70:
    s = macro["BAMLH0A0HYM2"].dropna(); s_now = float(s.iloc[-1])
    s_3m = float(s.loc[:s.index[-1] - pd.Timedelta(days=91)].iloc[-1])
    checks.append(dict(name="Credit stress (high-yield bond spread)", warn=(s_now >= 5.0) or (s_now - s_3m >= 1.5),
                       detail=f"{s_now:.2f}% ({s_now - s_3m:+.2f} vs 3 months ago; warning at 5% or +1.5)"))
else:
    checks.append(dict(name="Credit stress (high-yield bond spread)", warn=None, detail="data not available today"))
n_warn = sum(1 for c in checks if c["warn"])
n_ok = sum(1 for c in checks if c["warn"] is not None)
gauge = "🔴 WARNING" if n_warn >= 2 else ("🟡 WATCH" if n_warn == 1 else "🟢 CALM")
meaning = {"🔴 WARNING": "Several recession signs are flashing. Be cautious about adding risk (no margin, no leveraged funds); keep regular investing and your emergency fund.",
           "🟡 WATCH": "One sign is flashing. Nothing to change, but don't add extra risk.",
           "🟢 CALM": "No recession signs flashing."}[gauge]

sig = dict(date=str(date.date()), sp500=p, high=h, drawdown=dd, dip=dip, dip_levels=next_levels,
           recession=dict(gauge=gauge, warnings=n_warn, checks_available=n_ok, checks=checks, meaning=meaning))
# "changed" compares with the last EARLIER trading day in the history file, so re-running the job
# on the same day can never hide a change.
os.makedirs("out", exist_ok=True)
hist_path = "out/market_signals_history.csv"
hist = pd.read_csv(hist_path) if os.path.exists(hist_path) else pd.DataFrame(columns=["date", "dip", "recession"])
earlier = hist[hist.date < sig["date"]]
prev = earlier.iloc[-1] if len(earlier) else None
sig["dip_changed"] = bool(prev is not None and prev["dip"] != dip["label"])
sig["recession_changed"] = bool(prev is not None and prev["recession"] != gauge)
sig["previous"] = None if prev is None else dict(date=prev["date"], dip=prev["dip"], recession=prev["recession"])
hist = pd.concat([hist[hist.date != sig["date"]], pd.DataFrame([dict(date=sig["date"], dip=dip["label"], recession=gauge)])])
hist.to_csv(hist_path, index=False)
os.makedirs("out", exist_ok=True)
json.dump(sig, open("out/market_signals.json", "w"), indent=1)

md = [f"# Market signals — {sig['date']}", "",
      f"## Dip alert: {dip['label']}", f"S&P 500 {p:,.0f} · {dd:+.1%} from its high ({h:,.0f}) · {dip['desc']}",
      f"History: {dip['history']}.", f"**{dip['action']}**",
      "Alert levels: " + " · ".join(f"{k}: {v:,}" for k, v in next_levels.items()), "",
      f"## Recession warning: {gauge} ({n_warn} of {n_ok} signs)", ""]
md += [f"- {'⚠️' if c['warn'] else ('✅' if c['warn'] is False else '—')} {c['name']}: {c['detail']}" for c in checks]
md += ["", meaning, "", "Historical patterns, not predictions or financial advice."]
open("out/MARKET_SIGNALS.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
