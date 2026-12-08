"""
Daily margin-loan zone, from data/index_history.csv (refreshed every weekday by GitHub Actions).

Zones come from scripts/margin_lowrisk.py (S&P 500, every Friday 1962-2025, $1,000 loan
repaid evenly over 12 months vs investing the same cash):
  GREEN  (best odds in US history; NOT safe, see stress test):  S&P 15%+ below its all-time high AND above its 200-day average
                      AND 50-day average above 200-day average (recovery confirmed).
  YELLOW (normal):    S&P above its 200-day average, but not green.
  RED    (avoid):     S&P below its 200-day average.
Writes out/margin_signal.json, out/MARGIN_SIGNAL.md, appends out/margin_signal_history.csv.
"""
import json, os
import pandas as pd

# Stress test (scripts/stress_other_markets.py, Dec 2026): the same green signal applied to markets the
# rule never saw was followed by 12-month losses on a 2x fund of 78% (Nasdaq, April 2000), 67% (Nikkei, 2000),
# 51% (FTSE, 2002) and 81% (DAX, 2002), and in Japan it had no edge at all. The S&P numbers below come from
# only 12 separate green periods. Treat green as "better odds", never as "safe"; size limits do the protecting.
STRESS = ("Stress test: in other markets (Nasdaq 2000, Japan, Europe 2002) this same signal was followed by losses of "
          "50–80% on a 2× fund and up to $380 per $1,000 borrowed, and in Japan it had no edge. US numbers come from only "
          "12 green periods. Keep any loan or leveraged slice small (about 10% of the account for a 2× fund).")
HIST = {  # per $1,000 borrowed, 1962-2025, from margin_lowrisk.py
    "GREEN":  dict(lose="20%", typical="+$46", bad="-$13", worst="-$54"),
    "YELLOW": dict(lose="31%", typical="+$33", bad="-$85", worst="-$272"),
    "RED":    dict(lose="44%", typical="+$20", bad="-$152", worst="-$361"),
}
LEV = {  # per $1,000 moved from the S&P 500 into a 2x S&P ETF (e.g. SSO) and held 12 months, 1962-2025 (leverage_timing analysis)
    "GREEN":  dict(worse="22%", typical="+$76", worst="-$113", dip="-$329"),
    "YELLOW": dict(worse="37%", typical="+$54", worst="-$304", dip="-$780"),
    "RED":    dict(worse="37%", typical="+$64", worst="-$313", dip="-$807"),
}
LABEL = {"GREEN": "🟢 GREEN — best odds in US history (not safe)", "YELLOW": "🟡 YELLOW — normal", "RED": "🔴 RED — avoid"}

D = pd.read_csv("data/index_history.csv", index_col=0, parse_dates=True).sort_index()
px = D["SP500"].dropna(); px = px[~px.index.duplicated()]
ma50, ma200 = px.rolling(50).mean(), px.rolling(200).mean()
high = px.cummax()

def zone_at(i):
    p, h, m50, m200 = px.iloc[i], high.iloc[i], ma50.iloc[i], ma200.iloc[i]
    if p <= m200: return "RED"
    if p <= 0.85 * h and m50 > m200: return "GREEN"
    return "YELLOW"

z, zprev = zone_at(-1), zone_at(-2)
p, h, m50, m200 = (float(x.iloc[-1]) for x in (px, high, ma50, ma200))
vix = D["VIX"].dropna(); t10 = D["TSY10Y"].dropna(); t3 = D["TBILL3M"].dropna()
# how long in this zone
k = 1
while k < len(px) - 1 and zone_at(-1 - k) == z: k += 1
checks = [
    ("S&P at least 15% below its high", p <= 0.85 * h, f"{p/h-1:+.1%} vs high {h:,.0f} (needs {0.85*h:,.0f} or lower)"),
    ("S&P above its 200-day average", p > m200, f"{p/m200-1:+.1%} vs 200-day avg {m200:,.0f}"),
    ("50-day average above 200-day average", m50 > m200, f"50-day {m50:,.0f} vs 200-day {m200:,.0f}"),
]
sig = dict(date=str(px.index[-1].date()), zone=z, previous_zone=zprev, changed=z != zprev,
           trading_days_in_zone=k, sp500=p, high=h, high_date=str(px.idxmax().date()), drawdown=p / h - 1,
           ma50=m50, ma200=m200, vix=float(vix.iloc[-1]), yield_curve_10y_3m=float(t10.iloc[-1] - t3.iloc[-1]),
           checks=[dict(name=n, met=bool(ok), detail=d) for n, ok, d in checks], history=HIST[z], leveraged_etf=dict(window_open=z == "GREEN", history=LEV[z]), stress_test=STRESS)
os.makedirs("out", exist_ok=True)
json.dump(sig, open("out/margin_signal.json", "w"), indent=1)

md = [f"# Margin loan zone: {LABEL[z]}", "",
      f"**{sig['date']}** · S&P 500 {p:,.0f} · {p/h-1:+.1%} from its high ({h:,.0f}, {sig['high_date']})",
      f"In this zone for {k} trading day{'s' if k != 1 else ''}" + (f" · changed from {zprev} today" if sig["changed"] else ""), "",
      "| Green-zone condition | Met | Now |", "|---|---|---|"]
md += [f"| {n} | {'✅' if ok else '❌'} | {d} |" for n, ok, d in checks]
hz = HIST[z]
md += ["", f"History in this zone (per $1,000 borrowed, repaid over 12 months, 1962–2025): "
       f"lost money {hz['lose']} of the time · typical {hz['typical']} · bad case {hz['bad']} · worst {hz['worst']}", "",
       f"Leveraged ETF (2× S&P slice such as SSO, held a little over 12 months so any gain is long-term for tax; never 3×): "
       + ("buy window open — " if z == "GREEN" else "not a buy window — ")
       + f"vs keeping it in the S&P, history in this zone per $1,000: worse {LEV[z]['worse']} of the time · typical {LEV[z]['typical']} · worst {LEV[z]['worst']} · the slice itself dipped as much as {LEV[z]['dip']} during the year", "",
       STRESS, "",
       f"Info only: VIX {sig['vix']:.1f} · 10-year minus 3-month yield {sig['yield_curve_10y_3m']:+.2f} points", "",
       "Personal rules: debt paid off first · loan at most 25% of your own money · low-rate broker · repay within 12 months.",
       "Historical test, not a prediction or financial advice."]
open("out/MARGIN_SIGNAL.md", "w").write("\n".join(md) + "\n")

hist_path = "out/margin_signal_history.csv"
row = pd.DataFrame([dict(date=sig["date"], zone=z, sp500=round(p, 2), drawdown=round(p / h - 1, 4),
                         ma50=round(m50, 2), ma200=round(m200, 2))])
if os.path.exists(hist_path):
    old = pd.read_csv(hist_path); old = old[old.date != sig["date"]]; row = pd.concat([old, row])
row.to_csv(hist_path, index=False)
print("\n".join(md))
