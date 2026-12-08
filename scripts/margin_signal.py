"""
Daily margin-loan / leveraged-ETF zone, from data/index_history.csv (refreshed every weekday by GitHub Actions).

  GREEN  (best odds in US history; NOT safe, see stress test):
         S&P 500 15%+ below its all-time high AND above its 200-day average
         AND 50-day average above 200-day average.
  YELLOW (normal):  S&P 500 above its 200-day average, but not green.
  RED    (avoid):   S&P 500 below its 200-day average.
The history shown for each zone is read from out/zone_stats.json, which scripts/zone_stats.py
recomputes from the data on every run.
Writes out/margin_signal.json, out/MARGIN_SIGNAL.md, appends out/margin_signal_history.csv.
"""
import json, os
import pandas as pd

# Stress test (scripts/stress_other_markets.py, Dec 2026): the same green signal applied to markets the
# rule never saw was followed by 12-month losses on a 2x fund of 78% (Nasdaq, April 2000), 67% (Nikkei, 2000),
# 51% (FTSE, 2002) and 81% (DAX, 2002), and in Japan it had no edge at all. Treat green as "better odds",
# never as "safe"; size limits do the protecting.
STRESS = ("Stress test: in other markets (Nasdaq 2000, Japan, Europe 2002) this same signal was followed by losses of "
          "50–80% on a 2× fund and up to $380 per $1,000 borrowed, and in Japan it had no edge. US numbers come from only "
          "{n} green periods. Keep any loan or leveraged slice small (about 10% of the account for a 2× fund).")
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
k = 1                                                     # trading days in the current zone
while k < len(px) - 1 and zone_at(-1 - k) == z: k += 1
checks = [
    ("S&P at least 15% below its high", p <= 0.85 * h, f"{p/h-1:+.1%} vs high {h:,.0f} (needs {0.85*h:,.0f} or lower)"),
    ("S&P above its 200-day average", p > m200, f"{p/m200-1:+.1%} vs 200-day avg {m200:,.0f}"),
    ("50-day average above 200-day average", m50 > m200, f"50-day {m50:,.0f} vs 200-day {m200:,.0f}"),
]
ZS = json.load(open("out/zone_stats.json"))
s = ZS["zones"][z]; L, V = s["loan"], s["lev2"]
yrs = f"{ZS['period'][0][:4]}–{ZS['period'][1][:4]}"
stress = STRESS.format(n=ZS["zones"]["GREEN"]["episodes"])
money = lambda x: f"{'+' if x >= 0 else '-'}${abs(x):,.0f}"
sig = dict(date=str(px.index[-1].date()), zone=z, previous_zone=zprev, changed=z != zprev,
           trading_days_in_zone=k, sp500=p, high=h, high_date=str(px.idxmax().date()), drawdown=p / h - 1,
           ma50=m50, ma200=m200, vix=float(vix.iloc[-1]), yield_curve_10y_3m=float(t10.iloc[-1] - t3.iloc[-1]),
           checks=[dict(name=n, met=bool(ok), detail=d) for n, ok, d in checks],
           history=dict(period=ZS["period"], weeks=s["weeks"], separate_periods=s["episodes"], loan_per_1000=L, lev2_per_1000=V),
           leveraged_etf=dict(window_open=z == "GREEN"), stress_test=stress)
os.makedirs("out", exist_ok=True)
json.dump(sig, open("out/margin_signal.json", "w"), indent=1)

md = [f"# Margin loan zone: {LABEL[z]}", "",
      f"**{sig['date']}** · S&P 500 {p:,.0f} · {p/h-1:+.1%} from its high ({h:,.0f}, {sig['high_date']})",
      f"In this zone for {k} trading day{'s' if k != 1 else ''}" + (f" · changed from {zprev} today" if sig["changed"] else ""), "",
      "| Green-zone condition | Met | Now |", "|---|---|---|"]
md += [f"| {n} | {'✅' if ok else '❌'} | {d} |" for n, ok, d in checks]
md += ["", f"Margin loan history in this zone (S&P 500, {yrs}, {s['episodes']} separate periods; per $1,000 borrowed, repaid over 12 months): "
       f"lost money {L['lost']:.0%} of the time · average {money(L['mean'])} · bad case {money(L['p10'])} · worst {money(L['worst'])}", "",
       "Leveraged ETF (2× S&P slice such as SSO, held a little over 12 months so any gain is long-term for tax; never 3×): "
       + ("buy window open — " if z == "GREEN" else "not a buy window — ")
       + f"history in this zone: the 2× fund returned {V['abs_mean']:+.0%} on average over the next year, was up {V['abs_up']:.0%} of the time, "
         f"worst year {V['abs_worst']:+.0%}, worst dip on the way {V['dip_worst']:+.0%}; versus the plain S&P per $1,000: "
         f"behind {V['worse']:.0%} of the time · average {money(V['mean'])} · worst {money(V['worst'])}", "",
       stress, "",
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
