"""Short summary of the latest ETF screen (out/results.json, out/combos_long.json) -> out/SCREEN_SUMMARY.md,
plus one row per run in out/screen_history.csv so quarter-to-quarter changes can be compared."""
import json, os, datetime
import pandas as pd
r = json.load(open("out/results.json")); c = json.load(open("out/combos_long.json"))
L = r["log"]; spy = r["spy"]["full"]
picked = [x["ticker"] for x in r["picked"]]; held = [x["ticker"] for x in r["picked"] if x.get("held_up")]
full = [x["ticker"] for x in r["full_beat"]]; five = [x["ticker"] for x in r["five_year"]["rows"][:10]]
top2 = [x["mix"] for x in c["top2"][:3]]; top3 = [x["mix"] for x in c["top3"][:3]]
fair = f'{L["combos_held_test"]:,} of {L["combos_passing_train"]:,} mixes picked on 2011–2019 still beat SPY in 2020+ ({L["combos_held_test"]/max(L["combos_passing_train"],1):.1%}; random mixes {L["random_combo_held_rate"]:.1%})'
md = [f"# ETF screen — data to {r['as_of']}", "",
      f"- ETFs with full history since 2011: {L['long_history_clean']} (of {L['universe']:,} US-listed)",
      f"- SPY 2011–now: {spy['cagr']:.1%}/yr, volatility {spy['vol']:.1%}",
      f"- Single ETFs that beat SPY with lower volatility in 2011–2019: {', '.join(picked) or 'none'}; still did after 2020: {', '.join(held) or 'none'}",
      f"- Beat SPY with lower volatility over the whole period (hindsight): {', '.join(full) or 'none'}",
      f"- Last 5 years, top by risk-adjusted return: {', '.join(five) or 'none'}",
      f"- Fair test of mixes: {fair}",
      f"- Best long-term 2-fund mixes (hindsight): {' | '.join(top2)}",
      f"- Best long-term 3-fund mixes (hindsight): {' | '.join(top3)}",
      f"- Long-term mixes beating SPY in both halves: {c['n_win2']} two-fund, {c['n_win3']:,} three-fund", "",
      "Historical screen, not financial advice."]
os.makedirs("out", exist_ok=True)
open("out/SCREEN_SUMMARY.md", "w").write("\n".join(md) + "\n")
row = pd.DataFrame([dict(run=str(datetime.date.today()), as_of=r["as_of"], picked=" ".join(picked), held=" ".join(held),
                         full_period=" ".join(full), five_year_top=" ".join(five), top2=" | ".join(top2), top3=" | ".join(top3),
                         win2=c["n_win2"], win3=c["n_win3"])])
p = "out/screen_history.csv"
if os.path.exists(p):
    old = pd.read_csv(p); old = old[old.as_of != r["as_of"]]; row = pd.concat([old, row])
row.to_csv(p, index=False)
print("\n".join(md))
