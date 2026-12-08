#!/usr/bin/env python3
"""
Chance of reaching a savings goal, from S&P 500 history.

Your numbers are passed on the command line and nothing is saved, so no personal figures live in this repo.
Example:
  python3 scripts/goal_sim.py --start 8000 --monthly 1000 --months 60 --goal 100000 \
      --extra-from 9 --compare 250,500,1000

How it works: monthly S&P 500 total returns since 1962 (data/index_history.csv; dividends before 1988
approximated at 3.5% a year) are re-drawn in 12-month blocks to build thousands of possible futures.
Each month the balance grows by that month's return, then the contribution is added.
--extra-from N: the extra amounts in --compare (and --extra) start in month N (1 = first month).
Standard library only. Past returns are not a forecast; a tech-heavy account would vary more.
"""
import argparse, csv, json, random

def monthly_returns(path, start="1962-01"):
    last = {}
    with open(path, newline="") as f:
        rd = csv.DictReader(f); datecol = rd.fieldnames[0]
        for row in rd:
            ym = row[datecol][:7]; p, t = row.get("SP500") or "", row.get("SP500TR") or ""
            prev = last.get(ym, (None, None))
            last[ym] = (float(p) if p else prev[0], float(t) if t else prev[1])
    yms = sorted(last)[:-1]                                  # drop the current, unfinished month
    out = []
    for a, b in zip(yms, yms[1:]):
        if b < start: continue
        (p0, t0), (p1, t1) = last[a], last[b]
        if t0 and t1: out.append(t1 / t0 - 1)
        elif p0 and p1: out.append(p1 / p0 - 1 + 0.035 / 12)
    return out

def simulate(rets, start, contribs, paths, seed, block=12):
    rng = random.Random(seed); n = len(rets); H = len(contribs); ends = []
    for _ in range(paths):
        w = start; t = 0
        while t < H:
            s = rng.randrange(0, n - block)
            for k in range(block):
                if t >= H: break
                w = w * (1 + rets[s + k]) + contribs[t]; t += 1
        ends.append(w)
    ends.sort()
    return ends

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=float, required=True, help="balance today, all accounts counted toward the goal")
    ap.add_argument("--monthly", type=float, required=True, help="total invested per month now")
    ap.add_argument("--months", type=int, required=True, help="months left until the goal date")
    ap.add_argument("--goal", type=float, default=100000)
    ap.add_argument("--extra", type=float, default=0, help="extra per month from --extra-from onward")
    ap.add_argument("--extra-from", type=int, default=1, help="month number when extra amounts start (1 = now)")
    ap.add_argument("--compare", default="", help="comma-separated extra monthly amounts to compare, e.g. 250,500,1000")
    ap.add_argument("--paths", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--data", default="data/index_history.csv")
    a = ap.parse_args()
    rets = monthly_returns(a.data)
    extras = [a.extra] + [float(x) for x in a.compare.split(",") if x.strip()]
    rows = []
    for e in dict.fromkeys(extras):
        c = [a.monthly + (e if m + 1 >= a.extra_from else 0) for m in range(a.months)]
        ends = simulate(rets, a.start, c, a.paths, a.seed)
        q = lambda x: ends[min(len(ends) - 1, int(x * len(ends)))]
        rows.append(dict(extra_per_month=e, from_month=a.extra_from, chance=sum(1 for w in ends if w >= a.goal) / len(ends),
                         median=q(0.5), bad_case_1_in_10=q(0.10), good_case_1_in_10=q(0.90), paid_in=a.start + sum(c)))
    print(f"Goal ${a.goal:,.0f} in {a.months} months · start ${a.start:,.0f} · ${a.monthly:,.0f}/month · {a.paths:,} simulated futures from {len(rets)} months of S&P 500 history")
    for r in rows:
        lab = "current plan" if r["extra_per_month"] == 0 else f"+${r['extra_per_month']:,.0f}/month from month {r['from_month']}"
        print(f"  {lab:32} chance {r['chance']:4.0%} · median ${r['median']:,.0f} · bad case (1 in 10) ${r['bad_case_1_in_10']:,.0f} · paid in ${r['paid_in']:,.0f}")
    print("JSON " + json.dumps(rows))

if __name__ == "__main__":
    main()
