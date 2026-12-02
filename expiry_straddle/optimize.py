"""Grid search over SL1 x SL2 x entry time x strike offset (81 combos), parallel by expiry day.

Usage: python optimize.py [--start 2021-01-01] [--end 2025-12-31] [--workers N]
Writes opt_results.csv (one row per combo) and opt_daily.csv (combo x day net P&L).
"""
import argparse
import itertools
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, time
from pathlib import Path

import pandas as pd

import backtest as bt

SL_PCT = [50, 75, 100]              # SL = premium * (1 + pct/100)
TIMES = [time(10, 0), time(9, 30), time(9, 45)]
STRIKES = {"ATM": 0, "OTM1": 1, "OTM2": 2}
COMBOS = [dict(sl1=a, sl2=b, time=t, strike=k)
          for a, b, t, k in itertools.product(SL_PCT, SL_PCT, TIMES, STRIKES)]


def day_all_combos(task, combos=COMBOS):
    """Run every combo on one expiry day, sharing that day's option-file cache."""
    d, spot_day, prev_mid = task
    get = bt.opt_loader(d)
    out = []
    for i, c in enumerate(combos):
        row = dict(combo=i, date=d, status="traded", net=0.0, reentry=False, reason="")
        try:
            if spot_day is None:
                raise bt.Skip("no spot data")
            legs, _ = bt.simulate(d, spot_day, get, prev_mid, sl1=1 + c["sl1"] / 100,
                                  sl2=1 + c["sl2"] / 100, t_entry=c["time"], otm=STRIKES[c["strike"]])
            row.update(net=sum(L["pnl"] for L in legs), reentry=any(L["straddle"] == 2 for L in legs))
        except bt.Skip as e:
            r = str(e)
            row.update(status="skipped_filter" if r.startswith("premium") else "skipped_data", reason=r)
        out.append(row)
    return out


def score(g):
    t = g[g.status == "traded"]
    eq = t.net.cumsum()
    dd = (eq - eq.cummax()).min() if len(t) else 0.0
    yr = t.groupby(pd.to_datetime(t.date).dt.year).net.sum()
    return pd.Series(dict(net=t.net.sum(), days=len(t), skip_filter=(g.status == "skipped_filter").sum(),
                          skip_data=(g.status == "skipped_data").sum(), win=(t.net > 0).mean(),
                          avg=t.net.mean(), worst=t.net.min(), max_dd=dd,
                          ret_dd=t.net.sum() / -dd if dd < 0 else float("nan"),
                          worst_year=yr.min(), losing_years=(yr < 0).sum(), reentry=t.reentry.mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    if end >= bt.LOCK_DATE:
        sys.exit("2026 data is locked.")
    t0 = _time.perf_counter()
    tasks = bt.build_tasks(start, end)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for day in ex.map(day_all_combos, tasks, chunksize=2) for r in day]
    print(f"{len(COMBOS)} combos x {len(tasks)} days in {_time.perf_counter() - t0:.1f}s")

    daily = pd.DataFrame(rows)
    daily.to_csv(bt.OUT / "opt_daily.csv", index=False)
    res = daily.groupby("combo").apply(score, include_groups=False)
    res = pd.DataFrame(COMBOS).join(res)
    res["time"] = res.time.map(lambda t: t.strftime("%H:%M"))
    res = res.sort_values("net", ascending=False)
    res.to_csv(bt.OUT / "opt_results.csv", index=False)

    fmt = {"net": "{:,.0f}".format, "avg": "{:,.0f}".format, "worst": "{:,.0f}".format,
           "max_dd": "{:,.0f}".format, "worst_year": "{:,.0f}".format, "win": "{:.1%}".format,
           "reentry": "{:.0%}".format, "ret_dd": "{:.2f}".format}
    cols = ["sl1", "sl2", "time", "strike", "net", "days", "win", "avg", "max_dd", "ret_dd", "worst_year", "losing_years"]
    pd.set_option("display.width", 200)
    print("\nTop 15 by net P&L:\n" + res.head(15)[cols].to_string(index=False, formatters=fmt))
    print("\nBottom 5:\n" + res.tail(5)[cols].to_string(index=False, formatters=fmt))
    print(f"\nProfitable combos: {(res.net > 0).sum()}/{len(res)}")
    for p in ["sl1", "sl2", "time", "strike"]:  # marginal effect: average net across all other params
        print(f"\nAvg net by {p}:\n" + res.groupby(p).net.mean().map("{:,.0f}".format).to_string())
