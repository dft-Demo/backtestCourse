"""Rolling walk-forward: optimise on year N (27 ATM combos: SL1 x SL2 x time), trade the winner in year N+1.

Usage: python walkforward.py [--first 2021] [--last 2025] [--workers N]
Variants: window rolling (1 prior year) | anchored (all prior years) x pick by net | cluster (neighbourhood avg).
Writes wf_daily.csv, wf_folds_<variant>.csv, wf_oos_<variant>.csv, wf_summary.csv.
"""
import argparse
import itertools
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, time
from functools import partial

import pandas as pd

import backtest as bt
from optimize import SL_PCT, TIMES, day_all_combos

COMBOS = [dict(sl1=a, sl2=b, time=t, strike="ATM") for a, b, t in itertools.product(SL_PCT, SL_PCT, TIMES)]
BASE = next(i for i, c in enumerate(COMBOS) if c["sl1"] == 50 and c["sl2"] == 50 and c["time"] == time(10, 0))
name = lambda i: f"{COMBOS[i]['sl1']}/{COMBOS[i]['sl2']} @ {COMBOS[i]['time']:%H:%M}"


def max_dd(x):
    eq = x.cumsum()
    return (eq - eq.cummax()).min()


# time axis in clock order for neighbour lookups
T_ORDER = sorted(TIMES)


def cluster_scores(train):
    """Each combo's train net averaged with combos one step away on SL1, SL2 or time."""
    idx = {(c["sl1"], c["sl2"], c["time"]): i for i, c in enumerate(COMBOS)}
    axes = [SL_PCT, SL_PCT, T_ORDER]
    out = {}
    for i, c in enumerate(COMBOS):
        k = [axes[0].index(c["sl1"]), axes[1].index(c["sl2"]), axes[2].index(c["time"])]
        vals = [train[i]]
        for dim in range(3):
            for step in (-1, 1):
                n = list(k)
                n[dim] += step
                if 0 <= n[dim] < 3:
                    vals.append(train[idx[(axes[0][n[0]], axes[1][n[1]], axes[2][n[2]])]])
        out[i] = sum(vals) / len(vals)
    return pd.Series(out)


def walk(yearly, traded, first, last, select, window):
    """select: 'net' (best train net) | 'cluster' (best neighbourhood avg). window: 'rolling' (1y) | 'anchored'."""
    folds, oos = [], []
    for y in range(first, last):
        tr_years = [y] if window == "rolling" else list(range(first, y + 1))
        train = yearly[tr_years].sum(axis=1) / len(tr_years)   # per-year average
        test = yearly[y + 1]
        pick = (train if select == "net" else cluster_scores(train)).idxmax()
        days = traded[(traded.combo == pick) & (traded.year == y + 1)]
        oos.append(days)
        folds.append(dict(train=f"{tr_years[0]}-{y}" if len(tr_years) > 1 else str(y), test=y + 1,
                          picked=name(pick), train_net_per_yr=train[pick], test_net=test[pick],
                          test_rank=f"{int(test.rank(ascending=False)[pick])}/{len(COMBOS)}",
                          test_median=test.median(), baseline_test=test[BASE],
                          test_win=(days.net > 0).mean(), test_dd=max_dd(days.net)))
    return pd.DataFrame(folds), pd.concat(oos)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=2021)
    ap.add_argument("--last", type=int, default=2025)
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    if a.last >= bt.LOCK_DATE.year:
        sys.exit("2026 data is locked.")

    t0 = _time.perf_counter()
    tasks = bt.build_tasks(date(a.first, 1, 1), date(a.last, 12, 31))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for day in ex.map(partial(day_all_combos, combos=COMBOS), tasks, chunksize=2) for r in day]
    print(f"{len(COMBOS)} combos x {len(tasks)} days in {_time.perf_counter() - t0:.1f}s")

    d = pd.DataFrame(rows)
    d["year"] = pd.to_datetime(d.date).dt.year
    d.to_csv(bt.OUT / "wf_daily.csv", index=False)
    traded = d[d.status == "traded"]
    yearly = traded.pivot_table(index="combo", columns="year", values="net", aggfunc="sum").fillna(0)

    variants = [(sel, win) for win in ("rolling", "anchored") for sel in ("net", "cluster")]
    pd.set_option("display.width", 220)
    money = "{:,.0f}".format
    summary = []
    for sel, win in variants:
        f, o = walk(yearly, traded, a.first, a.last, sel, win)
        tag = f"{win}_{sel}"
        f.to_csv(bt.OUT / f"wf_folds_{tag}.csv", index=False)
        o.to_csv(bt.OUT / f"wf_oos_{tag}.csv", index=False)
        print(f"\n=== {win} window, pick by {sel} ===")
        print(f.to_string(index=False, formatters={"train_net_per_yr": money, "test_net": money,
                                                    "test_median": money, "baseline_test": money,
                                                    "test_dd": money, "test_win": "{:.1%}".format}))
        summary.append(dict(variant=f"{win} / {sel}", oos_net=o.net.sum(), max_dd=max_dd(o.net),
                            win=(o.net > 0).mean(), losing_years=int((f.test_net < 0).sum()),
                            worst_year=f.test_net.min(), wfe=f.test_net.mean() / f.train_net_per_yr.mean(),
                            picks=", ".join(f.picked)))
    yrs = traded.year > a.first
    base = traded[(traded.combo == BASE) & yrs].net
    by_combo = yearly.loc[:, a.first + 1:]
    summary.append(dict(variant="fixed 50/50 @ 10:00", oos_net=base.sum(), max_dd=max_dd(base),
                        win=(base > 0).mean(), losing_years=int((by_combo.loc[BASE] < 0).sum()),
                        worst_year=by_combo.loc[BASE].min(), wfe=float("nan"), picks="-"))
    summary.append(dict(variant="median of 27 combos", oos_net=by_combo.sum(axis=1).median(), max_dd=float("nan"),
                        win=float("nan"), losing_years=float("nan"), worst_year=float("nan"), wfe=float("nan"), picks="-"))
    sm = pd.DataFrame(summary)
    sm.to_csv(bt.OUT / "wf_summary.csv", index=False)
    print(f"\n=== Out-of-sample {a.first + 1}-{a.last} comparison ===")
    print(sm.to_string(index=False, formatters={"oos_net": money, "max_dd": money, "worst_year": money,
                                                 "win": "{:.1%}".format, "wfe": "{:.0%}".format}))
