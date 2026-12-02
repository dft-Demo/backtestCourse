"""Meta-label dataset builder (light imports only, so worker processes stay small).
See ml_meta.py for the full description."""
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

import backtest as bt

FIRST, LAST = 2021, 2025
TIMES = [time(9, 30), time(9, 45), time(10, 0)]
SL = 1.5
FEATURES = ["nifty_prev_ret", "ce_ret_open", "pe_ret_open", "entry_min"]


# ---------- stage 1: dataset ----------
def day_samples(task):
    d, spot_day, prev_mid, prev_ret = task
    out = []
    if spot_day is None:
        return out
    get = bt.opt_loader(d)
    for t in TIMES:
        try:
            legs, info = bt.simulate(d, spot_day, get, prev_mid, sl1=SL, sl2=SL, t_entry=t)
        except bt.Skip:
            continue  # primary signal didn't fire (filter / data) -> not a meta event
        k = legs[0]["strike"]
        sig = datetime.combine(d, t) - timedelta(minutes=1)   # feature bar = bar before the fill bar
        feat = {}
        for kind in ("CE", "PE"):
            o = get(k, kind)
            first = o.iloc[0]["open"]
            feat[kind] = o.loc[:sig]["close"].iloc[-1] / first - 1 if first > 0 else np.nan
        out.append(dict(date=d, entry=t.strftime("%H:%M"), strike=k, nifty_prev_ret=prev_ret,
                        ce_ret_open=feat["CE"], pe_ret_open=feat["PE"], entry_min=(t.hour - 9) * 60 + t.minute - 15,
                        net=sum(L["pnl"] for L in legs), label=int(sum(L["pnl"] for L in legs) > 0)))
    return out


def build(workers):
    tasks = bt.build_tasks(date(FIRST, 1, 1), date(LAST, 12, 31))
    spot = bt.load_spot()
    closes = spot.close.groupby(spot.index.date).last()
    ret = closes.pct_change().shift(1)          # yesterday's return, known before today's open
    tasks = [(d, s, m, ret.get(d, np.nan)) for d, s, m in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for day in ex.map(day_samples, tasks, chunksize=2) for r in day]
    df = pd.DataFrame(rows).dropna(subset=FEATURES)
    df["year"] = pd.to_datetime(df.date).dt.year
    # AFML uniqueness: the 1-3 samples of a day overlap in time, so each gets 1/n of that day's weight
    df["w"] = 1 / df.groupby("date").date.transform("size")
    return df




if __name__ == "__main__":
    import argparse
    import time as _t
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    t0 = _t.perf_counter()
    df = build(a.workers)
    df.to_csv(bt.OUT / "ml_dataset.csv", index=False)
    print(f"built ml_dataset.csv: {len(df)} rows in {_t.perf_counter() - t0:.1f}s")
