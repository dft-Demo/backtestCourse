"""Nifty expiry-day re-entry short straddle backtest (1-min data, local parquet).

Rules
  1. Expiry day 10:00: sell ATM CE+PE. Skip if CE+PE < 0.3% of prev day's spot (H+L)/2.
  2. Each leg SL = 1.5x its own premium. First SL -> straddle 2 (ATM) at next 5-min close,
     surviving leg stays on. No premium filter for straddle 2.
  3. Straddle-2 legs SL 1.5x. No third straddle. All open legs exit at 15:15.
Costs: qty 65, slippage 0.2 pt per order, Rs 80 brokerage per leg round trip.

Usage:  python backtest.py [--start 2021-01-01] [--end 2025-12-31] [--day 2024-06-27] [--workers N] [--selftest]
"""
import argparse
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

DATA = Path(r"D:\selfProjects\CLAUDE\fyers_nseExpiredData\data")
OUT = Path(__file__).parent
QTY, SLIP, BROK = 65, 0.2, 80.0
SL_MULT, MIN_PREM_PCT, STEP = 1.5, 0.003, 50
T_ENTRY, T_EXIT = time(10, 0), time(15, 15)
LOCK_DATE = date(2026, 1, 1)  # 2026 data is out-of-sample until the user unlocks it
ALLOW_2026 = False


def _parse(s):  # "2025-10-31 09:15:00+05:30" -> naive IST datetime
    return pd.to_datetime(s.str[:19], format="%Y-%m-%d %H:%M:%S")


def load_spot():
    df = pd.read_csv(DATA / "index" / "NIFTY.csv", usecols=["date", "open", "high", "low", "close"])
    df["date"] = _parse(df["date"])
    return df.set_index("date")


def opt_loader(expiry: date):
    cache = {}

    def get(strike, kind):
        key = (strike, kind)
        if key not in cache:
            f = DATA / "NIFTY" / expiry.isoformat() / f"{strike}_{kind}.parquet"
            if not f.exists():
                cache[key] = None
            else:
                d = pd.read_parquet(f, columns=["date", "open", "high", "low", "close"])
                d["date"] = _parse(d["date"])
                d = d.set_index("date")
                cache[key] = d[d.index.date == expiry]
        return cache[key]
    return get


class Skip(Exception):
    pass


def atm(px):
    return int(round(px / STEP) * STEP)


def simulate(day: date, spot_day: pd.DataFrame, get_opt, prev_mid: float, log=None,
             sl1=SL_MULT, sl2=SL_MULT, t_entry=T_ENTRY, otm=0):
    """Returns (legs, info). Raises Skip(reason) when the day can't/shouldn't be traded."""
    at = lambda t: datetime.combine(day, t)
    t0, tx = at(t_entry), at(T_EXIT)
    legs = []

    def bar(df, ts):
        return df.loc[ts] if ts in df.index else None

    def open_straddle(n, ts, use_close_of_prev):
        # straddle 1: open of 10:00 bar; straddle 2: close of the bar ending at the 5-min boundary
        ref_ts = ts - timedelta(minutes=1) if use_close_of_prev else ts
        field = "close" if use_close_of_prev else "open"
        s = bar(spot_day, ref_ts)
        if s is None:
            raise Skip(f"no spot bar {ref_ts:%H:%M} for straddle {n}")
        k0 = atm(s[field])
        new = []
        for kind in ("CE", "PE"):  # otm=N -> CE N strikes above ATM, PE N strikes below
            k = k0 + otm * STEP if kind == "CE" else k0 - otm * STEP
            df = get_opt(k, kind)
            if df is None:
                raise Skip(f"missing file {k}{kind} for straddle {n}")
            b = bar(df, ref_ts)
            if b is None:
                raise Skip(f"no {k}{kind} bar {ref_ts:%H:%M} for straddle {n}")
            px = float(b[field])
            new.append(dict(straddle=n, kind=kind, strike=k, df=df, entry_t=ts, entry_px=px,
                            sl=round(px * (sl1 if n == 1 else sl2), 2), exit_t=None, exit_px=None, reason=None))
        return new, float(s[field])

    s1, spot0 = open_straddle(1, t0, use_close_of_prev=False)
    prem = s1[0]["entry_px"] + s1[1]["entry_px"]
    need = MIN_PREM_PCT * prev_mid
    info = dict(spot=spot0, prev_mid=prev_mid, premium=prem, min_premium=need)
    if prem < need:
        raise Skip(f"premium {prem:.2f} < {need:.2f}")
    legs += s1

    reentry_t, s2_done = None, False
    t = t0
    while t < tx:
        if t == reentry_t:
            s2, _ = open_straddle(2, t, use_close_of_prev=True)
            legs += s2
            s2_done = True
        for L in legs:
            if L["exit_t"] is not None or t < L["entry_t"]:
                continue
            b = bar(L["df"], t)
            if b is not None and b["high"] >= L["sl"]:
                L.update(exit_t=t, exit_px=max(L["sl"], float(b["open"])), reason="SL")
                if reentry_t is None and not s2_done:
                    nxt = t.replace(second=0) - timedelta(minutes=t.minute % 5) + timedelta(minutes=5)
                    reentry_t = nxt if nxt < tx else "none"  # no room left before 15:15
        t += timedelta(minutes=1)

    for L in legs:  # 15:15 square-off: open of 15:15 bar, else last traded close before it
        if L["exit_t"] is None:
            b = bar(L["df"], tx)
            px = float(b["open"]) if b is not None else float(L["df"].loc[:tx]["close"].iloc[-1])
            L.update(exit_t=tx, exit_px=px, reason="EOD")

    for L in legs:
        L["pnl"] = ((L["entry_px"] - SLIP) - (L["exit_px"] + SLIP)) * QTY - BROK
        L.pop("df")
        if log:
            log(f"  S{L['straddle']} {L['strike']}{L['kind']} sell {L['entry_t']:%H:%M}@{L['entry_px']:.2f} "
                f"SL {L['sl']:.2f} -> {L['reason']} {L['exit_t']:%H:%M}@{L['exit_px']:.2f}  pnl {L['pnl']:.0f}")
    return legs, info


def run_day(task, verbose=False, params=None):
    """One expiry day -> (day_row, trade_rows). Top-level so multiprocessing can pickle it."""
    d, spot_day, prev_mid = task
    row = dict(date=d, status="traded", reason="", gross=0.0, costs=0.0, net=0.0, legs=0, reentry=False)
    trades = []
    try:
        if spot_day is None:
            raise Skip("no spot data for day / prev day")
        if verbose:
            print(d)
        legs, info = simulate(d, spot_day, opt_loader(d), prev_mid, log=print if verbose else None, **(params or {}))
        trades = [dict(date=d, **L) for L in legs]
        costs = len(legs) * (BROK + 2 * SLIP * QTY)
        net = sum(L["pnl"] for L in legs)
        row.update(net=net, costs=costs, gross=net + costs, legs=len(legs),
                   reentry=any(L["straddle"] == 2 for L in legs), premium=info["premium"],
                   min_premium=info["min_premium"])
    except Skip as e:
        reason = str(e)
        row.update(status="skipped_filter" if reason.startswith("premium") else "skipped_data", reason=reason)
        if verbose:
            print(f"{d} SKIP {reason}")
    return row, trades


def build_tasks(start: date, end: date, only_day=None):
    """[(expiry_date, spot_bars_that_day | None, prev_day_mid | None)] for the window."""
    spot = load_spot()
    by_day = {d: g for d, g in spot.groupby(spot.index.date)}
    sdates = sorted(by_day)
    expiries = sorted(date.fromisoformat(p.name) for p in (DATA / "NIFTY").iterdir() if p.is_dir())
    expiries = [d for d in expiries if start <= d <= end and (only_day is None or d == only_day)]
    assert all(d < LOCK_DATE for d in expiries) or ALLOW_2026, "2026 data is locked"
    tasks = []
    for d in expiries:  # parent slices spot per day; workers only read their own option files
        i = sdates.index(d) if d in by_day else 0
        prev = by_day[sdates[i - 1]] if i else None
        tasks.append((d, by_day[d] if i else None,
                      (prev["high"].max() + prev["low"].min()) / 2 if i else None))
    return tasks


def run(start: date, end: date, only_day=None, verbose=False, workers=None, params=None):
    tasks = build_tasks(start, end, only_day)
    if len(tasks) <= 1:
        results = [run_day(t, verbose, params) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(partial(run_day, params=params), tasks, chunksize=4))
    days = [r for r, _ in results]
    trades = [t for _, ts in results for t in ts]
    return pd.DataFrame(trades), pd.DataFrame(days)


def summarize(tr, dy):
    t = dy[dy.status == "traded"].copy()
    eq = t.net.cumsum()
    dd = (eq - eq.cummax()).min()
    print(f"\nExpiry days: {len(dy)} | traded {len(t)} | skipped by filter {(dy.status=='skipped_filter').sum()}"
          f" | skipped data {(dy.status=='skipped_data').sum()}")
    if t.empty:
        return
    print(f"Net P&L Rs {t.net.sum():,.0f} | gross {t.gross.sum():,.0f} | costs {t.costs.sum():,.0f}")
    print(f"Day win rate {(t.net > 0).mean():.1%} | avg day {t.net.mean():,.0f} | avg win {t.net[t.net>0].mean():,.0f}"
          f" | avg loss {t.net[t.net<=0].mean():,.0f} | best {t.net.max():,.0f} | worst {t.net.min():,.0f}")
    print(f"Max drawdown Rs {dd:,.0f} | re-entry days {t.reentry.mean():.1%} | legs SL'd {(tr.reason=='SL').mean():.1%}")
    t["year"] = pd.to_datetime(t.date).dt.year
    y = t.groupby("year").agg(days=("net", "size"), net=("net", "sum"), win=("net", lambda s: (s > 0).mean()),
                              reentry=("reentry", "mean"))
    print("\n" + y.to_string(formatters={"net": "{:,.0f}".format, "win": "{:.1%}".format, "reentry": "{:.1%}".format}))
    bad = dy[dy.status == "skipped_data"]
    if len(bad):
        print("\nData skips:\n" + bad[["date", "reason"]].to_string(index=False))


def selftest():
    d = date(2024, 1, 4)
    idx = pd.date_range(datetime.combine(d, time(9, 15)), datetime.combine(d, time(15, 29)), freq="1min")
    spot = pd.DataFrame({"open": 21010.0, "high": 21010.0, "low": 21010.0, "close": 21010.0}, index=idx)
    spot.loc[spot.index >= datetime.combine(d, time(10, 30)), ["open", "high", "low", "close"]] = 21120.0
    flat = lambda p: pd.DataFrame({"open": p, "high": p, "low": p, "close": p}, index=idx)
    ce = flat(100.0)
    ce.loc[datetime.combine(d, time(10, 37)), "high"] = 160.0  # SL 150 hit at 10:37
    opts = {(21000, "CE"): ce, (21000, "PE"): flat(90.0), (21100, "CE"): flat(80.0), (21100, "PE"): flat(70.0)}
    legs, _ = simulate(d, spot, lambda k, c: opts.get((k, c)), prev_mid=21000)
    by = {(L["straddle"], L["kind"]): L for L in legs}
    assert len(legs) == 4
    assert by[1, "CE"]["reason"] == "SL" and by[1, "CE"]["exit_px"] == 150.0
    assert by[2, "CE"]["entry_t"].time() == time(10, 40) and by[2, "CE"]["strike"] == 21100
    assert by[1, "PE"]["reason"] == "EOD" and by[1, "PE"]["exit_t"].time() == T_EXIT
    assert abs(by[1, "CE"]["pnl"] - ((99.8 - 150.2) * QTY - BROK)) < 1e-6
    try:  # filter: 190 premium < 0.3% of 70000 = 210 -> skip
        simulate(d, spot, lambda k, c: opts.get((k, c)), prev_mid=70000)
        raise AssertionError("filter did not skip")
    except Skip:
        pass
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--day")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--allow-2026", action="store_true")
    ap.add_argument("--workers", type=int, help="processes (default: all cores)")
    ap.add_argument("--sl1", type=int, default=50, help="straddle-1 SL, %% above premium")
    ap.add_argument("--sl2", type=int, default=50, help="straddle-2 SL, %% above premium")
    ap.add_argument("--time", default="10:00", help="straddle-1 entry HH:MM")
    ap.add_argument("--otm", type=int, default=0, help="strikes away from ATM (0 = ATM)")
    ap.add_argument("--out", default="", help="suffix for trades/daily csv, e.g. _2026")
    a = ap.parse_args()
    ALLOW_2026 = a.allow_2026
    if a.selftest:
        selftest()
        sys.exit()
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    if end >= LOCK_DATE and not ALLOW_2026:
        sys.exit("2026 data is locked - pass --allow-2026 only when the user asks.")
    one = date.fromisoformat(a.day) if a.day else None
    t0 = _time.perf_counter()
    params = dict(sl1=1 + a.sl1 / 100, sl2=1 + a.sl2 / 100, t_entry=time.fromisoformat(a.time), otm=a.otm)
    print(f"params: SL1 {a.sl1}% SL2 {a.sl2}% entry {a.time} otm {a.otm} | {start} -> {end}")
    tr, dy = run(start, end, one, verbose=bool(one), workers=a.workers, params=params)
    print(f"ran in {_time.perf_counter() - t0:.1f}s")
    if not one:
        tr.to_csv(OUT / f"trades{a.out}.csv", index=False)
        dy.to_csv(OUT / f"daily{a.out}.csv", index=False)
    summarize(tr, dy)
