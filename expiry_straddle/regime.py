"""India VIX regime study: how winners / losers of a backtest are distributed across VIX levels.

VIX values used (all known before / at entry, no look-ahead):
  vix_entry - India VIX at the entry bar (open of 10:00 bar by default)
  vix_prev  - previous trading day's closing VIX
  vix_chg   - vix_entry / vix_prev - 1 (overnight + first-hour move)

Usage: python regime.py [--daily daily_2021_2026.csv] [--entry 10:00]
Writes regime_days.csv, regime_buckets.csv, regime.png.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import backtest as bt

HERE = Path(__file__).parent
WIN, LOSS, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1f1f1d", "#5c5b57", "#e4e3df"
FIXED_BINS = [0, 12, 14, 16, 18, 22, 100]


def load_vix():
    v = pd.read_csv(bt.DATA / "index" / "INDIAVIX.csv", usecols=["date", "open", "close"])
    v["date"] = bt._parse(v["date"])
    return v.set_index("date")


def bucket_table(df, col):
    g = df.groupby(col, observed=True)
    t = pd.DataFrame(dict(
        days=g.net.size(), win_rate=g.net.apply(lambda s: (s > 0).mean()), total=g.net.sum(), avg=g.net.mean(),
        avg_win=g.net.apply(lambda s: s[s > 0].mean()), avg_loss=g.net.apply(lambda s: s[s <= 0].mean()),
        profit_factor=g.net.apply(lambda s: s[s > 0].sum() / -s[s <= 0].sum() if (s <= 0).any() else np.inf)))
    t["share_of_profit"] = t.total / df.net.sum()
    return t


FMT = {"win_rate": "{:.1%}".format, "total": "{:,.0f}".format, "avg": "{:,.0f}".format,
       "avg_win": "{:,.0f}".format, "avg_loss": "{:,.0f}".format, "profit_factor": "{:.2f}".format,
       "share_of_profit": "{:.0%}".format}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", default="daily_2021_2026.csv")
    ap.add_argument("--entry", default="10:00")
    a = ap.parse_args()

    d = pd.read_csv(HERE / a.daily, parse_dates=["date"])
    d = d[d.status == "traded"].copy()
    vix = load_vix()
    close_by_day = vix.close.groupby(vix.index.date).last()
    days = list(close_by_day.index)
    hh, mm = map(int, a.entry.split(":"))
    ve, vp = [], []
    for dt in d.date:
        ts = dt.replace(hour=hh, minute=mm)
        ve.append(vix.open.get(ts, vix.close.loc[:ts].iloc[-1]))   # entry bar open, else last print before it
        i = days.index(dt.date())
        vp.append(close_by_day.iloc[i - 1])
    d["vix_entry"], d["vix_prev"] = ve, vp
    d["vix_chg"] = d.vix_entry / d.vix_prev - 1
    d["result"] = np.where(d.net > 0, "win", "loss")
    d["year"] = d.date.dt.year
    d["vix_fixed"] = pd.cut(d.vix_entry, FIXED_BINS, right=False,
                            labels=[f"{lo}-{hi}" if hi < 100 else f"{lo}+" for lo, hi in zip(FIXED_BINS, FIXED_BINS[1:])])
    d["vix_quintile"] = pd.qcut(d.vix_entry, 5)
    d["chg_bucket"] = pd.cut(d.vix_chg, [-1, -0.05, -0.02, 0.02, 0.05, 1],
                             labels=["< -5%", "-5% to -2%", "-2% to +2%", "+2% to +5%", "> +5%"])
    d.to_csv(HERE / "regime_days.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"{a.daily}: {len(d)} traded days {d.date.min():%Y-%m-%d} -> {d.date.max():%Y-%m-%d} | net {d.net.sum():,.0f}")
    print("\nVIX at entry, winners vs losers:")
    print(d.groupby("result").vix_entry.describe()[["count", "mean", "25%", "50%", "75%", "min", "max"]].round(2).to_string())
    out = []
    for col, title in [("vix_fixed", "Fixed VIX bands (VIX at entry)"), ("vix_quintile", "VIX quintiles (equal day counts)"),
                       ("chg_bucket", "VIX change: entry vs previous close")]:
        t = bucket_table(d, col)
        print(f"\n{title}:\n" + t.to_string(formatters=FMT))
        out.append(t.assign(view=col).reset_index().rename(columns={col: "bucket"}))
    pd.concat(out).to_csv(HERE / "regime_buckets.csv", index=False)
    print("\nAvg net per day by year x VIX band:")
    print(d.pivot_table(index="year", columns="vix_fixed", values="net", aggfunc="mean", observed=False)
          .map(lambda v: "" if pd.isna(v) else f"{v:,.0f}").to_string())

    # chart: (1) VIX distribution, winners vs losers  (2) avg net per day per VIX band
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bins = np.arange(np.floor(d.vix_entry.min()), np.ceil(d.vix_entry.max()) + 1, 1)
    ax1.hist([d.vix_entry[d.net > 0], d.vix_entry[d.net <= 0]], bins=bins, color=[WIN, LOSS], rwidth=0.9,
             label=[f"Winning days ({(d.net > 0).sum()})", f"Losing days ({(d.net <= 0).sum()})"])
    ax1.set(title="India VIX at entry: winning vs losing days", xlabel="India VIX", ylabel="Expiry days")
    ax1.legend(frameon=False)
    t = bucket_table(d, "vix_fixed")
    x = np.arange(len(t))
    ax2.bar(x, t.avg, color=WIN, width=0.6)
    ax2.axhline(0, color=INK2, lw=0.8)
    for i, (avg, wr) in enumerate(zip(t.avg, t.win_rate)):
        ax2.text(i, avg, f"₹{avg:,.0f}\n{wr:.0%} win", ha="center", va="bottom" if avg >= 0 else "top",
                 fontsize=9, color=INK)
    ax2.set_xticks(x, [f"{b}\n{n} days" for b, n in zip(t.index.astype(str), t.days)])
    ax2.set(title="Average net P&L per day by VIX band", xlabel="India VIX at entry", ylabel="₹ per day")
    ax2.margins(y=0.15)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2)
    fig.suptitle(f"India VIX regimes, {a.daily.replace('.csv', '')}", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(HERE / "regime.png", dpi=130)
    print("\nwrote regime.png, regime_days.csv, regime_buckets.csv")
