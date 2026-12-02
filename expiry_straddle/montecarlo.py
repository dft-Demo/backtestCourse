"""Monte Carlo on daily net P&L of one combo (default ATM, 09:30, SL1 100, SL2 50), 2021-2025.

Two methods, N paths each:
  shuffle   - same days, random order. Total P&L is fixed; shows how bad the drawdown/streaks could have been.
  bootstrap - draw days with replacement. Varies total P&L too; shows the range of outcomes.
Reads wf_daily.csv (run walkforward.py first). Writes mc_summary.csv and montecarlo.png.

Usage: python montecarlo.py [--sl1 100] [--sl2 50] [--time 09:30] [--n 10000] [--capital 200000]
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
BLUE = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
INK, INK2 = "#1f1f1d", "#5c5b57"


def stats(paths, capital):
    eq = paths.cumsum(axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((len(eq), 1)), eq], axis=1), axis=1)[:, 1:]
    dd = (eq - peak).min(axis=1)
    loss = paths <= 0
    streak = np.zeros(len(paths), dtype=int)  # longest run of losing days per path
    run = np.zeros(len(paths), dtype=int)
    for j in range(paths.shape[1]):
        run = np.where(loss[:, j], run + 1, 0)
        streak = np.maximum(streak, run)
    return pd.DataFrame(dict(total=eq[:, -1], max_dd=dd, max_dd_pct=dd / capital, streak=streak)), eq


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sl1", type=int, default=100)
    ap.add_argument("--sl2", type=int, default=50)
    ap.add_argument("--time", default="09:30")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--capital", type=float, default=200_000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from walkforward import COMBOS  # combo index -> params, same order walkforward.py wrote
    combo = next(i for i, c in enumerate(COMBOS)
                 if c["sl1"] == a.sl1 and c["sl2"] == a.sl2 and c["time"].strftime("%H:%M") == a.time)
    d = pd.read_csv(HERE / "wf_daily.csv")
    pnl = d[(d.combo == combo) & (d.status == "traded")].sort_values("date").net.to_numpy()
    n_days = len(pnl)
    rng = np.random.default_rng(a.seed)

    actual, actual_eq = stats(pnl[None, :], a.capital)
    shuf, _ = stats(np.array([rng.permutation(pnl) for _ in range(a.n)]), a.capital)
    boot, boot_eq = stats(rng.choice(pnl, size=(a.n, n_days), replace=True), a.capital)

    label = f"ATM {a.time} SL1 {a.sl1}% SL2 {a.sl2}%"
    print(f"{label} | {n_days} traded expiry days 2021-2025 | {a.n:,} paths/method | capital Rs {a.capital:,.0f}")
    print(f"Actual: net {actual.total[0]:,.0f} | max DD {actual.max_dd[0]:,.0f} ({actual.max_dd_pct[0]:.1%}) "
          f"| longest losing streak {actual.streak[0]} days")

    q = [0.05, 0.25, 0.50, 0.75, 0.95]
    rows = []
    for name, s in [("shuffle", shuf), ("bootstrap", boot)]:
        for col in ["total", "max_dd", "streak"]:
            rows.append(dict(method=name, metric=col, **{f"p{int(x*100)}": s[col].quantile(x) for x in q}))
    tab = pd.DataFrame(rows)
    tab.to_csv(HERE / "mc_summary.csv", index=False)
    print("\nPercentiles (p5 = bad tail for total; for max_dd p5 = deepest):")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:,.0f}"))

    print("\nProbabilities:")
    print(f"  bootstrap: 5y total < 0           {(boot.total < 0).mean():.2%}")
    for lvl in (0.10, 0.20, 0.30):
        print(f"  max DD worse than {lvl:.0%} of capital: shuffle {(shuf.max_dd_pct < -lvl).mean():.1%} | "
              f"bootstrap {(boot.max_dd_pct < -lvl).mean():.1%}")
    print(f"  shuffle: actual DD rank -> {(shuf.max_dd < actual.max_dd[0]).mean():.0%} of paths had a deeper DD")

    # chart: bootstrap equity fan + drawdown histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1.5, 1]))
    x = np.arange(1, n_days + 1)
    bands = np.percentile(boot_eq, [5, 25, 50, 75, 95], axis=0) / 1e5
    ax1.fill_between(x, bands[0], bands[4], color=BLUE[0], lw=0, label="5–95% of paths")
    ax1.fill_between(x, bands[1], bands[3], color=BLUE[1], lw=0, label="25–75%")
    ax1.plot(x, bands[2], color=BLUE[3], lw=2, label="Median path")
    ax1.plot(x, actual_eq[0] / 1e5, color=INK, lw=2, label="Actual 2021–2025")
    ax1.axhline(0, color=INK2, lw=0.8)
    ax1.set(title="Bootstrapped equity (₹ lakh)", xlabel="Expiry day #")
    ax1.legend(frameon=False, loc="upper left")
    ax2.hist(shuf.max_dd / 1e3, bins=50, color=BLUE[2], edgecolor="white", linewidth=0.5)
    ax2.axvline(actual.max_dd[0] / 1e3, color=INK, lw=2)
    ax2.text(actual.max_dd[0] / 1e3, ax2.get_ylim()[1] * 0.95, " actual", color=INK, va="top")
    ax2.set(title="Max drawdown, same days in random order", xlabel="Max drawdown (₹ thousand)",
            ylabel="Paths")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        ax.tick_params(colors=INK2)
    fig.suptitle(f"Monte Carlo, {label}", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(HERE / "montecarlo.png", dpi=130)
    print("\nwrote montecarlo.png, mc_summary.csv")
