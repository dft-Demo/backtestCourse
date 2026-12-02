"""Meta-labeling for the expiry ATM straddle (SL1 50%, SL2 50%), rolling 1-year train -> next-year test.

Primary rule : sell ATM straddle at entry time T (09:30 / 09:45 / 10:00) if premium filter passes.
Meta label   : 1 if that day's trade (incl. re-entry, slippage, brokerage) ends with net > 0, else 0.
Features     : all taken from the bar BEFORE entry (fill is at the entry bar's open)
  nifty_prev_ret - previous day's Nifty close-to-close return
  ce_ret_open    - ATM CE close at T-1min / CE open at 09:15 - 1
  pe_ret_open    - ATM PE close at T-1min / PE open at 09:15 - 1
  entry_min      - minutes after 09:15 (15 / 30 / 45)
Policy       : per test day, take the entry time with highest P(win) if P >= THRESH, else skip the day.

Usage: python ml_meta.py [--build] [--workers N]    (--build forces dataset rebuild)
Stage outputs: ml_dataset.csv, ml_folds.csv, ml_oos.csv, ml_runs.jsonl (trial log)
"""
import argparse
import subprocess
import sys
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import backtest as bt

warnings.filterwarnings("ignore")
from ml_data import FEATURES, FIRST, LAST, SL, TIMES
THRESH = 0.5   # ponytail: fixed, not tuned (tuning it on test years would leak)
SEED = 7


# ---------- stage 3: models ----------
CANDIDATES = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)),
    "rf_shallow": lambda: RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=15,
                                                 max_features=2, random_state=SEED, n_jobs=1),
    "gbm_shallow": lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=80, learning_rate=0.05,
                                                          min_samples_leaf=15, random_state=SEED),
}


def cv_auc(name, tr, k=5):
    """Time-ordered blocked CV inside the training year; folds split by DAY (purges same-day overlap)."""
    days = np.array(sorted(tr.date.unique()))
    blocks = np.array_split(days, k)
    aucs = []
    for i in range(1, k):                        # expanding: train on blocks < i, validate on block i
        fit_d, val_d = np.concatenate(blocks[:i]), blocks[i]
        if len(fit_d) < 10:
            continue
        a, b = tr[tr.date.isin(fit_d)], tr[tr.date.isin(val_d)]
        if a.label.nunique() < 2 or b.label.nunique() < 2:
            continue
        m = CANDIDATES[name]()
        fit(m, a)
        aucs.append(roc_auc_score(b.label, m.predict_proba(b[FEATURES])[:, 1], sample_weight=b.w))
    return np.mean(aucs) if aucs else 0.5


def fit(m, df):
    step = m.steps[-1][0] + "__sample_weight" if hasattr(m, "steps") else "sample_weight"
    m.fit(df[FEATURES], df.label, **{step: df.w})
    return m


def policy(test):
    """Per day: best-probability entry time if p >= THRESH, else skip."""
    best = test.loc[test.groupby("date").p.idxmax()]
    return best[best.p >= THRESH]


def max_dd(x):
    eq = np.cumsum(x)
    return float((eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]).min()) if len(x) else 0.0


def psr(x, sr_bench=0.0):
    """Probabilistic Sharpe Ratio (per-trade Sharpe vs benchmark), AFML/Bailey-LdP."""
    x = np.asarray(x)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return np.nan
    sr = x.mean() / x.std(ddof=1)
    g3, g4 = pd.Series(x).skew(), pd.Series(x).kurt() + 3
    return float(norm.cdf((sr - sr_bench) * np.sqrt(len(x) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    path = bt.OUT / "ml_dataset.csv"
    if a.build or not path.exists():
        # run the builder as its own process: on Windows, pool workers re-import __main__,
        # and this file's sklearn/scipy imports are too heavy to load 20 times
        cmd = [sys.executable, str(bt.OUT / "ml_data.py")] + (["--workers", str(a.workers)] if a.workers else [])
        subprocess.run(cmd, check=True)
    df = pd.read_csv(path, parse_dates=["date"])
    assert df.year.max() <= LAST, "2026 must not be in the ML dataset"

    print(f"\n=== Stage 1: dataset ===\n{len(df)} meta events on {df.date.nunique()} expiry days {FIRST}-{LAST}")
    print(df.groupby(["year", "entry"]).agg(n=("label", "size"), win=("label", "mean"), net=("net", "sum"))
          .unstack("entry").to_string(float_format=lambda v: f"{v:,.2f}" if abs(v) < 1 else f"{v:,.0f}"))

    print("\n=== Stage 2: feature IC (Spearman vs trade net P&L, per year) ===")
    ic = pd.DataFrame({f: df.groupby("year").apply(lambda g: spearmanr(g[f], g.net)[0]) for f in FEATURES})
    print(ic.round(3).to_string())
    print("mean IC   " + "  ".join(f"{f}={ic[f].mean():+.3f}" for f in FEATURES))
    print("IC IR     " + "  ".join(f"{f}={ic[f].mean() / ic[f].std():+.2f}" for f in FEATURES))

    print("\n=== Stage 3: rolling meta-model (train year N -> test N+1) ===")
    folds, oos = [], []
    runs = open(bt.OUT / "ml_runs.jsonl", "a")
    for y in range(FIRST, LAST):
        tr, te = df[df.year == y], df[df.year == y + 1].copy()
        scores = {n: cv_auc(n, tr) for n in CANDIDATES}
        best = max(scores, key=scores.get)
        m = fit(CANDIDATES[best](), tr)
        te["p"] = m.predict_proba(te[FEATURES])[:, 1]
        pred = (te.p >= THRESH).astype(int)
        taken = policy(te)
        oos.append(taken.assign(model=best))
        base = te[te.entry == "10:00"]
        row = dict(train=y, test=y + 1, model=best, **{f"cv_auc_{n}": round(s, 3) for n, s in scores.items()},
                   test_auc=roc_auc_score(te.label, te.p, sample_weight=te.w),
                   test_logloss=log_loss(te.label, te.p, sample_weight=te.w),
                   precision=precision_score(te.label, pred, zero_division=0),
                   recall=recall_score(te.label, pred, zero_division=0),
                   f1=f1_score(te.label, pred, zero_division=0), base_rate=te.label.mean(),
                   days_taken=len(taken), days_avail=te.date.nunique(), meta_net=taken.net.sum(),
                   meta_win=taken.label.mean() if len(taken) else np.nan,
                   base_1000_net=base.net.sum(), base_1000_win=base.label.mean())
        folds.append(row)
        runs.write(json.dumps({**row, "features": FEATURES, "thresh": THRESH, "sl": SL}, default=str) + "\n")
    runs.close()
    f = pd.DataFrame(folds)
    f.to_csv(bt.OUT / "ml_folds.csv", index=False)
    pd.set_option("display.width", 250)
    print(f.to_string(index=False, float_format=lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}"))

    print("\n=== Stage 4: out-of-sample 2022-2025 ===")
    o = pd.concat(oos)
    o.to_csv(bt.OUT / "ml_oos.csv", index=False)
    test_years = df[df.year > FIRST]
    comp = {"ML meta-filter (best time, p>=0.5)": o.net.values}
    for t in [e.strftime("%H:%M") for e in TIMES]:
        comp[f"always {t}"] = test_years[test_years.entry == t].sort_values("date").net.values
    rows = [dict(strategy=k, days=len(v), net=v.sum(), avg=v.mean(), win=(v > 0).mean(), max_dd=max_dd(v),
                 psr=psr(v)) for k, v in comp.items()]
    print(pd.DataFrame(rows).to_string(index=False, formatters={"net": "{:,.0f}".format, "avg": "{:,.0f}".format,
                                                                "win": "{:.1%}".format, "max_dd": "{:,.0f}".format,
                                                                "psr": "{:.2f}".format}))
    print("\nEntry times chosen by ML: " + o.entry.value_counts().to_dict().__str__())
    n_trials = sum(1 for _ in open(bt.OUT / "ml_runs.jsonl"))
    print(f"Trials logged so far (folds x runs): {n_trials}")
