"""QuantStats tear sheet from daily.csv. Returns = day net P&L / CAPITAL, zero on non-expiry trading days."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path.home() / ".claude/skills/fyers-trading/scripts"))
from quantstats_report import html_report, key_metrics  # noqa: E402

CAPITAL = 200_000  # ponytail: rough margin for 1 naked Nifty straddle lot; change if your margin differs
HERE = Path(__file__).parent

dy = pd.read_csv(HERE / "daily.csv", parse_dates=["date"])
pnl = dy.set_index("date")["net"]
# every NSE trading day in the window, so annualization sees a real daily calendar
days = pd.bdate_range(dy.date.min(), dy.date.max())
r = (pnl.reindex(days).fillna(0.0) / CAPITAL).rename("strategy")
r.index = r.index.tz_localize("Asia/Kolkata")

print(f"capital assumed Rs {CAPITAL:,}")
for k, v in key_metrics(r).items():
    print(f"{k:>20}: {v:.4f}")
print(html_report(r, output=str(HERE / "report.html"), title=f"Nifty expiry re-entry straddle {dy.date.min():%Y-%m-%d} to {dy.date.max():%Y-%m-%d}"))
