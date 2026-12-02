"""Parameter heatmaps from opt_results.csv -> heatmap.html (+ text summary).

Views:
  net        - raw net P&L per combo
  cluster    - neighbourhood average: combo + every combo one step away on ONE parameter.
               A high cluster score means the area around it is profitable, not just one cell.
  ret_dd     - net / |max drawdown|
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
AXES = {"sl1": [50, 75, 100], "sl2": [50, 75, 100], "time": ["09:30", "09:45", "10:00"],
        "strike": ["ATM", "OTM1", "OTM2"]}

r = pd.read_csv(HERE / "opt_results.csv")
pos = {k: {v: i for i, v in enumerate(vals)} for k, vals in AXES.items()}
key = lambda row: tuple(pos[k][row[k]] for k in AXES)
net = {key(row): row.net for _, row in r.iterrows()}


def cluster(k):
    vals = [net[k]]
    for d in range(4):
        for step in (-1, 1):
            n = list(k)
            n[d] += step
            if 0 <= n[d] < 3:
                vals.append(net[tuple(n)])
    return sum(vals) / len(vals)


r["cluster"] = [cluster(key(row)) for _, row in r.iterrows()]
r.to_csv(HERE / "opt_results.csv", index=False)

cols = ["sl1", "sl2", "time", "strike", "net", "cluster", "ret_dd", "max_dd", "win", "days", "worst_year"]
print("Top 10 by cluster score (neighbourhood average):")
print(r.sort_values("cluster", ascending=False).head(10)[cols].to_string(
    index=False, formatters={"net": "{:,.0f}".format, "cluster": "{:,.0f}".format, "max_dd": "{:,.0f}".format,
                             "worst_year": "{:,.0f}".format, "win": "{:.1%}".format, "ret_dd": "{:.2f}".format}))
share = r.groupby(["strike", "time"]).net.sum() / r.net.sum()
print("\nShare of total profit by strike x time:\n" + share.unstack().map("{:.0%}".format).to_string())

data = r[cols].to_dict("records")
html = (HERE / "heatmap_template.html").read_text(encoding="utf-8")
(HERE / "heatmap.html").write_text(html.replace("/*DATA*/[]", json.dumps(data)), encoding="utf-8")
print("\nwrote heatmap.html")
