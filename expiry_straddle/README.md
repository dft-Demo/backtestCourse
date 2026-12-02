# Nifty expiry-day re-entry short straddle

Data: `D:\selfProjects\CLAUDE\fyers_nseExpiredData\data` (1-min option parquet + `index/NIFTY.csv`). Window 2021-01-01 → 2025-12-31; 2026 is locked (`--allow-2026` to unlock).

## Rules
1. Expiry day 10:00 sell ATM CE+PE. Skip if CE+PE < 0.3% × prev day spot (H+L)/2.
2. Each leg SL 1.5× its own premium. First SL → straddle 2 (ATM) at the next 5-min close; other leg stays.
3. Straddle-2 legs SL 1.5×. No third straddle. All open legs exit 15:15.
Qty 65, slippage 0.2 pt/order, ₹80 brokerage per leg round trip.

## Fill assumptions
- S1 entry = open of 10:00 bar. S2 entry = close of the bar ending at the 5-min boundary after the SL bar (SL 10:37 → 10:40; SL 10:40 → 10:45).
- SL on 1-min high; fill at SL price, or bar open if it gapped through.
- 15:15 exit = open of 15:15 bar (last close if no bar).
- Day with missing strike file/bar → skipped, listed in output.

## Run
```powershell
python backtest.py --selftest
python backtest.py                 # full run -> trades.csv, daily.csv
python backtest.py --day 2024-06-27  # one day, leg-by-leg log
python report.py                   # report.html (QuantStats, Rs 2L capital assumed)
```
See `flow.mmd` for the logic diagram.
