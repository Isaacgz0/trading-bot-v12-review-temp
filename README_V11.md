# BTC bot V8 (paper trading only)

V8 is a reliability and honesty release. It answers one question with evidence:
**does this strategy have an edge, or not?** Expect the answer to be "no" or "not proven" most of the time.

## Setup (Windows PowerShell shown; use `set` in cmd.exe)
```
pip install -r requirements.txt
$env:ALPACA_KEY="your PAPER key"
$env:ALPACA_SECRET="your PAPER secret"
```
Turn off sleep/hibernation on the PC, or the bot silently stops (it will notice and log a LOOP GAP when it wakes).

## Running on Windows
1. Install Python 3.10+ from python.org and tick **Add python.exe to PATH**.
2. Put this folder somewhere plain, like `C:\bot`. Avoid Desktop, Documents and OneDrive: sync tools lock files.
3. Double-click `install.bat` once.
4. Save your PAPER keys once. Open PowerShell and run:
   ```
   setx ALPACA_KEY "your paper key"
   setx ALPACA_SECRET "your paper secret"
   ```
   Then close PowerShell. `setx` only affects windows opened afterwards (including double-clicked .bat files).
5. Double-click `preflight.bat`, then `preflight_order_test.bat`, then `research.bat`.
6. Double-click `start_bot.bat` (or `start_bot_explore.bat` for a plumbing test). **Leave that window open.**
7. `report.bat` shows the report. `stop_bot.bat` halts and sells; `resume_bot.bat` lets it trade again.

Windows settings that matter for a week-long run:
- Settings > System > Power > Screen and sleep: set sleep to **Never** when plugged in.
- Laptop: Control Panel > Power Options > "Choose what closing the lid does" > **Do nothing** (plugged in).
- Windows Update restarts can kill the bot overnight. Set Active hours or pause updates. The bot recovers its state on restart but is not trading while down.
- Keep the clock synced (Settings > Time & language > Sync now).
- Do not keep `trades.csv` or `predictions.csv` open in Excel. Copy them first. The bot tolerates a locked file (it retries and loses nothing), but copying is safer.
- Only one bot per folder: a second copy is refused.
- If SmartScreen warns about a downloaded .bat, choose More info > Run anyway, or run the commands in PowerShell instead.

## Running as a service on Arch Linux (systemd)
1. Copy this folder to the server, then: `sudo bash setup_service_arch.sh` (creates the `tradingbot` user, `/opt/trading_bot`, a virtualenv, `/etc/trading_bot.env` and the unit; starts nothing).
2. `sudo nano /etc/trading_bot.env` and put in your PAPER keys (`ALPACA_KEY=...`, `ALPACA_SECRET=...`, no quotes).
3. `sudo -u tradingbot bash -c 'set -a; . /etc/trading_bot.env; set +a; cd /opt/trading_bot && ./venv/bin/python preflight_v8.py --order-test'`
4. `sudo -u tradingbot /opt/trading_bot/venv/bin/python /opt/trading_bot/research_v8.py --dir /opt/trading_bot`
5. `sudo systemctl enable --now trading_bot` (starts now and at every boot)

| Task | Command |
|---|---|
| Status / live log | `systemctl status trading_bot` / `journalctl -u trading_bot -f` |
| Stop / start | `sudo systemctl stop trading_bot` / `sudo systemctl start trading_bot` |
| Halt + sell, bot stays up | `sudo touch /opt/trading_bot/STOP` (resume: `sudo rm /opt/trading_bot/STOP`) |
| Report | `sudo -u tradingbot /opt/trading_bot/venv/bin/python /opt/trading_bot/report_v8.py --dir /opt/trading_bot` |
| Explore mode | add `--explore` to the `ExecStart=` line, `sudo systemctl daemon-reload`, restart |

The edge report expires after 14 days; re-run step 4 when it does. Never run the bot on two machines against the same Alpaca account.

## Order of operations
1. `python -m unittest test_v8 test_bot_v8 test_research_v8 test_alpaca_adapter test_preflight` (about 25 s, 94 tests, all pass)
2. `python preflight_v8.py` read-only checks of keys, BTC/USD, market data, folder
3. `python preflight_v8.py --order-test` buys and sells ~$20 on the PAPER account through the same code the bot uses, and reports what a round trip really cost. **Do this before anything else.**
4. `python research_v8.py` downloads 730 days of hourly BTC/USD, runs walk-forward validation, writes `edge_report.json`
5. `python bot_v8.py` (add `--explore` only for plumbing tests, see below)
6. `python report_v8.py` any time. The bot also writes `daily_reports/<date>.txt` each UTC day change.

## Will it trade?
Only if `edge_report.json` says `EDGE_LIKELY`, is under 14 days old, comes from real data, and matches the
current model config. Otherwise it still runs, reconciles with the broker and logs every prediction
(forward evidence keeps accumulating), but places no orders.

`python bot_v8.py --explore` trades on paper without a validated edge, to watch orders flow for a few days.
Those trades are tagged `explore` and are NOT evidence of an edge.

## Operator commands (create an empty file in the bot folder)
| File | Effect |
|---|---|
| `STOP` | Block entries, cancel entry orders, flatten when safe. Deleting it clears only this halt. |
| `RESET_HALT` | Clears a max-drawdown halt (those never clear themselves). |
| `ADOPT_POSITION` | Make the ledger accept a position the broker holds that the bot did not open. |

## Halts
`kill_switch` (STOP file), `max_total_drawdown` (manual reset), `daily_loss` (clears next UTC day),
`repeated_errors` (flattens, then clears when the API responds again).

## Verdicts
- `EDGE_LIKELY`: positive after costs in a final period nobody tuned on, still positive at 1.5x costs, beats
  entering with no model, consistent across periods, t-stat >= 2 AND a 95% bootstrap interval above zero.
- `INCONCLUSIVE`: not enough evidence either way. `NO_EDGE`: probably does not work.
- The final period is a one-shot exam. After 3 looks at (nearly) the same period, EDGE_LIKELY is downgraded.

## What the bot does (and no longer does)
Enter on a validated signal, hold exactly 3 hours (the horizon the model was validated on), exit. A $5
disaster stop and a 4 h cooldown after it are the only extras. The trailing stop, take-profit and model-exit
rules from earlier versions were removed because nothing validated them.

## Known limits
- Backtests assume a fixed 3-hour hold and fills at the bar close plus estimated costs (0.25% fee + 0.05% slippage per side). Compare with the cost the order test measures.
- The Alpaca adapter was verified against the real alpaca-py classes and error types, not against live servers. Step 3 closes that gap.
- Alpaca may take crypto fees out of the BTC you receive, leaving the position slightly smaller than the fill. The bot never sells more than the broker holds, and lets its ledger follow the broker for gaps under 1% (it logs a warning when it does). Larger gaps are treated as a position mismatch.
- 25% of 730 days is a modest final test. INCONCLUSIVE is a normal and honest outcome.
- No live-trading switch exists, on purpose.
