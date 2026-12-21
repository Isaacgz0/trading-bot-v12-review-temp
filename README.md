# BTC/USD research bot V12

V12 is a separate paper-only research and execution release built from the uploaded V11 source snapshot. V11 remains on the \`v12-source\` branch. All V12 work is isolated on \`v12-development\`.

## Safety

- The Alpaca adapter is constructed with \`paper=True\`. There is no live-trading mode.
- Do not add API keys, secrets, account identifiers, or \`.env\` files to Git.
- V12 does not place orders during research. \`preflight_v12.py\` is read-only unless the explicit \`--order-test\` option is used; that test is paper-only and can leave a paper position open if the broker becomes unavailable.
- The current historical dataset is **not an untouched final holdout**. V11 already examined overlapping historical prices. V12 deliberately downgrades any apparent \`EDGE_LIKELY\` result whose final period begins on or before 2026-12-20 UTC. A fresh final period must begin entirely after that cutoff.

## V12 research changes

- Walk-forward folds purge the full four-bar label horizon before each test block.
- Development and selection partitions are purged where their forward label windows reach the next partition.
- Trade simulation allows the next signal at \`t+3\` to enter at the same \`t+4\` open where the prior fixed-horizon trade exits.
- Confidence intervals use non-circular calendar-time moving blocks, retaining hours with no trades.
- The model/config hash is versioned so an older V11 report cannot validate a V12 configuration.
- The final holdout is one-look only. Prior \`research_history.json\` is read as contamination evidence; V12 writes its own \`research_history_v12.json\`.

## Install

Python 3.12 is the CI target. On Arch Linux, use a virtual environment rather than installing project packages into the system Python.

\`\`\`bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
\`\`\`

On Windows PowerShell:

\`\`\`powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
\`\`\`

## Run tests

\`\`\`bash
python -m compileall -q .
python -m unittest discover -v
\`\`\`

GitHub Actions runs the same compile and unit-test commands on pushes to \`v12-development\`.

## Run V12 research

Historical crypto data is public and does not require Alpaca trading credentials:

\`\`\`bash
python research_v12.py --days 730 --dir ./v12_data
\`\`\`

Or use a CSV with timestamp, open, high, low, close, and volume columns:

\`\`\`bash
python research_v12.py --csv bars.csv --dir ./v12_data
\`\`\`

Synthetic controls are for tests and demonstrations only. They cannot unlock the bot:

\`\`\`bash
python research_v12.py --synthetic edge
python research_v12.py --synthetic noedge
\`\`\`

The report is written to \`edge_report_v12.json\` and the look history to \`research_history_v12.json\`. Keep any existing V11 \`research_history.json\` in the same research directory so prior final-period exposure is included.

## Paper preflight and bot

Set PAPER-account credentials in the environment only. Do not place them in source files:

\`\`\`bash
export ALPACA_KEY="your-paper-key"
export ALPACA_SECRET="your-paper-secret"
\`\`\`

PowerShell:

\`\`\`powershell
$env:ALPACA_KEY = "your-paper-key"
$env:ALPACA_SECRET = "your-paper-secret"
\`\`\`

Run read-only checks first:

\`\`\`bash
python preflight_v12.py --dir ./v12_data
\`\`\`

Only if intentionally testing the order plumbing, run the explicit paper order test and verify the Alpaca PAPER dashboard afterwards:

\`\`\`bash
python preflight_v12.py --order-test --notional 20 --dir ./v12_order_test
\`\`\`

Start the paper bot only after reviewing the V12 report and preflight output:

\`\`\`bash
python bot_v12.py --dir ./v12_data
\`\`\`

The bot defaults to \`validated_only\`. An \`INCONCLUSIVE\`, \`NO_EDGE\`, contaminated holdout, stale report, or mismatched config hash blocks entries. Do not switch to explore mode as a substitute for evidence.

Print the report:

\`\`\`bash
python report_v12.py --dir ./v12_data
\`\`\`

## Important interpretation

\`EDGE_LIKELY\` is a statistical label, not a promise of profitability. Historical simulations do not establish that live fills, fees, slippage, liquidity, or market regimes will match assumptions. The V12 holdout gate intentionally prevents the already-inspected V11 period from being presented as new evidence. Continue collecting forward paper data, freeze the strategy before evaluating a genuinely unseen period, and do not tune against that final period.
