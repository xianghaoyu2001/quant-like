# AGENTS.md — AIQ / quant-like

Read [README.md](README.md) and [docs/RESET_20261214.md](docs/RESET_20261214.md) first.

## Hard rules

- This repo is in reset; do not claim live/paper profitability from old results.
- daily_bar has v1 and v2 versions; every query must filter data_version. Config pins v1.
- Run scripts/preflight_data_integrity.py before changing data or config.
- Heavy backtests/training go to fox-c03; local only preflight/frontend/light analysis.
- Do not add new factors/strategies until the 20-day factor_blend baseline is reproduced.
- No secrets in repo; .env is ignored.
- Commit messages in English; keep changes small and verifiable.

## Current active tree

- aiq/: data, features, ml, signals, backtest, paper, pipeline, llm (UI-only)
- frontend/: React + Vite read-only console
- scripts/: ops + preflight
- tests/: legacy tests; RL test removed with aiq/rl
- docs/: README/RESET/protocol/frontend design only

## Known open issues

- 5 config keys ignored by schema: ml.rank_target_col, rank_group_cols, train_universe,
  exec_min_amount; signals.filter_unbuyable.
- Repo source and E:\aiq-portable deployed bundle differ; pick repo as source of truth.
