# PitchEdge — Women's College Basketball Model

Opponent-adjusted efficiency ratings (KenPom/Torvik-style) for D1 women's college basketball, daily game projections, and live edges against the betting market.

## How it works

1. **Data**: ESPN team box scores and schedules, pulled from the public SportsDataverse (wehoop) data releases on GitHub. No API key needed.
2. **Ratings** (`scripts/ratings.py`): a weighted ridge regression fits each team's adjusted offense, defense and tempo, plus home court. Each team is pulled toward a preseason prior (90% of last season's rating). Blowouts count in full: an earlier version discounted margins over 35 points, and testing against closing lines showed that undersold elite teams.
3. **Projections**: margin = efficiency difference × projected possessions. Totals are calibrated (raw totals run too spread out). Win and cover probabilities use the backtest error spread, which widens for big mismatches.
4. **Odds** (optional): if `ODDS_API_KEY` is set, it pulls WNCAAB moneyline, spreads and totals from The Odds API, takes the median line across US books, and computes edges. Every raw odds pull is saved to `logs/odds_log.jsonl`, which is your opener/closer history.

## Backtest (walk-forward, 2023-24 through 2025-26, 16,466 D1 vs D1 games)

| Metric | Value |
|---|---|
| Winner accuracy | 76.7% |
| Margin MAE | 9.73 pts |
| Margin RMSE | 12.35 pts |
| Total MAE | 12.90 pts |

The projected margins are well calibrated at every spread size (see the Model tab). There are no historical lines yet, so ATS results come from the live logs over time.

## Files

| File | What it does |
|---|---|
| `scripts/data_pipeline.py` | download + clean → `data/games.parquet`, `teams.parquet`, `upcoming.parquet` |
| `scripts/ratings.py` | ratings engine |
| `scripts/backtest.py` | walk-forward backtest; writes `data/calibration.json` + `backtest_report.json` (`--grid` = parameter sweep) |
| `scripts/predict.py` | daily run → `docs/data/latest.json` + appends `logs/predictions_log.jsonl` |
| `scripts/backtest_vs_market.py` | grades logged picks vs closing lines (ATS, O/U, line movement) — run manually |
| `docs/index.html` | dashboard (GitHub Pages) |
| `data/name_aliases.json` | fix any Odds API team names that don't match ESPN |

## Setup (GitHub web UI)

1. Create the repo and upload everything in this folder, including `.github/workflows/update-predictions.yml`.
2. Settings → Secrets and variables → Actions → add the `ODDS_API_KEY` secret (the same key as the NFL model works).
3. Settings → Pages → deploy from branch `main`, folder `/docs`.
4. Actions → "Update WCBB predictions" → Run workflow once to test it.

It runs automatically twice a day from November through April. Each run uses 3 Odds API credits, which adds up to about 180 a month. Check that this fits your free-tier quota alongside the NFL model.
