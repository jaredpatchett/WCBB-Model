"""
Grade the model against the market using the live logs.

For each game: takes the LAST logged snapshot before tip (closest to the
closing line), joins the final score, and reports:
  - ATS record + ROI at -110 for every edge >= threshold
  - Over/under record + ROI
  - Closing-line value: did the line move toward the model between the first
    and last snapshot? (the best early sign of a real edge)

Run manually once games have been played:  python scripts/backtest_vs_market.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIN_110 = 100 / 110


def load_log() -> pd.DataFrame:
    p = ROOT / "logs" / "predictions_log.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = []
    for line in p.read_text().splitlines():
        r = json.loads(line)
        rows.append({"game_id": r["game_id"], "logged_at": r["logged_at"], "tip": r["tip"],
                     "pred_margin": r["pred_margin"], "pred_total": r["pred_total"],
                     "margin_sd": r["margin_sd"],
                     "home_spread": r["market"]["home_spread"], "total_line": r["market"]["total"]})
    df = pd.DataFrame(rows)
    df["logged_at"] = pd.to_datetime(df.logged_at, utc=True)
    df["tip"] = pd.to_datetime(df.tip, utc=True, errors="coerce")
    return df[df.logged_at < df.tip]


def grade(df: pd.DataFrame, thresholds=(0, 1, 2, 3, 4, 5)):
    games = pd.read_parquet(ROOT / "data" / "games.parquet")[["game_id", "home_pts", "away_pts"]]
    df = df.dropna(subset=["home_spread"])
    if df.empty:
        print("No logged games with market lines yet.")
        return
    df = df.sort_values("logged_at")
    first = df.groupby("game_id").first()
    last = df.groupby("game_id").last()
    last = last.join(first[["home_spread", "total_line"]], rsuffix="_open")
    last = last.join(games.set_index("game_id"), how="inner")
    if last.empty:
        print("Logged games have no final scores yet.")
        return
    last["margin"] = last.home_pts - last.away_pts
    last["total"] = last.home_pts + last.away_pts

    # ---- spreads ----
    e = last.pred_margin + last.home_spread            # >0 -> bet home
    res = last.margin + last.home_spread               # >0 -> home covered
    bet_home = e > 0
    won = np.where(bet_home, res > 0, res < 0)
    push = res == 0
    print(f"\nSPREADS  ({len(last)} graded games)")
    for t in thresholds:
        m = (e.abs() >= t) & ~push
        n, w = int(m.sum()), int(won[m].sum())
        if n:
            roi = (w * WIN_110 - (n - w)) / n
            print(f"  edge >= {t:>2} pts: {w}-{n - w}  ({w / n:.1%})  ROI {roi:+.1%}")

    # CLV: line moved toward the model's side between open and close
    mv = last.home_spread - last.home_spread_open       # >0 -> line moved toward away
    has = mv != 0
    clv = np.where(bet_home, mv < 0, mv > 0)
    if has.any():
        print(f"  line moved toward model side: {clv[has].mean():.1%} of {int(has.sum())} moved lines")

    # ---- totals ----
    t = last.dropna(subset=["total_line"])
    te = t.pred_total - t.total_line
    tr = t.total - t.total_line
    won_t = np.where(te > 0, tr > 0, tr < 0)
    push_t = tr == 0
    print(f"\nTOTALS  ({len(t)} graded games)")
    for th in thresholds:
        m = (te.abs() >= th) & ~push_t
        n, w = int(m.sum()), int(won_t[m].sum())
        if n:
            roi = (w * WIN_110 - (n - w)) / n
            print(f"  edge >= {th:>2} pts: {w}-{n - w}  ({w / n:.1%})  ROI {roi:+.1%}")


if __name__ == "__main__":
    grade(load_log())
