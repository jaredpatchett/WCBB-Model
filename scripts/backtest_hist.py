"""
Backtest the model against real historical closing lines.

Needs data/hist_odds/*.json (from fetch_historical_odds.py). For each game it
uses the last pregame snapshot before tip (median line across US books),
compares it to the walk-forward model prediction made with only prior games,
and grades:

  - Accuracy head-to-head: model vs closing line, mean absolute error
  - Blend test: does mixing the model into the market line reduce error?
    (weight > 0 means the model knows something the line doesn't)
  - ATS and O/U record + ROI at -110 by edge size, per season

Writes data/hist_backtest_report.json and data/hist_backtest_report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import walk_forward  # noqa: E402
from predict import margin_sd, match_odds  # noqa: E402
from ratings import Params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "data" / "hist_odds"
WIN_110 = 100 / 110
THRESH = [0, 1, 2, 3, 4, 5, 7]


def closing_lines(games: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in sorted(HIST.glob("*.json")):
        day = pd.Timestamp(f.stem)
        dg = games[games.game_date == day]
        if dg.empty:
            continue
        tm = teams[teams.season == dg.season.iloc[0]]
        best = pd.DataFrame(index=dg.index, columns=["home_spread", "total_line", "books", "snap"])
        snaps = json.loads(f.read_text())
        snaps = [s for s in snaps if s.get("timestamp")]
        for s in sorted(snaps, key=lambda s: s["timestamp"]):
            pre = [e for e in s["data"] if e.get("commence_time", "") > s["timestamp"]]
            if not pre:
                continue
            m = match_odds(dg, pre, tm)
            hit = m.home_spread.notna() | m.total_line.notna()
            best.loc[hit, ["home_spread", "total_line", "books"]] = m.loc[hit, ["home_spread", "total_line", "books"]].values
            best.loc[hit, "snap"] = s["timestamp"]
        rows.append(best)
    if not rows:
        return pd.DataFrame(columns=["home_spread", "total_line", "books", "snap"])
    return pd.concat(rows).astype({"home_spread": float, "total_line": float})


def record(edge, result, thresholds=THRESH):
    """edge>0 = bet the side where result>0 wins."""
    out = []
    won = np.where(edge > 0, result > 0, result < 0)
    push = result == 0
    for t in thresholds:
        m = (np.abs(edge) >= t) & ~push & (edge != 0)
        n, w = int(m.sum()), int(won[m].sum())
        if n:
            out.append({"min_edge": t, "bets": n, "wins": w, "losses": n - w,
                        "win_pct": round(w / n, 4), "roi": round((w * WIN_110 - (n - w)) / n, 4)})
    return out


def main():
    games = pd.read_parquet(ROOT / "data" / "games.parquet")
    teams = pd.read_parquet(ROOT / "data" / "teams.parquet")
    cal = json.loads((ROOT / "data" / "calibration.json").read_text())
    files = sorted(HIST.glob("*.json"))
    if not files:
        sys.exit("no data/hist_odds files - run fetch_historical_odds.py first")
    first = pd.Timestamp(files[0].stem)
    seasons = sorted(games[games.game_date >= first].season.unique())

    p = Params()
    preds = pd.concat([walk_forward(games, s, p) for s in seasons])
    preds = preds[(preds.home_id > 0) & (preds.away_id > 0) & (preds.game_date >= first)]
    preds["pred_total"] = cal["total_slope"] * preds.pred_total + cal["total_intercept"]
    preds["sd"] = margin_sd(preds.pred_margin.abs().to_numpy(), cal)

    lines = closing_lines(preds, teams)
    d = preds.join(lines)
    total_games = len(d)
    d = d[d.home_spread.notna()].copy()
    print(f"matched closing spreads for {len(d)} of {total_games} D1 games")

    d["mkt_margin"] = -d.home_spread
    d["edge"] = d.pred_margin + d.home_spread           # >0 -> model likes home
    d["ats"] = d.margin + d.home_spread                 # >0 -> home covered

    report = {"games_with_lines": int(len(d)), "games_total": int(total_games),
              "note": "Model settings were tuned on 2023-24 to 2025-26 accuracy (not on lines); "
                      "season 2027 (2026-27) is fully out of sample.",
              "seasons": {}}

    def section(x: pd.DataFrame) -> dict:
        r = {"games": int(len(x))}
        r["model_mae"] = round(float((x.margin - x.pred_margin).abs().mean()), 3)
        r["market_mae"] = round(float((x.margin - x.mkt_margin).abs().mean()), 3)
        # blend: margin ~ market + w*(model - market); w>0 = model adds info
        dx = (x.pred_margin - x.mkt_margin).to_numpy()
        dy = (x.margin - x.mkt_margin).to_numpy()
        w = float(dx @ dy / (dx @ dx)) if (dx @ dx) > 0 else 0.0
        se = float(np.sqrt(((dy - w * dx) ** 2).mean() / (dx @ dx)))
        r["blend_weight"] = round(w, 3)
        r["blend_weight_se"] = round(se, 3)
        r["ats"] = record(x.edge.to_numpy(), x.ats.to_numpy())
        t = x[x.total_line.notna()]
        r["totals_games"] = int(len(t))
        if len(t):
            r["total_model_mae"] = round(float((t.total - t.pred_total).abs().mean()), 3)
            r["total_market_mae"] = round(float((t.total - t.total_line).abs().mean()), 3)
            r["ou"] = record((t.pred_total - t.total_line).to_numpy(), (t.total - t.total_line).to_numpy())
        # by spread size: where is the model best vs market?
        x = x.assign(size=pd.cut(x.home_spread.abs(), [0, 5, 10, 20, 100], right=False))
        r["by_spread_size"] = [
            {"spread": str(k), "games": int(len(v)),
             "ats_edge2": record(v.edge.to_numpy(), v.ats.to_numpy(), [2])}
            for k, v in x.groupby("size", observed=True)]
        return r

    for s in seasons:
        x = d[d.season == s]
        if len(x):
            report["seasons"][int(s)] = section(x)
    report["all"] = section(d)
    d.to_parquet(ROOT / "data" / "hist_backtest_games.parquet", index=False)
    (ROOT / "data" / "hist_backtest_report.json").write_text(json.dumps(report, indent=2))

    # ---- markdown summary ----
    lab = {2025: "2024-25", 2026: "2025-26", 2027: "2026-27 (out of sample)"}
    md = ["# WCBB model vs closing lines", "",
          f"Graded {len(d):,} D1 games with a closing spread (of {total_games:,}).", "",
          "| Season | Games | Model MAE | Market MAE | Blend weight | ATS edge>=3 | ROI | O/U edge>=3 | ROI |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, r in list(report["seasons"].items()) + [("All", report["all"])]:
        a3 = next((a for a in r["ats"] if a["min_edge"] == 3), None)
        o3 = next((a for a in r.get("ou", []) if a["min_edge"] == 3), None)
        md.append(f"| {lab.get(k, k)} | {r['games']} | {r['model_mae']} | {r['market_mae']} | "
                  f"{r['blend_weight']} ± {r['blend_weight_se']} | "
                  f"{(str(a3['wins'])+'-'+str(a3['losses'])) if a3 else '-'} | {a3['roi'] if a3 else '-'} | "
                  f"{(str(o3['wins'])+'-'+str(o3['losses'])) if o3 else '-'} | {o3['roi'] if o3 else '-'} |")
    md += ["", "## ATS by edge (all seasons)", "", "| Min edge | Record | Win % | ROI |", "|---|---|---|---|"]
    md += [f"| {a['min_edge']} | {a['wins']}-{a['losses']} | {a['win_pct']:.1%} | {a['roi']:+.1%} |"
           for a in report["all"]["ats"]]
    md += ["", "## Totals by edge (all seasons)", "", "| Min edge | Record | Win % | ROI |", "|---|---|---|---|"]
    md += [f"| {a['min_edge']} | {a['wins']}-{a['losses']} | {a['win_pct']:.1%} | {a['roi']:+.1%} |"
           for a in report["all"].get("ou", [])]
    md += ["", "Blend weight: share of the model's disagreement with the line that shows up in the "
           "final score. 0 = model adds nothing beyond the line; significantly > 0 = real edge.",
           "Break-even at -110 is 52.4%."]
    (ROOT / "data" / "hist_backtest_report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
