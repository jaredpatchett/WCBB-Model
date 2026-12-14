"""
Walk-forward backtest: every game is predicted using ONLY games played before
its date (plus last season's ratings as the prior). No odds history yet, so
this measures raw accuracy: margin error, total error, straight-up winners.

Usage:
  python backtest.py            # default params, seasons 2024-2026, writes report
  python backtest.py --grid     # parameter sweep
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ratings import NON_D1_ID, Params, fit, season_final

ROOT = Path(__file__).resolve().parents[1]


def walk_forward(games: pd.DataFrame, season: int, p: Params) -> pd.DataFrame:
    cache: dict = {}
    prior = season_final(games, season - 1, p, cache)
    g = games[games.season == season].sort_values("game_date")
    out = []
    for d, day in g.groupby("game_date"):
        past = g[g.game_date < d]
        r = fit(past, p, prior, asof=d)
        pr = r.predict(day.home_id, day.away_id, day.neutral)
        pr.index = day.index
        out.append(pd.concat([day, pr], axis=1))
    res = pd.concat(out)
    res["margin"] = res.home_pts - res.away_pts
    res["total"] = res.home_pts + res.away_pts
    return res


def evaluate(res: pd.DataFrame) -> dict:
    d = res[(res.home_id != NON_D1_ID) & (res.away_id != NON_D1_ID)]
    err = d.margin - d.pred_margin
    terr = d.total - d.pred_total
    return {
        "games": int(len(d)),
        "margin_mae": round(float(err.abs().mean()), 3),
        "margin_rmse": round(float(np.sqrt((err ** 2).mean())), 3),
        "margin_bias": round(float(err.mean()), 3),
        "total_mae": round(float(terr.abs().mean()), 3),
        "total_bias": round(float(terr.mean()), 3),
        "winner_acc": round(float(((d.pred_margin > 0) == (d.margin > 0)).mean()), 4),
    }


def buckets(res: pd.DataFrame) -> pd.DataFrame:
    d = res[(res.home_id != NON_D1_ID) & (res.away_id != NON_D1_ID)].copy()
    d["abs_pred"] = d.pred_margin.abs()
    d["fav_margin"] = np.sign(d.pred_margin) * d.margin  # actual, from favorite's side
    bins = [0, 5, 10, 15, 20, 30, 100]
    d["bucket"] = pd.cut(d.abs_pred, bins, right=False)
    t = d.groupby("bucket", observed=True).agg(
        games=("margin", "size"), pred=("abs_pred", "mean"), actual=("fav_margin", "mean"),
        fav_win=("fav_margin", lambda x: (x > 0).mean()),
        sd=("fav_margin", lambda x: (x - d.loc[x.index, "abs_pred"]).std()))
    return t.round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--seasons", default="2024,2025,2026")
    a = ap.parse_args()
    games = pd.read_parquet(ROOT / "data" / "games.parquet")
    seasons = [int(s) for s in a.seasons.split(",")]

    if a.grid:
        rows = []
        for lam, reg, hl, bs in itertools.product([4, 8, 16], [0.5, 0.7], [None, 45], [25, 999]):
            p = Params(lam=lam, regress=reg, halflife=hl, blowout_start=bs)
            res = pd.concat([walk_forward(games, s, p) for s in seasons])
            e = evaluate(res)
            rows.append({"lam": lam, "regress": reg, "halflife": hl, "blowout": bs, **e})
            print(rows[-1], flush=True)
        df = pd.DataFrame(rows).sort_values("margin_mae")
        df.to_csv(ROOT / "data" / "grid.csv", index=False)
        print(df.head(10).to_string())
        return

    p = Params()
    report = {"params": p.__dict__, "seasons": {}}
    allres = []
    for s in seasons:
        res = walk_forward(games, s, p)
        allres.append(res)
        report["seasons"][s] = evaluate(res)
        print(s, report["seasons"][s])
    res = pd.concat(allres)
    report["all"] = evaluate(res)
    b = buckets(res)
    report["buckets"] = b.reset_index().astype({"bucket": str}).to_dict("records")
    print(report["all"])
    print(b.to_string())
    res.to_parquet(ROOT / "data" / "backtest_preds.parquet", index=False)

    # ---- calibration used by predict.py ----
    d = res[(res.home_id != NON_D1_ID) & (res.away_id != NON_D1_ID)]
    kt = np.polyfit(d.pred_total, d.total, 1)  # raw totals are too spread out -> shrink
    tot_cal = np.polyval(kt, d.pred_total)
    absm = d.pred_margin.abs()
    sd_pts = []
    for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 200)]:
        m = (absm >= lo) & (absm < hi)
        sd_pts.append({"lo": lo, "hi": hi, "mid": float(absm[m].mean()),
                       "sd": float((d.margin[m] - d.pred_margin[m]).std())})
    cal = {"total_slope": float(kt[0]), "total_intercept": float(kt[1]),
           "total_sd": float((d.total - tot_cal).std()), "margin_sd": sd_pts,
           "backtest_games": int(len(d)), "seasons": seasons}
    (ROOT / "data" / "calibration.json").write_text(json.dumps(cal, indent=2))
    print(json.dumps(cal, indent=2))
    (ROOT / "data" / "backtest_report.json").write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
