"""
Pull historical WNCAAB closing lines from The Odds API (paid plan).

For every day with D1 games since Nov 12, 2024 (when their WNCAAB history
starts), it requests snapshots ~15 min before each cluster of tip times, so
every game gets a near-closing line. Snapshots are saved one file per day:

    data/hist_odds/YYYY-MM-DD.json   [{"requested": ..., "timestamp": ..., "data": [events]}]

Resumable: days already saved are skipped, so re-running only fills gaps.

Cost: each snapshot = 10 credits x number of markets (default spreads,totals = 20).
Full history is roughly 970 snapshots, about 19,500 credits. It stops early if
credits would drop below MIN_REMAINING, or after MAX_CREDITS spent this run.

Env:
  ODDS_API_KEY   required
  HIST_MARKETS   default "spreads,totals" (add ",h2h" for moneylines: +50% cost)
  MAX_CREDITS    default 25000
  MIN_REMAINING  default 2000  (keeps credits for the daily live runs)
  HIST_START     default 2024-11-12
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_pipeline as dp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "hist_odds"
SPORT = "basketball_wncaab"
LEAD = pd.Timedelta(minutes=15)    # snapshot this long before the earliest tip in a cluster
WINDOW = pd.Timedelta(hours=3)     # one snapshot covers tips up to 3h after it


def game_tips(start: str) -> pd.DataFrame:
    """D1-vs-D1 completed games with UTC tip times, from ESPN schedules."""
    games = pd.read_parquet(ROOT / "data" / "games.parquet")
    games = games[(games.home_id > 0) & (games.away_id > 0) & (games.game_date >= start)]
    tips = []
    for s in sorted(games.season.unique()):
        sch = pd.read_parquet(dp.RAW / f"wbb_schedule_{s}.parquet")[["game_id", "game_date_time"]]
        sch["game_id"] = sch.game_id.astype(int)
        tips.append(sch)
    tips = pd.concat(tips).drop_duplicates("game_id")
    g = games.merge(tips, on="game_id", how="inner")
    g["tip"] = pd.to_datetime(g.game_date_time, utc=True)
    return g


def snapshot_times(tips: list[pd.Timestamp]) -> list[pd.Timestamp]:
    tips = sorted(tips)
    out, i = [], 0
    while i < len(tips):
        snap = tips[i] - LEAD
        out.append(snap)
        while i < len(tips) and tips[i] <= snap + WINDOW:
            i += 1
    return out


def fetch(key: str, when: pd.Timestamp, markets: str):
    q = urllib.parse.urlencode({
        "apiKey": key, "regions": "us", "markets": markets, "oddsFormat": "american",
        "date": when.strftime("%Y-%m-%dT%H:%M:%SZ")})
    url = f"https://api.the-odds-api.com/v4/historical/sports/{SPORT}/odds?{q}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                body = json.loads(r.read())
                return body, int(r.headers.get("x-requests-remaining") or -1), \
                    int(r.headers.get("x-requests-last") or 0)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2 + 3 * attempt)
                continue
            if e.code == 422:   # no data for that time
                return {"timestamp": None, "data": []}, -1, 0
            raise
    raise RuntimeError("rate-limited repeatedly")


def main():
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        sys.exit("ODDS_API_KEY not set")
    markets = os.environ.get("HIST_MARKETS", "spreads,totals")
    max_credits = int(os.environ.get("MAX_CREDITS", "25000"))
    min_remaining = int(os.environ.get("MIN_REMAINING", "2000"))
    start = os.environ.get("HIST_START", "2024-11-12")
    per_snap = 10 * len(markets.split(","))

    g = game_tips(start)
    today = pd.Timestamp.utcnow().normalize().tz_localize(None)
    OUT.mkdir(parents=True, exist_ok=True)
    spent, remaining = 0, None
    days = sorted(d for d in g.game_date.unique() if d < today)
    todo = [d for d in days if not (OUT / f"{pd.Timestamp(d).date()}.json").exists()]
    est = sum(len(snapshot_times(list(g[g.game_date == d].tip))) for d in todo) * per_snap
    print(f"{len(days)} game days since {start}; {len(todo)} still to pull; est. {est:,} credits")

    for d in todo:
        snaps = snapshot_times(list(g[g.game_date == d].tip))
        if spent + per_snap * len(snaps) > max_credits:
            print(f"stopping: MAX_CREDITS {max_credits:,} reached (spent {spent:,})")
            break
        if remaining is not None and remaining - per_snap * len(snaps) < min_remaining:
            print(f"stopping: would drop below MIN_REMAINING ({remaining:,} left)")
            break
        day_out = []
        for t in snaps:
            body, remaining, last = fetch(key, t, markets)
            spent += last or per_snap
            day_out.append({"requested": t.isoformat(), "timestamp": body.get("timestamp"),
                            "data": body.get("data", [])})
        (OUT / f"{pd.Timestamp(d).date()}.json").write_text(json.dumps(day_out))
        n_ev = sum(len(s["data"]) for s in day_out)
        print(f"{pd.Timestamp(d).date()}: {len(snaps)} snapshots, {n_ev} events | "
              f"spent {spent:,}, remaining {remaining:,}", flush=True)
    print(f"done. credits spent this run: {spent:,}")


if __name__ == "__main__":
    main()
