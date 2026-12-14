"""
Women's CBB data pipeline.

Downloads ESPN team box scores + schedules (via the SportsDataverse / wehoop
public data releases on GitHub) and builds one clean game-level table:

    data/games.parquet   one row per completed D1 game (home/away view)
    data/upcoming.parquet  scheduled games not yet played (current season)

Season label = the year the season ends (2027 = the 2026-27 season).
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
FILES = {
    "team_box": "espn_womens_college_basketball_team_boxscores/team_box_{s}.parquet",
    "wbb_schedule": "espn_womens_college_basketball_schedules/wbb_schedule_{s}.parquet",
}

# A team counts as D1 for a season if it has at least this many games on the
# full-season schedule. Non-D1 opponents show up 1-3 times; D1 teams ~30.
D1_MIN_SCHEDULED = 15
NON_D1_ID = -1  # every non-D1 opponent is pooled into one "team"


def current_season(today: pd.Timestamp | None = None) -> int:
    today = today or pd.Timestamp.today()
    return today.year + 1 if today.month >= 8 else today.year


def download(seasons, force_current=True):
    RAW.mkdir(parents=True, exist_ok=True)
    cur = current_season()
    for s in seasons:
        for name, pattern in FILES.items():
            dest = RAW / f"{name}_{s}.parquet"
            if dest.exists() and not (force_current and s == cur):
                continue
            url = f"{BASE}/{pattern.format(s=s)}"
            try:
                urllib.request.urlretrieve(url, dest)
                print(f"downloaded {dest.name}")
            except Exception as e:  # season may not exist yet
                print(f"skip {url}: {e}", file=sys.stderr)


def possessions(fga, orb, tov, fta):
    return fga - orb + tov + 0.44 * fta


def build_season(s: int):
    box_p = RAW / f"team_box_{s}.parquet"
    sch_p = RAW / f"wbb_schedule_{s}.parquet"
    if not (box_p.exists() and sch_p.exists()):
        return None, None
    box = pd.read_parquet(box_p)
    sch = pd.read_parquet(sch_p)
    sch = sch[~sch.status_type_name.isin(["STATUS_CANCELED", "STATUS_POSTPONED"])]

    # D1 membership from the full schedule
    counts = pd.concat([sch.home_id, sch.away_id]).astype(int).value_counts()
    d1 = {t for t in counts[counts >= D1_MIN_SCHEDULED].index if t > 0}  # drop TBD placeholders

    sch = sch.assign(
        game_id=sch.game_id.astype(int),
        home_id=sch.home_id.astype(int),
        away_id=sch.away_id.astype(int),
        neutral=sch.neutral_site.astype(bool),
    )
    names = {}
    for side in ("home", "away"):
        cols = [f"{side}_id", f"{side}_location", f"{side}_abbreviation", f"{side}_color",
                f"{side}_logo", f"{side}_display_name", f"{side}_conference_id"]
        for tid, nm, ab, col, logo, disp, conf in sch[cols].itertuples(index=False):
            names[int(tid)] = (nm, ab, col, logo, disp, conf)

    # ---- completed games: pivot team box rows to one row per game ----
    box = box[box.team_score.notna() & box.opponent_team_score.notna()].copy()
    box["team_id"] = box.team_id.astype(int)
    box["game_id"] = box.game_id.astype(int)
    box["poss"] = possessions(box.field_goals_attempted, box.offensive_rebounds,
                              box.total_turnovers, box.free_throws_attempted)
    keep = ["game_id", "team_id", "team_score", "poss"]
    meta = sch.set_index("game_id")[["home_id", "away_id", "neutral", "game_date", "season_type"]]
    b = box[keep].merge(meta, left_on="game_id", right_index=True, how="inner")
    h = b[b.team_id == b.home_id].rename(columns={"team_score": "home_pts", "poss": "home_poss"})
    a = b[b.team_id == b.away_id][["game_id", "team_score", "poss"]].rename(
        columns={"team_score": "away_pts", "poss": "away_poss"})
    g = h.drop(columns="team_id").merge(a, on="game_id")
    g = g[(g.home_pts > 0) & (g.away_pts > 0)]
    # need at least one D1 side
    g = g[g.home_id.isin(d1) | g.away_id.isin(d1)].copy()
    g["poss"] = (g.home_poss + g.away_poss) / 2
    g = g[(g.poss > 45) & (g.poss < 110)]  # drop broken box scores
    for side in ("home", "away"):
        g[f"{side}_id"] = np.where(g[f"{side}_id"].isin(d1), g[f"{side}_id"], NON_D1_ID)
    g["season"] = s
    g["game_date"] = pd.to_datetime(g.game_date)
    g = g[["season", "game_id", "game_date", "season_type", "home_id", "away_id", "neutral",
           "home_pts", "away_pts", "poss"]].sort_values(["game_date", "game_id"])

    # ---- upcoming games ----
    up = sch[(sch.status_type_name == "STATUS_SCHEDULED")
             & sch.home_id.isin(d1) & sch.away_id.isin(d1)].copy()
    up["season"] = s
    up["game_date"] = pd.to_datetime(up.game_date)
    up = up[["season", "game_id", "game_date", "game_date_time", "home_id", "away_id", "neutral"]]

    teams = pd.DataFrame(
        [(s, tid, *names.get(tid, ("?", "?", None, None, "?", None))) for tid in sorted(d1)],
        columns=["season", "team_id", "team", "abbr", "color", "logo", "display_name", "conf_id"])
    return g, (up, teams)


def build(seasons):
    games, ups, teams = [], [], []
    for s in seasons:
        g, rest = build_season(s)
        if g is None:
            continue
        games.append(g)
        ups.append(rest[0])
        teams.append(rest[1])
        print(f"season {s}: {len(g)} games, {len(rest[1])} D1 teams, {len(rest[0])} upcoming")
    games = pd.concat(games, ignore_index=True)
    teams = pd.concat(teams, ignore_index=True)
    up = pd.concat(ups, ignore_index=True)
    up = up[up.season == up.season.max()]
    OUT.mkdir(parents=True, exist_ok=True)
    games.to_parquet(OUT / "games.parquet", index=False)
    teams.to_parquet(OUT / "teams.parquet", index=False)
    up.to_parquet(OUT / "upcoming.parquet", index=False)
    return games, teams, up


if __name__ == "__main__":
    cur = current_season()
    seasons = list(range(2019, cur + 1))
    if os.environ.get("SKIP_DOWNLOAD") != "1":
        download(seasons)
    build(seasons)
