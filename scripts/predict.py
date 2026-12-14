"""
Daily production run.

1. Refresh data (current season) and rebuild the game tables
2. Fit current-season ratings (prior = last season, chained)
3. Predict upcoming D1 games in the next DAYS_AHEAD days
4. If ODDS_API_KEY is set: pull WNCAAB odds from The Odds API, log the raw
   snapshot (builds your opener/closer history), and compute edges
5. Write docs/data/latest.json (dashboard) and append to logs/*.jsonl
   (never overwritten - used later by backtest_vs_market.py)
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_pipeline as dp  # noqa: E402
from ratings import Params, fit, season_final  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "data"
LOGS = ROOT / "logs"
DAYS_AHEAD = int(os.environ.get("DAYS_AHEAD", "3"))
ODDS_SPORT_TITLE = "WNCAAB"
ODDS_SPORT_FALLBACK = "basketball_wncaab"


# ------------------------------------------------------------------ helpers
def margin_sd(abs_margin: np.ndarray, cal: dict) -> np.ndarray:
    mids = [b["mid"] for b in cal["margin_sd"]]
    sds = [b["sd"] for b in cal["margin_sd"]]
    return np.interp(abs_margin, mids, sds)


ALIASES = {}
_alias_file = Path(__file__).resolve().parents[1] / "data" / "name_aliases.json"
if _alias_file.exists():  # {"odds feed name": "ESPN display name"}
    ALIASES = json.loads(_alias_file.read_text())


def norm_name(s: str, saint: bool = False) -> str:
    s = ALIASES.get(s, s)
    s = s.lower().replace("&", "and").replace("'", "")
    # "Oklahoma St" -> state; with saint=True "St. Mary's" -> saint
    s = re.sub(r"\bst\b\.?", "saint" if saint else "state", s)
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def american_to_prob(o):
    o = float(o)
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def http_json(url: str):
    with urllib.request.urlopen(url, timeout=30) as r:
        remaining = r.headers.get("x-requests-remaining")
        return json.loads(r.read()), remaining


# ------------------------------------------------------------------ odds
def fetch_odds(key: str):
    sport = ODDS_SPORT_FALLBACK
    try:  # /sports is free (no quota) - confirm the sport key
        sports, _ = http_json(f"https://api.the-odds-api.com/v4/sports?apiKey={key}&all=true")
        for sp in sports:
            if sp.get("title") == ODDS_SPORT_TITLE:
                sport = sp["key"]
    except Exception as e:
        print(f"sports lookup failed ({e}); using {sport}")
    q = urllib.parse.urlencode({"apiKey": key, "regions": "us", "markets": "h2h,spreads,totals",
                                "oddsFormat": "american"})
    data, remaining = http_json(f"https://api.the-odds-api.com/v4/sports/{sport}/odds?{q}")
    print(f"odds: {len(data)} events, credits remaining: {remaining}")
    return data


def consensus(event: dict) -> dict:
    """Median line across books, from the home team's side."""
    home, away = event["home_team"], event["away_team"]
    spreads, totals, ml_h, ml_a = [], [], [], []
    for bk in event.get("bookmakers", []):
        for mk in bk.get("markets", []):
            oc = {o["name"]: o for o in mk["outcomes"]}
            if mk["key"] == "spreads" and home in oc:
                spreads.append(oc[home]["point"])
            elif mk["key"] == "totals" and "Over" in oc:
                totals.append(oc["Over"]["point"])
            elif mk["key"] == "h2h" and home in oc and away in oc:
                ph, pa = american_to_prob(oc[home]["price"]), american_to_prob(oc[away]["price"])
                ml_h.append(ph / (ph + pa))  # no-vig
    med = lambda x: float(np.median(x)) if x else None  # noqa: E731
    return {"home_spread": med(spreads), "total_line": med(totals), "home_ml_prob": med(ml_h),
            "books": len(event.get("bookmakers", []))}


def match_odds(games: pd.DataFrame, events: list, teams: pd.DataFrame) -> pd.DataFrame:
    disp = dict(zip(teams.team_id, teams.display_name))
    loc = dict(zip(teams.team_id, teams.team))
    lookup = {}
    for ev in events:
        for sh in (False, True):
            for sa in (False, True):
                key = (norm_name(ev["home_team"], sh), norm_name(ev["away_team"], sa))
                lookup.setdefault(key, ev)
    def find(h, a):
        cands = [(norm_name(src.get(h, ""), sv), norm_name(src.get(a, ""), sv))
                 for src in (disp, loc) for sv in (False, True)]
        for ch, ca in cands:
            if (ch, ca) in lookup:
                return lookup[(ch, ca)], False
            if (ca, ch) in lookup:
                return lookup[(ca, ch)], True
        # prefix match on school name (odds feed uses "School Mascot")
        lh, la = norm_name(loc.get(h, "")), norm_name(loc.get(a, ""))
        for (eh, ea), ev in lookup.items():
            if lh and la and eh.startswith(lh) and ea.startswith(la):
                return ev, False
            if lh and la and eh.startswith(la) and ea.startswith(lh):
                return ev, True
        return None, False
    rows = []
    for r in games.itertuples():
        ev, flipped = find(r.home_id, r.away_id)
        if ev is None:
            rows.append({"home_spread": None, "total_line": None, "home_ml_prob": None, "books": 0})
            continue
        c = consensus(ev)
        if flipped:  # odds feed has home/away reversed (neutral sites)
            c["home_spread"] = -c["home_spread"] if c["home_spread"] is not None else None
            c["home_ml_prob"] = 1 - c["home_ml_prob"] if c["home_ml_prob"] is not None else None
        rows.append(c)
    return pd.DataFrame(rows, index=games.index)


# ------------------------------------------------------------------ main
def main():
    now = datetime.now(timezone.utc)
    cur = dp.current_season()
    if os.environ.get("SKIP_DOWNLOAD") != "1":
        dp.download(range(2019, cur + 1))
    games, teams, upcoming = dp.build(range(2019, cur + 1))
    teams = teams[teams.season == cur]
    cal = json.loads((ROOT / "data" / "calibration.json").read_text())

    p = Params()
    cache: dict = {}
    prior = season_final(games, cur - 1, p, cache)
    g = games[games.season == cur]
    today = pd.Timestamp(now.astimezone().date())
    r = fit(g[g.game_date < today], p, prior, asof=today)

    # ---- ratings table ----
    tb = r.table()
    tb = tb[tb.games > 0].merge(teams, on="team_id", how="inner")
    tb["rank"] = np.arange(1, len(tb) + 1)

    # ---- upcoming predictions ----
    up = upcoming[(upcoming.game_date >= today)
                  & (upcoming.game_date < today + pd.Timedelta(days=DAYS_AHEAD))].copy()
    up = up.reset_index(drop=True)
    pr = r.predict(up.home_id, up.away_id, up.neutral)
    up = pd.concat([up, pr], axis=1)
    up["pred_total"] = cal["total_slope"] * up.pred_total + cal["total_intercept"]
    up["sd"] = margin_sd(up.pred_margin.abs().to_numpy(), cal)
    up["home_win_prob"] = norm.cdf(up.pred_margin / up.sd)

    # ---- odds ----
    key = os.environ.get("ODDS_API_KEY")
    odds_ok = False
    if key and len(up):
        try:
            events = fetch_odds(key)
            LOGS.mkdir(exist_ok=True)
            with open(LOGS / "odds_log.jsonl", "a") as f:
                f.write(json.dumps({"pulled_at": now.isoformat(), "events": events}) + "\n")
            # only pregame lines: drop events that have already tipped (in-game odds)
            now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            live = [e for e in events if e.get("commence_time", "") <= now_iso]
            events = [e for e in events if e.get("commence_time", "") > now_iso]
            if live:
                print(f"skipped {len(live)} games already in progress")
            o = match_odds(up, events, teams)
            up = pd.concat([up, o], axis=1)
            odds_ok = True
            print(f"matched odds for {int(o.home_spread.notna().sum())} of {len(up)} games")
            matched = {(norm_name(e["home_team"]), norm_name(e["away_team"])) for e in events}
            print(f"odds events available: {len(matched)} (unmatched books' games are usually "
                  "non-D1 or name mismatches - add to data/name_aliases.json)")
        except Exception as e:
            print(f"odds failed, model-only output: {e}")
    if not odds_ok:
        for c in ("home_spread", "total_line", "home_ml_prob", "books"):
            up[c] = None

    up = up.astype({"home_spread": float, "total_line": float, "home_ml_prob": float})
    # spread: home covers if margin > -home_spread
    up["spread_edge"] = up.pred_margin + up.home_spread  # pts, >0 = model likes home
    up["home_cover_prob"] = norm.cdf(up.spread_edge / up.sd)
    up["total_edge"] = up.pred_total - up.total_line   # >0 = model likes over
    up["over_prob"] = norm.cdf(up.total_edge / cal["total_sd"])
    up["ml_edge"] = up.home_win_prob - up.home_ml_prob

    name = dict(zip(teams.team_id, teams.team))
    abbr = dict(zip(teams.team_id, teams.abbr))
    color = dict(zip(teams.team_id, teams.color))
    logo = dict(zip(teams.team_id, teams.logo))
    rank = dict(zip(tb.team_id, tb["rank"]))

    def clean(v, nd=2):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return round(float(v), nd)

    game_rows = []
    for x in up.sort_values(["game_date_time", "game_id"]).itertuples():
        game_rows.append({
            "game_id": int(x.game_id), "tip": str(x.game_date_time), "date": str(x.game_date.date()),
            "neutral": bool(x.neutral),
            "home": {"id": int(x.home_id), "name": name.get(x.home_id), "abbr": abbr.get(x.home_id),
                     "color": color.get(x.home_id), "logo": logo.get(x.home_id),
                     "rank": int(rank.get(x.home_id, 0))},
            "away": {"id": int(x.away_id), "name": name.get(x.away_id), "abbr": abbr.get(x.away_id),
                     "color": color.get(x.away_id), "logo": logo.get(x.away_id),
                     "rank": int(rank.get(x.away_id, 0))},
            "pred_home": clean(x.pred_home, 1), "pred_away": clean(x.pred_away, 1),
            "pred_margin": clean(x.pred_margin, 1), "pred_total": clean(x.pred_total, 1),
            "pred_poss": clean(x.pred_poss, 1), "margin_sd": clean(x.sd, 1),
            "home_win_prob": clean(x.home_win_prob, 3),
            "market": {"home_spread": clean(x.home_spread, 1), "total": clean(x.total_line, 1),
                       "home_ml_prob": clean(x.home_ml_prob, 3), "books": x.books},
            "edges": {"spread": clean(x.spread_edge, 1), "home_cover_prob": clean(x.home_cover_prob, 3),
                      "total": clean(x.total_edge, 1), "over_prob": clean(x.over_prob, 3),
                      "ml": clean(x.ml_edge, 3)},
        })

    rating_rows = [{
        "rank": int(t["rank"]), "team_id": int(t.team_id), "team": t.team, "abbr": t.abbr,
        "color": t.color, "logo": t.logo, "games": int(t.games),
        "adj_o": round(t.adj_o, 1), "adj_d": round(t.adj_d, 1), "adj_em": round(t.adj_em, 1),
        "adj_t": round(t.adj_t, 1)} for _, t in tb.iterrows()]

    bt = json.loads((ROOT / "data" / "backtest_report.json").read_text())
    out = {
        "generated_at": now.isoformat(), "season": cur, "odds_live": odds_ok,
        "hca_pts": round(r.hca * 2 * r.mu_t / 100, 2),  # home-court in points
        "avg_eff": round(r.mu, 1), "avg_tempo": round(r.mu_t, 1),
        "backtest": bt["all"], "backtest_buckets": bt["buckets"],
        "games": game_rows, "ratings": rating_rows,
    }
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "latest.json").write_text(json.dumps(out, default=str))
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / "predictions_log.jsonl", "a") as f:
        for gr in game_rows:
            f.write(json.dumps({"logged_at": now.isoformat(), **gr}, default=str) + "\n")
    print(f"wrote {len(game_rows)} games, {len(rating_rows)} teams; HCA {out['hca_pts']} pts")


if __name__ == "__main__":
    main()
