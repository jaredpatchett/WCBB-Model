"""
Women's CBB ratings engine.

Opponent-adjusted efficiency ratings (KenPom / Torvik style), fit as a
weighted ridge regression that shrinks each team toward a preseason prior:

  points per 100 poss  =  mu + OFF[offense] + DEF[defense] + HCA * loc
  possessions          =  mu_t + TEMPO[home] + TEMPO[away]

  OFF  > 0  = better than average offense
  DEF  < 0  = better than average defense (fewer points allowed)
  loc  = +1 home offense, -1 away offense, 0 neutral

Prior = last season's final rating * REGRESS (new teams start at 0).
`lam` = how many "games" of weight the prior is worth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

NON_D1_ID = -1


@dataclass
class Params:
    lam: float = 3.0            # prior strength, in pseudo-games per team (tuned)
    regress: float = 0.9        # share of last season's rating carried over (tuned)
    halflife: float | None = None  # days; None = no recency decay
    blowout_start: float = 999.0  # off: discounting blowouts undersold elite teams vs closing lines
    blowout_scale: float = 25.0  # weight = 1 / (1 + (|m|-start)/scale)
    hca_prior: float = 3.0      # pts/100 poss for home offense (fit, lightly shrunk)
    mult: bool = False          # multiplicative efficiency (fit on log PPP) - compounds in mismatches
    stretch: float = 0.0        # extra margin per point of projected margin beyond stretch_from
    stretch_from: float = 10.0


@dataclass
class Ratings:
    teams: np.ndarray
    off: np.ndarray
    deff: np.ndarray
    tempo: np.ndarray
    mu: float
    mu_t: float
    hca: float
    games: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mult: bool = False
    stretch: float = 0.0
    stretch_from: float = 10.0

    def idx(self):
        return {t: i for i, t in enumerate(self.teams)}

    def table(self) -> pd.DataFrame:
        f = np.exp if self.mult else (lambda v: v)
        df = pd.DataFrame({
            "team_id": self.teams, "adj_o": f(self.mu + self.off), "adj_d": f(self.mu + self.deff),
            "adj_t": self.mu_t + self.tempo, "games": self.games})
        df["adj_em"] = df.adj_o - df.adj_d
        df = df[df.team_id != NON_D1_ID].sort_values("adj_em", ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
        return df.reset_index(drop=True)

    def predict(self, home_id, away_id, neutral):
        ix = self.idx()
        default = ix.get(NON_D1_ID)

        def look(arr, ids):
            out = np.zeros(len(ids))
            for k, t in enumerate(ids):
                j = ix.get(t, default)
                out[k] = arr[j] if j is not None else 0.0
            return out

        home_id, away_id = np.asarray(home_id), np.asarray(away_id)
        loc = 1.0 - np.asarray(neutral, dtype=float)
        oh, oa = look(self.off, home_id), look(self.off, away_id)
        dh, da = look(self.deff, home_id), look(self.deff, away_id)
        th, ta = look(self.tempo, home_id), look(self.tempo, away_id)
        poss = self.mu_t + th + ta
        eff_h = self.mu + oh + da + self.hca * loc
        eff_a = self.mu + oa + dh - self.hca * loc
        if self.mult:
            eff_h, eff_a = np.exp(eff_h), np.exp(eff_a)
        pts_h, pts_a = eff_h * poss / 100, eff_a * poss / 100
        if self.stretch:
            m = pts_h - pts_a
            extra = self.stretch * np.sign(m) * np.clip(np.abs(m) - self.stretch_from, 0, None)
            pts_h, pts_a = pts_h + extra / 2, pts_a - extra / 2
        return pd.DataFrame({"pred_home": pts_h, "pred_away": pts_a,
                             "pred_margin": pts_h - pts_a, "pred_total": pts_h + pts_a,
                             "pred_poss": poss})


def _weights(g: pd.DataFrame, asof: pd.Timestamp, p: Params) -> np.ndarray:
    w = np.ones(len(g))
    if p.halflife:
        days = (asof - g.game_date).dt.days.to_numpy()
        w *= 0.5 ** (days / p.halflife)
    m = np.abs(g.home_pts.to_numpy() - g.away_pts.to_numpy())
    extra = np.clip(m - p.blowout_start, 0, None)
    w *= 1.0 / (1.0 + extra / p.blowout_scale)
    return w


def fit(g: pd.DataFrame, p: Params, prior: Ratings | None = None,
        asof: pd.Timestamp | None = None) -> Ratings:
    """Fit ratings on completed games g (one season, home/away rows)."""
    teams = np.array(sorted(set(g.home_id) | set(g.away_id)
                            | (set(prior.teams) if prior is not None else set())))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    asof = asof if asof is not None else g.game_date.max() + pd.Timedelta(days=1)

    # priors
    po = np.zeros(n); pd_ = np.zeros(n); pt = np.zeros(n)
    if prior is not None:
        pix = prior.idx()
        for t, i in ix.items():
            j = pix.get(t)
            if j is not None:
                po[i] = p.regress * prior.off[j]
                pd_[i] = p.regress * prior.deff[j]
                pt[i] = 0.8 * prior.tempo[j]
    mu_prior = prior.mu if prior is not None else (np.log(98.0) if p.mult else 98.0)
    hca0 = np.log(1 + p.hca_prior / 95) if p.mult else p.hca_prior
    kw = dict(mult=p.mult, stretch=p.stretch, stretch_from=p.stretch_from)
    mu_t_prior = prior.mu_t if prior is not None else 70.0

    if len(g) == 0:
        return Ratings(teams, po, pd_, pt, mu_prior, mu_t_prior, hca0, np.zeros(n), **kw)

    hi = g.home_id.map(ix).to_numpy(); ai = g.away_id.map(ix).to_numpy()
    loc = 1.0 - g.neutral.to_numpy(dtype=float)
    poss = g.poss.to_numpy()
    w = _weights(g, asof, p)
    m = len(g)

    # ---------- efficiency: 2 rows per game ----------
    y = np.concatenate([100 * g.home_pts.to_numpy() / poss, 100 * g.away_pts.to_numpy() / poss])
    if p.mult:
        y = np.log(np.clip(y, 20, None))
    ww = np.concatenate([w, w])
    off_i = np.concatenate([hi, ai]); def_i = np.concatenate([ai, hi])
    lcol = np.concatenate([loc, -loc])
    mu = float(np.average(y, weights=ww))
    rows = np.arange(2 * m)
    X = sparse.csr_matrix(
        (np.concatenate([np.ones(2 * m), np.ones(2 * m), lcol]),
         (np.concatenate([rows, rows, rows]),
          np.concatenate([off_i, n + def_i, np.full(2 * m, 2 * n)]))),
        shape=(2 * m, 2 * n + 1))
    prior_vec = np.concatenate([po, pd_, [hca0]])
    r = y - mu - X @ prior_vec
    XtW = X.T.multiply(ww)
    A = (XtW @ X).toarray()
    reg = np.full(2 * n + 1, p.lam); reg[-1] = 50.0  # HCA: lightly shrunk
    A[np.diag_indices_from(A)] += reg
    b = np.linalg.solve(A, XtW @ r) + prior_vec
    off, deff, hca = b[:n], b[n:2 * n], b[-1]
    # re-center so average D1 team = 0 on both sides
    off_c, def_c = off.mean(), deff.mean()
    off, deff, mu = off - off_c, deff - def_c, mu + off_c + def_c

    # ---------- tempo: 1 row per game ----------
    rows = np.arange(m)
    Xt = sparse.csr_matrix((np.ones(2 * m), (np.concatenate([rows, rows]),
                                             np.concatenate([hi, ai]))), shape=(m, n))
    mu_t = float(np.average(poss, weights=w))
    rt = poss - mu_t - Xt @ pt
    XtWt = Xt.T.multiply(w)
    At = (XtWt @ Xt).toarray()
    At[np.diag_indices_from(At)] += p.lam
    tempo = np.linalg.solve(At, XtWt @ rt) + pt
    tempo -= tempo.mean()

    gp = np.bincount(np.concatenate([hi, ai]), minlength=n)
    return Ratings(teams, off, deff, tempo, mu, mu_t, float(hca), gp, **kw)


def season_final(games: pd.DataFrame, season: int, p: Params, cache: dict) -> Ratings | None:
    """Full-season ratings for `season`, chained through priors from earlier seasons."""
    if season in cache:
        return cache[season]
    g = games[games.season == season]
    if g.empty:
        return None
    prior = season_final(games, season - 1, p, cache)
    r = fit(g, p, prior)
    cache[season] = r
    return r
