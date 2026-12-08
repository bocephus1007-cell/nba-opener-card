#!/usr/bin/env python3
"""NBA rating engine, ported from the CBB engine (cbb_live.py) - v1, 12/8/2026.

Same core as CBB: ridge regression of opponent-adjusted offensive / defensive efficiency (pts per 100 poss)
and pace, with a home-court term, a prior = last season's ratings regressed toward average, and recency
weighting (half-life in days). Projects home spread, total, and both team totals.

NBA additions (v1):
  * schedule features per team: rest days, back-to-back, 3-in-4, miles travelled since last game,
    time zones crossed, Denver/Utah altitude for visitors
  * player availability: "missing value" = recent minutes x per-minute impact of regulars who sit
    (backtest uses the box score to see who sat - a stand-in for the pre-game injury report)
  * feature coefficients are learned on training seasons only and tested on later seasons

  python nba_model.py backtest      walk-forward daily projections for every game -> ../data/proj_backtest.csv + summary
  python nba_model.py tune          grid over K_PRIOR / REG / HL on the tuning seasons
  python nba_model.py today         ratings table + current ratings -> ../data/ratings_now.csv

Only numpy / pandas.  GUESS marks values picked by judgment, not fit.
"""
import os, sys, glob, math, itertools
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get('NBA_DATA', os.path.join(os.path.dirname(HERE), 'data'))
SEASONS = ['2022-23', '2023-24', '2024-25', '2025-26', '2026-27']
TUNE = ['2023-24']                      # tune K/REG/HL here (2022-23 is burn-in for the prior)
TRAIN = ['2023-24', '2024-25']          # learn schedule/availability coefficients here
TEST = ['2025-26', '2026-27']           # out-of-sample
K_PRIOR, REG = 6.0, 0.25                # tuned on 2023-24 (tune_results.csv)
HL, HL_T = 80.0, 20.0                   # half-life days: sides like long memory, totals like short (scoring drifts in-season)
MIN_GAMES = 5                           # don't score a team's game until it has this many this season (GUESS)

# arena lat, lon, UTC offset (standard time), altitude ft
ARENA = {
 'ATL': (33.757, -84.396, -5, 1050), 'BOS': (42.366, -71.062, -5, 20), 'BKN': (40.683, -73.975, -5, 30),
 'CHA': (35.225, -80.839, -5, 750), 'CHI': (41.881, -87.674, -6, 600), 'CLE': (41.497, -81.688, -5, 650),
 'DAL': (32.790, -96.810, -6, 430), 'DEN': (39.749, -105.008, -7, 5280), 'DET': (42.341, -83.055, -5, 600),
 'GSW': (37.768, -122.388, -8, 10), 'HOU': (29.751, -95.362, -6, 50), 'IND': (39.764, -86.156, -5, 715),
 'LAC': (33.945, -118.342, -8, 100), 'LAL': (34.043, -118.267, -8, 300), 'MEM': (35.138, -90.051, -6, 340),
 'MIA': (25.781, -80.188, -5, 10), 'MIL': (43.045, -87.917, -6, 620), 'MIN': (44.980, -93.276, -6, 830),
 'NOP': (29.949, -90.082, -6, 10), 'NYK': (40.751, -73.993, -5, 30), 'OKC': (35.463, -97.515, -6, 1200),
 'ORL': (28.539, -81.384, -5, 100), 'PHI': (39.901, -75.172, -5, 30), 'PHX': (33.446, -112.071, -7, 1100),
 'POR': (45.532, -122.667, -8, 50), 'SAC': (38.580, -121.500, -8, 30), 'SAS': (29.427, -98.438, -6, 650),
 'TOR': (43.643, -79.379, -5, 250), 'UTA': (40.768, -111.901, -7, 4300), 'WAS': (38.898, -77.021, -5, 50)}

def miles(a, b):
    (la1, lo1), (la2, lo2) = [(math.radians(x), math.radians(y)) for x, y in (a, b)]
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3959 * 2 * math.asin(math.sqrt(h))

# ---------------------------------------------------------------- load
def load_team():
    T = pd.concat([pd.read_csv(f).assign(season=os.path.basename(f)[5:12]) for f in sorted(glob.glob(os.path.join(DATA, 'team_*.csv')))])
    T = T[T.season.isin(SEASONS)].copy()
    T['home'] = T.MATCHUP.str.contains(' vs. ')
    T['opp'] = T.MATCHUP.str[-3:]
    T['date'] = pd.to_datetime(T.GAME_DATE)
    T['poss1'] = T.FGA - T.OREB + T.TOV + 0.44 * T.FTA
    O = T[['GAME_ID', 'TEAM_ABBREVIATION', 'PTS', 'poss1']].rename(columns={'TEAM_ABBREVIATION': 'opp', 'PTS': 'opts', 'poss1': 'oposs1'})
    G = T.merge(O, on=['GAME_ID', 'opp'])
    G['poss'] = (G.poss1 + G.oposs1) / 2
    G['poss48'] = G.poss * 240 / G.MIN.clip(lower=240)          # team MIN = player-minutes (240 regulation)
    G['ortg'] = 100 * G.PTS / G.poss
    G['loc'] = np.where(G.home, 1.0, -1.0)                       # TODO: NBA Cup Vegas / international games are neutral
    G = G.rename(columns={'TEAM_ABBREVIATION': 'team', 'GAME_ID': 'gid', 'PTS': 'pts'})
    return G.sort_values(['date', 'gid', 'home']).reset_index(drop=True)

# ---------------------------------------------------------------- schedule features (per team-game)
def schedule_feats(G):
    rows = []
    for (s, t), g in G.sort_values('date').groupby(['season', 'team']):
        last_d, last_site = None, None; dates = []
        for r in g.itertuples():
            site = t if r.home else r.opp
            rest = 7 if last_d is None else min((r.date - last_d).days - 1, 7)
            mi = 0.0 if last_site is None else miles(ARENA[last_site][:2], ARENA[site][:2])
            tz = 0 if last_site is None else ARENA[site][2] - ARENA[last_site][2]
            dates.append(r.date)
            n4 = sum((r.date - d).days <= 3 for d in dates)       # games in the 4-day window ending today (incl. today)
            rows.append(dict(gid=r.gid, team=t, rest=rest, b2b=int(rest == 0), g3in4=int(n4 >= 3), miles=mi,
                             tzshift=tz, alt=int((not r.home) and site in ('DEN', 'UTA'))))
            last_d, last_site = r.date, site
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- player availability
def availability(G, look=15, min_mpg=15):
    """For each team-game, regulars (>= min_mpg over the team's last `look` games) who did NOT play:
      miss_min = their recent minutes per game
      miss_gs  = sum of mpg x (Game Score per minute - 0.30)   (GUESS: 0.30/min ~ replacement level)
      miss_val = sum of mpg x shrunk on-court +/- per minute
    The backtest uses the box score to see who sat - a stand-in for the pre-game injury report.
    Live use needs the injury report instead (TODO)."""
    fs = sorted(glob.glob(os.path.join(DATA, 'player_*.csv')))
    if not fs: return None
    cols = ['PLAYER_ID', 'TEAM_ABBREVIATION', 'GAME_ID', 'MIN', 'PLUS_MINUS', 'PTS', 'FGM', 'FGA', 'FTM', 'FTA', 'OREB', 'DREB', 'STL', 'AST', 'BLK', 'PF', 'TOV']
    P = pd.concat([pd.read_csv(f, usecols=cols) for f in fs]).rename(columns={'TEAM_ABBREVIATION': 'team', 'GAME_ID': 'gid'}).fillna(0)
    P['gs'] = (P.PTS + 0.4 * P.FGM - 0.7 * P.FGA - 0.4 * (P.FTA - P.FTM) + 0.7 * P.OREB + 0.3 * P.DREB + P.STL + 0.7 * P.AST
               + 0.7 * P.BLK - 0.4 * P.PF - P.TOV)
    P = P[P.MIN > 0]
    out = []
    for t, g in G.sort_values('date').groupby('team'):
        gids = list(g.gid); byg = {k: v for k, v in P[P.team == t].groupby('gid')}
        for i, gid in enumerate(gids):
            prev = [x for x in gids[max(0, i - look):i] if x in byg]
            if len(prev) < 3: out.append(dict(gid=gid, team=t, miss_min=0.0, miss_gs=0.0, miss_val=0.0)); continue
            H = pd.concat([byg[x] for x in prev]); n = len(prev)
            a = H.groupby('PLAYER_ID').agg(m=('MIN', 'sum'), pm=('PLUS_MINUS', 'sum'), gs=('gs', 'sum'))
            a['mpg'] = a.m / n; a['imp'] = a.pm / (a.m + 300); a['gpm'] = (a.gs + 0.30 * 100) / (a.m + 100) - 0.30   # shrink 100 min
            now = set(byg[gid].PLAYER_ID) if gid in byg else set()
            miss = a[(a.mpg >= min_mpg) & ~a.index.isin(now)]
            out.append(dict(gid=gid, team=t, miss_min=miss.mpg.sum(), miss_gs=(miss.mpg * miss.gpm).sum(), miss_val=(miss.mpg * miss.imp).sum()))
    return pd.DataFrame(out)

# ---------------------------------------------------------------- ratings (same ridge as CBB)
def fit(G, teams, prior, w, K):
    idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
    ti = G.team.map(idx).values; oi = G.opp.map(idx).values; m = len(G); r = np.arange(m)
    X = np.zeros((m, 2 * n + 1)); X[r, ti] = 1; X[r, n + oi] = 1; X[:, 2 * n] = G['loc'].values
    mu = np.average(G.ortg, weights=w); y = G.ortg.values - mu
    XtW = X.T * w; A = XtW @ X; b = XtW @ y
    pen = np.r_[np.full(2 * n, K), 1e-6]; A[np.diag_indices_from(A)] += pen
    b += pen * np.r_[prior.O.reindex(teams).values, prior.D.reindex(teams).values, 0]
    sol = np.linalg.solve(A, b)
    Xt = np.zeros((m, n)); Xt[r, ti] += 1; Xt[r, oi] += 1
    mup = np.average(G.poss48, weights=w); yt = G.poss48.values - mup
    At = (Xt.T * w) @ Xt; At[np.diag_indices_from(At)] += K
    solt = np.linalg.solve(At, (Xt.T * w) @ yt + K * prior['T'].reindex(teams).values)
    return pd.DataFrame({'O': sol[:n], 'D': sol[n:2 * n], 'T': solt}, index=teams), mu, mup, sol[2 * n]

def project(R, mu, mup, h, H, A):
    poss = mup + R['T'][H] + R['T'][A]
    ph = (mu + R.O[H] + R.D[A] + h) * poss / 100; pa = (mu + R.O[A] + R.D[H] - h) * poss / 100
    return ph, pa, poss

def walk_forward(G, K=K_PRIOR, reg=REG, hl=HL, seasons=None, hl_t=None):
    """Refit before every game day using only earlier games; return one row per game (home perspective)."""
    out, prev = [], None
    for s in SEASONS:
        S = G[G.season == s]
        if S.empty: break
        teams = sorted(set(S.team))
        prior = (prev * (1 - reg)).reindex(teams).fillna(0.0) if prev is not None else pd.DataFrame(0.0, index=teams, columns=['O', 'D', 'T'])
        if prev is not None and (seasons is None or s in seasons):
            Hm = S[S.home]
            for d, day in Hm.groupby('date'):
                past = S[S.date < d]
                if len(past) < 60: continue                             # first week: too few games
                w = 0.5 ** ((d - past.date).dt.days.values / hl)
                R, mu, mup, h = fit(past, teams, prior, w, K)
                if hl_t and hl_t != hl: R2, mu2, mup2, h2 = fit(past, teams, prior, 0.5 ** ((d - past.date).dt.days.values / hl_t), K)
                cnt = past.team.value_counts()
                for r in day.itertuples():
                    ph, pa, poss = project(R, mu, mup, h, r.team, r.opp)
                    if hl_t and hl_t != hl:                                # side from long memory, total from short
                        qh, qa, poss = project(R2, mu2, mup2, h2, r.team, r.opp); sp, tt = pa - ph, qh + qa
                        ph, pa = (tt - sp) / 2, (tt + sp) / 2
                    out.append(dict(season=s, date=d, gid=r.gid, home=r.team, away=r.opp, stype=r.SEASON_TYPE,
                                    p_home=ph, p_away=pa, p_poss=poss, h=h,
                                    a_home=r.pts, a_away=r.opts, a_poss=r.poss48,
                                    ng=min(cnt.get(r.team, 0), cnt.get(r.opp, 0))))
        prev = fit(S, teams, prior, np.ones(len(S)), K)[0]
    P = pd.DataFrame(out)
    P['p_spread'] = P.p_away - P.p_home; P['p_total'] = P.p_home + P.p_away     # spread in home-line convention (neg = home fav)
    P['a_margin'] = P.a_home - P.a_away; P['a_total'] = P.a_home + P.a_away
    return P

def err(P):
    e1 = (-P.p_spread) - P.a_margin; e2 = P.p_total - P.a_total
    return dict(n=len(P), mae_side=e1.abs().mean(), mae_total=e2.abs().mean(), bias_total=e2.mean(),
                mae_tt=pd.concat([P.p_home - P.a_home, P.p_away - P.a_away]).abs().mean())

# ---------------------------------------------------------------- adjustments
FEATS = ['rest_d', 'b2b_h', 'b2b_a', 'g3in4_h', 'g3in4_a', 'miles_a', 'tz_a', 'alt_a', 'miss_h', 'miss_a']
MISS = os.environ.get('NBA_MISS', 'miss_gs')   # which availability measure feeds miss_h / miss_a

def add_feats(P, G):
    F = schedule_feats(G); A = availability(G)
    if A is not None: F = F.merge(A, on=['gid', 'team'], how='left')
    else: F['miss_min'] = 0.0; F['miss_gs'] = 0.0; F['miss_val'] = 0.0
    h = F.add_suffix('_h').rename(columns={'gid_h': 'gid', 'team_h': 'home'})
    a = F.add_suffix('_a').rename(columns={'gid_a': 'gid', 'team_a': 'away'})
    P = P.merge(h, on=['gid', 'home'], how='left').merge(a, on=['gid', 'away'], how='left')
    P['rest_d'] = P.rest_h.clip(upper=3) - P.rest_a.clip(upper=3)
    P['miles_a'] = P.miles_a / 1000; P['tz_a'] = P.tzshift_a.abs()
    P['miss_h'] = P[MISS + '_h']; P['miss_a'] = P[MISS + '_a']
    return P

def learn_adj(P, train, ridge=5.0):
    """Linear corrections to home margin and to total, fit on residuals of the training seasons."""
    T = P[P.season.isin(train)].dropna(subset=FEATS)
    X = T[FEATS].values; I = np.eye(len(FEATS)) * ridge
    rm = T.a_margin - (-T.p_spread); rt = T.a_total - T.p_total
    bm = np.linalg.solve(X.T @ X + I, X.T @ (rm - rm.mean())); bt = np.linalg.solve(X.T @ X + I, X.T @ (rt - rt.mean()))
    return pd.DataFrame({'margin': bm, 'total': bt}, index=FEATS)

def apply_adj(P, C):
    X = P[FEATS].fillna(0).values; dm = X @ C.margin.values; dt_ = X @ C.total.values
    P = P.copy(); P['adj_spread'] = P.p_spread - dm; P['adj_total'] = P.p_total + dt_
    P['adj_home'] = (P.adj_total - P.adj_spread) / 2; P['adj_away'] = (P.adj_total + P.adj_spread) / 2
    return P

# ---------------------------------------------------------------- commands
def cmd_tune():
    G = load_team(); res = []
    for K, reg, hl in itertools.product([1.5, 3, 6, 12], [0.25, 0.4, 0.55], [20, 40, 80]):
        P = walk_forward(G, K, reg, hl, seasons=TUNE); P = P[P.ng >= MIN_GAMES]
        e = err(P); res.append(dict(K=K, REG=reg, HL=hl, **e)); print(res[-1])
    R = pd.DataFrame(res).sort_values('mae_side'); R.to_csv(os.path.join(DATA, 'tune_results.csv'), index=False); print(R.head(10))

def cmd_backtest():
    G = load_team(); P = walk_forward(G, hl_t=HL_T); P = P[P.ng >= MIN_GAMES]
    P = add_feats(P, G); C = learn_adj(P, TRAIN); P = apply_adj(P, C)
    print('adjustment coefficients (learned on', TRAIN, ')\n', C.round(3))
    for s, g in P.groupby('season'):
        base = err(g); adj = err(g.assign(p_spread=g.adj_spread, p_total=g.adj_total, p_home=g.adj_home, p_away=g.adj_away))
        print(s, 'base', {k: round(v, 2) for k, v in base.items()}, '| adj', {k: round(v, 2) for k, v in adj.items()})
    P.to_csv(os.path.join(DATA, 'proj_backtest.csv'), index=False); C.to_csv(os.path.join(DATA, 'adj_coefs.csv'))

def cmd_today():
    G = load_team(); prev = None
    for s in SEASONS:
        S = G[G.season == s]
        if S.empty: break
        teams = sorted(set(S.team)); prior = (prev * (1 - REG)).reindex(teams).fillna(0.0) if prev is not None else pd.DataFrame(0.0, index=teams, columns=['O', 'D', 'T'])
        w = 0.5 ** ((S.date.max() - S.date).dt.days.values / HL) if s == SEASONS[-1] else np.ones(len(S))
        R, mu, mup, h = fit(S, teams, prior, w, K_PRIOR); prev = R
    R = R.assign(net=R.O - R.D, pace=mup + 2 * R['T']).sort_values('net', ascending=False)
    R.round(2).to_csv(os.path.join(DATA, 'ratings_now.csv')); print(f'mu {mu:.1f}  pace {mup:.1f}  home {2*h:.2f} pts/100\n', R.round(2))

if __name__ == '__main__':
    {'tune': cmd_tune, 'backtest': cmd_backtest, 'today': cmd_today}[sys.argv[1] if len(sys.argv) > 1 else 'backtest']()
