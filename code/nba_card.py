#!/usr/bin/env python3
"""NBA OPENER CARD - daily totals-edge card (paper tracking). Started 12/8/2026.

RULE (backtest, see "NBA engine v1 - notes.md"): model total differs from the OPENING total by 6+ points -> bet toward the model.
  2015-16..2021-22 (out of sample): 367-286 (56.2%) vs open, 49.4% vs close
  2022-23..2026-27 (SBR median openers): 226-146 (60.8%) vs open
  The total moves ~5 pts toward the model by tip, so the edge lives at the opener: bet as soon as totals post.
RULE 2 (added 12/8/2026, Bo): home team has 2+ more days of rest than the visitor (rest capped at 3) -> bet HOME spread.
  2015-22: 54.2% vs open / 51.7% vs close;  2022-26: 55.9% vs open / 56.5% vs close.
New plays trigger an alert (Windows pop-up + 'NBA NEW PLAYS.txt') unless --no-alert.

  python nba_card.py            refresh this season's box scores, refit, pull lines, write card, log + grade ledger
  python nba_card.py --fast     skip the box-score refresh (e.g. a second line sweep the same day)

Run it soon after openers post (evening before / early morning) and again later; the FIRST line we see for a game
is stored as its opener (data/nba_openers.csv). Plays are flagged against the CURRENT number (what you can bet),
with the opener shown next to it.

Outputs (NBA pull folder):  NBA CARD - latest.txt / .csv,  data/nba_ledger.csv,  data/snaps/oddsapi_nba_*.json
The Odds API key is read from Odds-api.docx in the Weekly ATS folder (never printed or copied), as in cbb_live.py.
Needs numpy, pandas, python-docx.
"""
import os, sys, re, json, glob, subprocess, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
DATA = os.environ.get('NBA_DATA', os.path.join(BASE, 'data')); os.makedirs(os.path.join(DATA, 'snaps'), exist_ok=True)
KEYDIR = os.environ.get('NBA_KEYDIR', os.path.dirname(BASE))           # ...\Weekly ATS (In-Season)
sys.path.insert(0, HERE)
import nba_model as M, nba_pull
TZ = 'America/Chicago'
TOTAL_EDGE = 6.0          # play threshold (backtest)
LOOK_H = 40               # card covers games tipping in the next N hours
FAST = '--fast' in sys.argv
BOOKS = 'draftkings,fanduel,betmgm,williamhill_us,betrivers,bovada,betonlineag,espnbet,fanatics,pinnacle'
OPENERS = os.path.join(DATA, 'nba_openers.csv'); LEDGER = os.path.join(DATA, 'nba_ledger.csv')
LCOLS = ['event_id', 'market', 'tip_ct', 'game', 'home', 'away', 'pick', 'model_line', 'open_line', 'flag_time_ct', 'bet_at', 'edge_at_bet',
         'rest_home', 'rest_away', 'home_pts', 'away_pts', 'res_open', 'res_bet', 'status']
ALERT = '--no-alert' not in sys.argv

def now_ct():
    return pd.Timestamp(os.environ['NBA_NOW']).tz_localize(TZ) if os.environ.get('NBA_NOW') else pd.Timestamp.now(tz=TZ)

def odds_key():
    if os.environ.get('ODDS_API_KEY'): return os.environ['ODDS_API_KEY'].strip()      # cloud (GitHub secret)
    import docx
    f = glob.glob(os.path.join(KEYDIR, '[Oo]dds-api.doc*'))[0]
    d = docx.Document(f); t = ' '.join(p.text for p in d.paragraphs) + ' ' + ' '.join(c.text for tb in d.tables for r in tb.rows for c in r.cells)
    return re.findall(r'\b[a-f0-9]{32}\b', t, re.I)[0]

def pull_odds():
    """One Odds API call (spreads + totals, US books). Returns snapshot path."""
    if os.environ.get('NBA_SNAP'): return os.environ['NBA_SNAP']             # testing: use a saved snapshot
    f = os.path.join(DATA, 'snaps', 'oddsapi_nba_' + now_ct().strftime('%Y%m%d_%H%M') + '.json')
    url = (f'https://api.the-odds-api.com/v4/sports/basketball_nba/odds?apiKey={odds_key()}&regions=us'
           f'&markets=spreads,totals&oddsFormat=american&bookmakers={BOOKS}')
    code = subprocess.run(['curl', '-s', '-m', '60', '-o', f, '-w', '%{http_code}', url], capture_output=True, text=True).stdout
    if code != '200': raise SystemExit(f'Odds API request failed (HTTP {code})')
    return f

def parse_odds(f, names):
    rows = []
    for e in json.load(open(f)):
        H, A = names.get(e['home_team']), names.get(e['away_team'])
        if not H or not A: print('  unmapped team name:', e['home_team'], e['away_team']); continue
        sp, tot = [], []
        for bk in e.get('bookmakers', []):
            for mk in bk['markets']:
                o = {x['name']: x for x in mk['outcomes']}
                if mk['key'] == 'spreads' and e['home_team'] in o: sp.append(o[e['home_team']]['point'])
                if mk['key'] == 'totals' and 'Over' in o: tot.append(o['Over']['point'])
        rows.append(dict(event_id=e['id'], tip=pd.Timestamp(e['commence_time']).tz_convert(TZ), home=H, away=A,
                         cur_spread=float(np.median(sp)) if sp else np.nan, cur_total=float(np.median(tot)) if tot else np.nan,
                         nbooks=len(e.get('bookmakers', []))))
    return pd.DataFrame(rows)

def team_names():
    T = pd.concat([pd.read_csv(f, usecols=['TEAM_ABBREVIATION', 'TEAM_NAME']) for f in glob.glob(os.path.join(DATA, 'team_*.csv'))]).drop_duplicates()
    m = dict(zip(T.TEAM_NAME, T.TEAM_ABBREVIATION)); m.update({'Los Angeles Clippers': 'LAC', 'LA Clippers': 'LAC'}); return m

def ratings(G):
    """Ratings as of now: prior chain over earlier seasons, then recency-weighted fits on this season (long HL for sides, short for totals)."""
    prev = None
    for s in M.SEASONS:
        S = G[G.season == s]
        if S.empty: break
        teams = sorted(set(S.team))
        prior = (prev * (1 - M.REG)).reindex(teams).fillna(0.0) if prev is not None else pd.DataFrame(0.0, index=teams, columns=['O', 'D', 'T'])
        if s == M.SEASONS[-1]:
            age = (now_ct().tz_localize(None).normalize() - S.date).dt.days.values
            side = M.fit(S, teams, prior, 0.5 ** (age / M.HL), M.K_PRIOR); tot = M.fit(S, teams, prior, 0.5 ** (age / M.HL_T), M.K_PRIOR)
            return side, tot, str(S.date.max().date()), S.team.value_counts()
        prev = M.fit(S, teams, prior, np.ones(len(S)), M.K_PRIOR)[0]

def openers(L):
    O = pd.read_csv(OPENERS) if os.path.exists(OPENERS) else pd.DataFrame(columns=['event_id', 'open_total', 'open_spread', 'first_seen_ct'])
    new = L[~L.event_id.isin(O.event_id) & L.cur_total.notna()]
    if len(new):
        O = pd.concat([O, pd.DataFrame(dict(event_id=new.event_id, open_total=new.cur_total, open_spread=new.cur_spread,
                                            first_seen_ct=now_ct().strftime('%Y-%m-%d %H:%M')))])
        O.to_csv(OPENERS, index=False)
    return L.merge(O, on='event_id', how='left')

def grade(Lg, G):
    fin = G[G.home].assign(day=G.date.dt.strftime('%Y-%m-%d'))
    fin = {(r.day, r.team, r.opp): (r.pts, r.opts) for r in fin.itertuples()}
    for i, r in Lg.iterrows():
        if r.status == 'graded': continue
        sc = fin.get((str(r.tip_ct)[:10], r.home, r.away))
        if sc is None: continue
        hp, ap = sc
        if r.market == 'TOTAL':
            res = lambda line: '' if pd.isna(line) or line == '' else ('P' if hp + ap == float(line) else 'W' if (hp + ap > float(line)) == (r.pick == 'OVER') else 'L')
        else:   # SIDE: pick = team; line = home spread
            def res(line):
                if pd.isna(line) or line == '': return ''
                c = hp - ap + float(line); c = c if r.pick == r.home else -c
                return 'P' if c == 0 else 'W' if c > 0 else 'L'
        Lg.loc[i, ['home_pts', 'away_pts', 'res_open', 'res_bet', 'status']] = [hp, ap, res(r.open_line), res(r.bet_at), 'graded']
    return Lg

def alert(msgs):
    """Windows pop-up (built-in, no installs) + a text file. Silently skipped on non-Windows."""
    txt = '\n'.join(msgs)
    open(os.path.join(BASE, 'NBA NEW PLAYS.txt'), 'a', encoding='utf-8').write(f'--- {now_ct():%m/%d %I:%M %p} CT\n{txt}\n')
    topic = os.environ.get('NTFY_TOPIC')
    if topic:                                                                 # phone push via ntfy.sh
        import urllib.request
        req = urllib.request.Request(f'https://ntfy.sh/{topic}', data=txt.encode('utf-8'), method='POST',
                                     headers={'Title': f'NBA: {len(msgs)} new play(s)', 'Priority': 'high', 'Tags': 'basketball'})
        try: urllib.request.urlopen(req, timeout=20)
        except Exception as e: print('ntfy push failed:', e)
    if os.name != 'nt': return
    body = txt.replace("'", "").replace('\n', ' | ')[:250]
    ps = ("Add-Type -AssemblyName System.Windows.Forms; $n = New-Object System.Windows.Forms.NotifyIcon; "
          "$n.Icon = [System.Drawing.SystemIcons]::Information; $n.Visible = $true; "
          f"$n.ShowBalloonTip(30000, 'NBA new plays', '{body}', 'Info'); Start-Sleep -Seconds 30; $n.Dispose()")
    subprocess.Popen(['powershell', '-NoProfile', '-WindowStyle', 'Hidden', '-Command', ps])

LAST = os.path.join(DATA, 'last_odds_pull.txt')
def too_soon():
    """Cloud: GitHub drops many scheduled runs, so the workflow fires every 20 min and we pull odds at most every NBA_MIN_GAP_MIN."""
    gap = float(os.environ.get('NBA_MIN_GAP_MIN', 0) or 0)
    if not gap or not os.path.exists(LAST) or os.environ.get('GITHUB_EVENT_NAME') == 'workflow_dispatch': return False
    return (now_ct() - pd.Timestamp(open(LAST).read().strip())).total_seconds() < gap * 60

def main():
    if too_soon(): print('Last odds pull was under NBA_MIN_GAP_MIN minutes ago: skipping this run.'); return
    if not FAST:
        if os.environ.get('NBA_BOX_SOURCE') == 'espn':                      # cloud: stats.nba.com blocks datacenter IPs
            import espn_update; espn_update.update(DATA)
        else: nba_pull.pull(nba_pull.CURRENT)
    G = M.load_team()
    (Rs, mu, mup, h), (Rt, mut, mupt, ht), asof, cnt = ratings(G)
    L = openers(parse_odds(pull_odds(), team_names())); open(LAST, 'w').write(now_ct().isoformat())
    NOW = now_ct(); L = L[(L.tip > NOW - pd.Timedelta(minutes=5)) & (L.tip < NOW + pd.Timedelta(hours=LOOK_H))].sort_values('tip')
    rows = []
    for r in L.itertuples():
        sh, sa, _ = M.project(Rs, mu, mup, h, r.home, r.away); th, ta, _ = M.project(Rt, mut, mupt, ht, r.home, r.away)
        msp, mtot = sa - sh, th + ta
        day = r.tip.tz_localize(None).normalize()
        prior_g = G[G.date < day].groupby('team').date.max()
        rest = {t: min(max((day - prior_g[t]).days - 1, 0), 7) if t in prior_g else 7 for t in (r.home, r.away)}
        rd = min(rest[r.home], 3) - min(rest[r.away], 3)
        rest_flag = 'REST+2 HOME' if rd >= 2 else ('REST+2 AWAY' if rd <= -2 else '')
        e_cur, e_open = mtot - r.cur_total, mtot - r.open_total
        play = abs(e_cur) >= TOTAL_EDGE and pd.notna(r.cur_total)
        rows.append(dict(event_id=r.event_id, tip_ct=r.tip.strftime('%Y-%m-%d %H:%M'), game=f'{r.away} @ {r.home}', home=r.home, away=r.away,
                         model_total=round(mtot, 1), open_total=r.open_total, cur_total=r.cur_total, edge_cur=round(e_cur, 1), edge_open=round(e_open, 1),
                         pick=('OVER' if e_cur > 0 else 'UNDER') if play else '',
                         model_home_tt=round((mtot - msp) / 2, 1), model_away_tt=round((mtot + msp) / 2, 1),
                         model_spread=round(msp, 1), open_spread=r.open_spread, cur_spread=r.cur_spread,
                         rest_home=rest[r.home], rest_away=rest[r.away], b2b=','.join(t for t in (r.away, r.home) if rest[t] == 0),
                         rest_flag=rest_flag, games_min=min(cnt.get(r.home, 0), cnt.get(r.away, 0))))
    C = pd.DataFrame(rows)
    Lg = pd.read_csv(LEDGER) if os.path.exists(LEDGER) else pd.DataFrame(columns=LCOLS)
    if 'market' not in Lg: Lg = pd.DataFrame(columns=LCOLS)            # old (pre-12/8 PM) empty ledger format
    Lg = Lg.astype({c: object for c in ('res_open', 'res_bet', 'status', 'pick', 'market')})
    seen = set(zip(Lg.event_id, Lg.market)); new = []
    if len(C):
        for r in C.itertuples():
            base = dict(event_id=r.event_id, tip_ct=r.tip_ct, game=r.game, home=r.home, away=r.away, flag_time_ct=NOW.strftime('%Y-%m-%d %H:%M'),
                        rest_home=r.rest_home, rest_away=r.rest_away, home_pts=np.nan, away_pts=np.nan, res_open='', res_bet='', status='open')
            if r.pick and (r.event_id, 'TOTAL') not in seen:
                Lg.loc[len(Lg)] = dict(base, market='TOTAL', pick=r.pick, model_line=r.model_total, open_line=r.open_total, bet_at=r.cur_total, edge_at_bet=r.edge_cur)
                new.append(f'{r.game} {r.pick} {r.cur_total:g} (model {r.model_total:.1f}, tip {r.tip_ct[11:]} CT)')
            if r.rest_flag == 'REST+2 HOME' and pd.notna(r.cur_spread) and (r.event_id, 'SIDE') not in seen:
                Lg.loc[len(Lg)] = dict(base, market='SIDE', pick=r.home, model_line=r.model_spread, open_line=r.open_spread, bet_at=r.cur_spread,
                                       edge_at_bet=round(r.cur_spread - r.model_spread, 1))
                new.append(f'{r.game} {r.home} {r.cur_spread:+g} (rest {r.rest_away}-{r.rest_home}, tip {r.tip_ct[11:]} CT)')
    if new and ALERT: alert(new)
    Lg = grade(Lg, G); Lg.to_csv(LEDGER, index=False)
    out = os.path.join(BASE, 'NBA CARD - latest')
    if len(C): C.to_csv(out + '.csv', index=False)
    g = Lg[Lg.status == 'graded']
    recs = lambda d, col: f"{(d[col] == 'W').sum()}-{(d[col] == 'L').sum()}-{(d[col] == 'P').sum()}"
    lines = [f'NBA OPENER CARD - run {NOW:%a %m/%d %I:%M %p} CT | ratings thru {asof} | {len(C)} games in next {LOOK_H}h',
             f'Plays: (1) |model total - line| >= {TOTAL_EDGE:.0f} -> toward model  (2) home 2+ more days rest -> home spread. Edges live at the OPENER: bet early.',
             *[f'Ledger {mk}: {len(g[g.market == mk])} graded | vs bet-at {recs(g[g.market == mk], "res_bet")} | vs opener {recs(g[g.market == mk], "res_open")} | {int(((Lg.market == mk) & (Lg.status != "graded")).sum())} pending'
               for mk in ('TOTAL', 'SIDE')], '']
    if len(C) == 0: lines.append('No NBA games with lines in the window.')
    else:
        P = C[C.pick != '']
        R2 = C[C.rest_flag == 'REST+2 HOME']
        lines.append('REST PLAYS (home spread)' if len(R2) else 'REST PLAYS: none')
        for r in R2.itertuples():
            lines.append(f'  {r.tip_ct[5:]}  {r.game:<12} {r.home} {r.cur_spread:+.1f}  (opener {r.open_spread:+.1f}; rest away {r.rest_away} / home {r.rest_home}; model {r.model_spread:+.1f})')
        lines += ['', 'TOTAL PLAYS' if len(P) else 'TOTAL PLAYS: none at 6+ right now']
        for r in P.itertuples():
            lines.append(f'  {r.tip_ct[5:]}  {r.game:<12} {r.pick:<5} {r.cur_total:>6.1f}  (model {r.model_total:.1f}, edge {r.edge_cur:+.1f}; opener {r.open_total:.1f})'
                         + (f'  [{r.rest_flag}]' if r.rest_flag else '') + (f'  [b2b: {r.b2b}]' if r.b2b else ''))
        lines += ['', 'ALL GAMES  (tip CT | game | model tot / cur / open | edge | model team totals away-home | model spread / cur | rest a-h | flags)']
        for r in C.itertuples():
            lines.append(f'  {r.tip_ct[5:]}  {r.game:<12} {r.model_total:6.1f} / {r.cur_total:6.1f} / {r.open_total:6.1f}  {r.edge_cur:+5.1f}  '
                         f'{r.model_away_tt:5.1f}-{r.model_home_tt:5.1f}  {r.model_spread:+5.1f} / {r.cur_spread:+5.1f}  {r.rest_away}-{r.rest_home}  '
                         + ' '.join(x for x in (r.rest_flag, f'b2b:{r.b2b}' if r.b2b else '', 'EARLY' if r.games_min < M.MIN_GAMES else '') if x))
    lines += ['', 'Not in the model yet: tonight\'s injury report. Check it before betting; a star ruled OUT after the open can explain an edge.']
    open(out + '.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n'); print('\n'.join(lines))

if __name__ == '__main__':
    main()
