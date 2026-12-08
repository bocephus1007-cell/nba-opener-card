#!/usr/bin/env python3
"""Append finished NBA games from ESPN's public JSON to data/team_<season>.csv, in the same columns the
NBA.com pull writes (only the columns the model uses). For cloud runs, where stats.nba.com is blocked.
Checked 12/8/2026: ESPN FGM/FGA/FTM/FTA/OREB/totalTurnovers/PTS match NBA.com exactly (MIA @ IND 12/7).
  python espn_update.py            fill from the day after the newest game in the CSV through yesterday
"""
import os, sys, json, time, glob, urllib.request, datetime as dt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('NBA_DATA', os.path.join(os.path.dirname(HERE), 'data'))
SEASON = '2026-27'
FIX = {'GS': 'GSW', 'NO': 'NOP', 'NY': 'NYK', 'SA': 'SAS', 'UTAH': 'UTA', 'WSH': 'WAS'}
UA = {'User-Agent': 'Mozilla/5.0'}

def get(url):
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r: return json.load(r)
        except Exception as e:
            print('  retry', i + 1, e); time.sleep(3 * (i + 1))
    raise SystemExit('ESPN request failed: ' + url.split('?')[0])

def game_rows(eid):
    s = get(f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={eid}')
    comp = s['header']['competitions'][0]
    stype = {2: 'Regular Season', 3: 'Playoffs', 5: 'PlayIn'}.get(s['header']['season'].get('type'), 'Other')
    if stype == 'Other': return []
    day = pd.Timestamp(comp['date']).tz_convert('America/New_York').strftime('%Y-%m-%d')
    teams = {c['homeAway']: c for c in comp['competitors']}
    nper = max(len(c.get('linescores') or []) for c in comp['competitors'])
    mins = 240 + 25 * max(0, nper - 4)
    box = {t['homeAway']: {x['name']: x['displayValue'] for x in t['statistics']} for t in s['boxscore']['teams']}
    out = []
    for ha, opp in (('home', 'away'), ('away', 'home')):
        t, b = teams[ha], box[ha]
        ab, ob = FIX.get(t['team']['abbreviation'], t['team']['abbreviation']), FIX.get(teams[opp]['team']['abbreviation'], teams[opp]['team']['abbreviation'])
        fgm, fga = map(int, b['fieldGoalsMade-fieldGoalsAttempted'].split('-')); ftm, fta = map(int, b['freeThrowsMade-freeThrowsAttempted'].split('-'))
        out.append(dict(TEAM_ABBREVIATION=ab, TEAM_NAME=t['team']['displayName'], GAME_ID=f'espn{eid}', GAME_DATE=day,
                        MATCHUP=f'{ab} vs. {ob}' if ha == 'home' else f'{ab} @ {ob}', MIN=mins, FGM=fgm, FGA=fga, FTM=ftm, FTA=fta,
                        OREB=int(b['offensiveRebounds']), TOV=int(b.get('totalTurnovers', b.get('turnovers'))), PTS=int(t['score']), SEASON_TYPE=stype))
    return out

def update(data=DATA, season=SEASON):
    fn = os.path.join(data, f'team_{season}.csv'); T = pd.read_csv(fn, dtype={'GAME_ID': str})
    have = set(zip(T.GAME_DATE, T.TEAM_ABBREVIATION))
    d = pd.Timestamp(T.GAME_DATE.max()) - pd.Timedelta(days=1)          # re-check the last day (late games)
    end = pd.Timestamp.now(tz='America/New_York').normalize().tz_localize(None) - pd.Timedelta(days=1)
    new = []
    while d <= end:
        sb = get(f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d:%Y%m%d}')
        for e in sb.get('events', []):
            if e['status']['type'].get('name') != 'STATUS_FINAL': continue
            for r in game_rows(e['id']):
                if (r['GAME_DATE'], r['TEAM_ABBREVIATION']) not in have: new.append(r); have.add((r['GAME_DATE'], r['TEAM_ABBREVIATION']))
        d += pd.Timedelta(days=1)
    if new:
        T = pd.concat([T, pd.DataFrame(new)], ignore_index=True); T.to_csv(fn + '.t', index=False); os.replace(fn + '.t', fn)
    print(f'ESPN update: +{len(new)} team rows, newest {T.GAME_DATE.max()}')

if __name__ == '__main__':
    update()
