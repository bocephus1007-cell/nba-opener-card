#!/usr/bin/env python3
"""NBA data pull - team and player game logs from stats.nba.com (the same source nba_api uses).

  python nba_pull.py                 pull 2022-23 .. 2026-27 (only the current season is re-pulled if cached)
  python nba_pull.py 2024-25         pull one season

Writes CSVs to ../data/ :  team_<season>.csv, player_<season>.csv
Needs only the Python standard library. stats.nba.com often blocks cloud/datacenter IPs,
so this is meant to run on a home PC. Regular season + play-in + playoffs, one call each.
"""
import os, sys, json, time, csv, urllib.request, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(os.path.dirname(HERE), 'data')
os.makedirs(DATA, exist_ok=True)
SEASONS = ['2022-23', '2023-24', '2024-25', '2025-26', '2026-27']
CURRENT = '2026-27'
TYPES = ['Regular Season', 'PlayIn', 'Playoffs']
HDRS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36',
        'Referer': 'https://www.nba.com/', 'Origin': 'https://www.nba.com', 'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'en-US,en;q=0.9', 'x-nba-stats-origin': 'stats', 'x-nba-stats-token': 'true'}

def gamelog(season, kind, stype):
    q = dict(Counter=0, Direction='ASC', LeagueID='00', PlayerOrTeam=kind, Season=season, SeasonType=stype, Sorter='DATE')
    url = 'https://stats.nba.com/stats/leaguegamelog?' + urllib.parse.urlencode(q)
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDRS), timeout=60) as r:
                rs = json.load(r)['resultSets'][0]
                return rs['headers'], rs['rowSet']
        except Exception as e:
            print(f'  retry {i + 1} {season} {kind} {stype}: {e}'); time.sleep(5 * (i + 1))
    raise SystemExit(f'failed: {season} {kind} {stype}')

def pull(season):
    for kind, name in (('T', 'team'), ('P', 'player')):
        fn = os.path.join(DATA, f'{name}_{season}.csv')
        if os.path.exists(fn) and season != CURRENT: print('cached', fn); continue
        rows, hdr = [], None
        for st in TYPES:
            h, rs = gamelog(season, kind, st); hdr = h + ['SEASON_TYPE']
            rows += [r + [st] for r in rs]; time.sleep(1.5)
        with open(fn + '.t', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
        os.replace(fn + '.t', fn); print(f'{fn}: {len(rows)} rows')

if __name__ == '__main__':
    for s in (sys.argv[1:] or SEASONS): pull(s)
