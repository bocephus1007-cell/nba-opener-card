#!/usr/bin/env python3
"""Daily data check for the NBA opener card. Runs after every card run (.github/workflows/card.yml).

It asks ESPN which NBA games finished on each of the last few days and checks that data/team_<season>.csv
(the box scores the ratings are built from) has both teams of every one, with the same final score.
If games are missing or a score differs, or the card run itself failed, it sends a phone alert through ntfy,
at most one per 10 hours while the problem lasts. It only reads: it never changes data.
A game counts only once it tipped at least 6 hours ago, and data alerts go out 7 AM - 10 PM CT only. (12/26/2026:
a delayed run at 12:17 AM CT skipped its update and alerted on a game that had ended minutes earlier.)
Uses the standard library only, so it still runs when the card step or the pip install failed.
"""
import os, csv, json, time, urllib.request, datetime as dt
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get('NBA_DATA', os.path.join(os.path.dirname(HERE), 'data'))
SPORT, SEASON = 'NBA', '2026-27'
DAYS = 3             # look back this many days before today (ET)
QUIET_H = 10         # hours between repeat alerts
SETTLE_H = 6         # a game is checked once it tipped this long ago, so the card has had a run to store it
ALERT_HOURS = range(7, 22)   # CT hours when a stale-data alert may be sent (a failed run alerts at any hour)
ET, CT = ZoneInfo('America/New_York'), ZoneInfo('America/Chicago')
FIX = {'GS': 'GSW', 'NO': 'NOP', 'NY': 'NYK', 'SA': 'SAS', 'UTAH': 'UTA', 'WSH': 'WAS'}   # ESPN -> NBA.com (same as espn_update.py)
UA = {'User-Agent': 'Mozilla/5.0'}


def get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def check():
    """-> (problems, status lines) for the last DAYS days."""
    with open(os.path.join(DATA, f'team_{SEASON}.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    pts = {(r['GAME_DATE'], r['TEAM_ABBREVIATION']): int(float(r['PTS'])) for r in rows}
    teams = {r['TEAM_ABBREVIATION'] for r in rows}
    today, problems, status = dt.datetime.now(ET).date(), [], [f"team file: {len(rows) // 2} games, newest {max(r['GAME_DATE'] for r in rows)}"]
    settled = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=SETTLE_H)
    for k in range(DAYS, 0, -1):
        d = today - dt.timedelta(days=k)
        sb = get(f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d:%Y%m%d}')
        fin, bad = 0, []
        for e in sb.get('events', []):
            if e['status']['type'].get('name') != 'STATUS_FINAL' or (e.get('season') or {}).get('type') not in (2, 3, 5):
                continue
            comp = e['competitions'][0]['competitors']
            sides = [(FIX.get(c['team']['abbreviation'], c['team']['abbreviation']), int(c['score'])) for c in comp]
            if not all(t in teams for t, _ in sides):
                continue                                  # All-Star and other exhibition teams
            tip = dt.datetime.fromisoformat(e['date'].replace('Z', '+00:00'))
            if tip > settled:
                continue                                  # ended too recently: the next card run stores it
            day = tip.astimezone(ET).strftime('%Y-%m-%d')
            fin += 1
            if any(pts.get((day, t)) != s for t, s in sides):
                bad.append(e.get('shortName', '?'))
        status.append(f'{d:%m/%d}: {fin} finished games | in the team file with the same score: {fin - len(bad)}')
        if bad:
            problems.append(f"{d:%m/%d}: {len(bad)} of {fin} finished games missing or with a different score ({', '.join(bad[:5])})")
    return problems, status


def notify(lines):
    """One phone alert per QUIET_H hours: skip if this topic already got a data-check alert in that time."""
    topic, title = os.environ.get('NTFY_TOPIC'), f'{SPORT} data check'
    if not topic:
        print('NTFY_TOPIC is not set: no phone alert.'); return
    try:
        req = urllib.request.Request(f'https://ntfy.sh/{topic}/json?poll=1&since={QUIET_H}h', headers=UA)
        raw = urllib.request.urlopen(req, timeout=20).read().decode('utf-8', 'replace')
        past = [m for m in (json.loads(x) for x in raw.splitlines() if x.strip())
                if m.get('event') == 'message' and str(m.get('title', '')).startswith(title)]
        print(f'ntfy: {len(past)} data-check alert(s) in the last {QUIET_H}h.')
    except Exception as e:
        print('Could not read past alerts from ntfy:', e)
        past = None if dt.datetime.now(CT).hour in (10, 17) else ['unknown']   # can't tell: alert only in two set hours
    if not lines:
        return
    if past:
        print('Not sending another alert yet.'); return
    req = urllib.request.Request(f'https://ntfy.sh/{topic}', data='\n'.join(lines)[:1500].encode('utf-8'), method='POST',
                                 headers={'Title': f'{title}: needs a look', 'Priority': 'high', 'Tags': 'warning'})
    try:
        urllib.request.urlopen(req, timeout=20); print('Phone alert sent.')
    except Exception as e:
        print('ntfy push failed:', e)


def main():
    alert = []
    outcome = os.environ.get('CARD_OUTCOME', '') or 'success'
    if outcome != 'success':
        alert.append(f'The {SPORT} card run did not finish on GitHub (step result: {outcome}). Check the run log.')
    try:
        problems, status = check()
        print('\n'.join(status))
        if problems:
            print('DATA BEHIND:\n  ' + '\n  '.join(problems))
            if dt.datetime.now(CT).hour in ALERT_HOURS:
                alert += [f'{SPORT} data is behind:'] + problems
            else:
                print('Outside 7 AM - 10 PM CT: no alert now, the next run re-checks.')
        else:
            print(f'DATA OK: every finished game of the last {DAYS} days is in the team file.')
    except Exception as e:
        print('Data check could not finish:', repr(e))
    notify(alert)


if __name__ == '__main__':
    main()
