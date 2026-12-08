# NBA opener card (cloud)
Runs hourly 8 AM - 11 PM CT on GitHub Actions. Each run: adds yesterday's box scores from ESPN, refits ratings,
pulls NBA spreads + totals from The Odds API (2 credits), stores the first line seen per game as the opener,
flags plays, logs them to `data/nba_ledger.csv`, grades finished ones, and pushes new plays to your phone via ntfy.

Plays: (1) model total 6+ pts off the line -> toward the model; (2) home team 2+ more days rest -> home spread.
Latest card: `NBA CARD - latest.txt`. Run by hand: Actions tab -> "NBA opener card" -> Run workflow.

Secrets (Settings -> Secrets and variables -> Actions): `ODDS_API_KEY`, `NTFY_TOPIC`.
