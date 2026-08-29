import sqlite3
from datetime import datetime

conn = sqlite3.connect(r"d:\python code\football-skill-zcode\data\football.db")
cur = conn.cursor()

cur.execute("SELECT match_date, match_time_str, match_state, COUNT(*) FROM matches GROUP BY match_date, match_state ORDER BY match_date")
print("== matches by date/state ==")
for r in cur.fetchall():
    print(r)

cur.execute("SELECT MIN(match_date), MAX(match_date) FROM matches")
print("\nmin/max date:", cur.fetchone())

cur.execute("SELECT match_id, league_name, home_team, away_team, match_date, match_time_str, match_state FROM matches ORDER BY match_date DESC LIMIT 10")
print("\n== latest 10 matches ==")
for r in cur.fetchall():
    print(r)

# check odds freshness: latest created_at in odds_1x2
cur.execute("SELECT MAX(created_at), MIN(created_at) FROM odds_1x2")
print("\nodds_1x2 created_at range:", cur.fetchone())
cur.execute("SELECT MAX(created_at), MIN(created_at) FROM odds_1x2_change")
print("odds_1x2_change created_at range:", cur.fetchone())
