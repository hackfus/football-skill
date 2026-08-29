"""
Context Engine — 背景上下文特征（只读 training.db 赛果，无赔率）

只做：
- league baseline：联赛场均进球（主/客）、主胜率、平局率、over2.5 率、场均总进球
- home advantage：主胜率 − 客胜率
- team attack/defence：近 W 场场均进球/失球
- style vector（数据化，不写人工标签）：{attack, defence, form, home_bias,
  goal_volume, draw_tendency} × 主客两队

无泄漏：所有统计只含该场比赛 time 之前的比赛。
"""
import logging
import sqlite3
from typing import Optional

logger = logging.getLogger(__name__)


class ContextEngine:
    def __init__(self, conn: sqlite3.Connection, cfg: dict):
        self.conn = conn
        self.cfg = cfg
        self.window = int(cfg["context"]["window_size"])
        self.form_window = int(cfg["context"]["form_window"])
        self.min_baseline = int(cfg["context"]["min_baseline_matches"])

    # ── 联赛基线 ───────────────────────────────────────────

    def league_baseline(self, competition_id: str, before_ts: str) -> Optional[dict]:
        """该联赛截至 before_ts 的基线统计；场次不足返回 None。"""
        row = self.conn.execute(
            """SELECT COUNT(*) AS n,
                      AVG(home_score) AS avg_home, AVG(away_score) AS avg_away,
                      SUM(CASE WHEN result = 0 THEN 1 ELSE 0 END) AS home_wins,
                      SUM(CASE WHEN result = 1 THEN 1 ELSE 0 END) AS draws,
                      SUM(CASE WHEN result = 2 THEN 1 ELSE 0 END) AS away_wins,
                      SUM(CASE WHEN home_score + away_score >= 3 THEN 1 ELSE 0 END) AS over25
               FROM matches_train
               WHERE competition_id = ? AND time < ?""",
            (competition_id, before_ts),
        ).fetchone()
        n = int(row["n"]) if row else 0
        if n < self.min_baseline:
            return None
        avg_home = float(row["avg_home"])
        avg_away = float(row["avg_away"])
        return {
            "competition_id": competition_id,
            "n_matches": n,
            "avg_home_goals": round(avg_home, 4),
            "avg_away_goals": round(avg_away, 4),
            "avg_total_goals": round(avg_home + avg_away, 4),
            "home_win_rate": round(row["home_wins"] / n, 4),
            "draw_rate": round(row["draws"] / n, 4),
            "away_win_rate": round(row["away_wins"] / n, 4),
            "over25_rate": round(row["over25"] / n, 4),
        }

    def home_advantage(self, baseline: Optional[dict]) -> Optional[float]:
        """主胜率 − 客胜率（百分点，如 +18 = 主胜率高 18pp）。"""
        if baseline is None:
            return None
        return round((baseline["home_win_rate"] - baseline["away_win_rate"]) * 100, 2)

    # ── 球队滚动窗口 ───────────────────────────────────────

    def _team_recent(self, team_id: str, before_ts: str, limit: int) -> list[dict]:
        rows = self.conn.execute(
            """SELECT home_team_id, away_team_id, home_score, away_score, result
               FROM matches_train
               WHERE (home_team_id = ? OR away_team_id = ?) AND time < ?
               ORDER BY time DESC, match_key DESC
               LIMIT ?""",
            (team_id, team_id, before_ts, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _team_side(match: dict, team_id: str) -> tuple[int, int]:
        """返回 (该队进球, 该队失球, 是否主队)。"""
        if match["home_team_id"] == team_id:
            return int(match["home_score"]), int(match["away_score"]), True
        return int(match["away_score"]), int(match["home_score"]), False

    def style_vector(self, team_id: str, before_ts: str) -> dict:
        """
        数据化风格向量：{attack, defence, form, home_bias, goal_volume,
        draw_tendency, n_games}。无比赛 → n_games=0，其余 None。
        """
        recent = self._team_recent(team_id, before_ts, self.window)
        if not recent:
            return {"n_games": 0, "attack": None, "defence": None, "form": None,
                    "home_bias": None, "goal_volume": None, "draw_tendency": None}

        goals_for, goals_against, points = [], [], []
        home_gf, away_gf, n_home, n_away = 0.0, 0.0, 0, 0
        draws = 0
        for m in recent:
            gf, ga, is_home = self._team_side(m, team_id)
            goals_for.append(gf)
            goals_against.append(ga)
            if m["result"] == 0 and m["home_team_id"] == team_id:
                points.append(3)
            elif m["result"] == 2 and m["away_team_id"] == team_id:
                points.append(3)
            elif m["result"] == 1:
                points.append(1)
                draws += 1
            else:
                points.append(0)
            if is_home:
                home_gf += gf
                n_home += 1
            else:
                away_gf += gf
                n_away += 1

        n = len(recent)
        form_matches = [p for p in points[:self.form_window]]
        return {
            "n_games": n,
            "attack": round(sum(goals_for) / n, 4),
            "defence": round(sum(goals_against) / n, 4),
            "form": round(sum(form_matches) / (3 * len(form_matches)), 4) if form_matches else None,
            "home_bias": round(home_gf / n_home - away_gf / n_away, 4) if (n_home and n_away) else None,
            "goal_volume": round((sum(goals_for) + sum(goals_against)) / n, 4),
            "draw_tendency": round(draws / n, 4),
        }

    # ── 统一入口 ───────────────────────────────────────────

    def run(self, match: dict) -> dict:
        """对一场比赛输出 context features。match 需含 competition_id、
        home_team_id、away_team_id、time。"""
        competition_id = str(match["competition_id"])
        before_ts = match["time"]

        baseline = self.league_baseline(competition_id, before_ts)
        return {
            "league": baseline,
            "home_advantage_pp": self.home_advantage(baseline),
            "teams": {
                "home": self.style_vector(str(match["home_team_id"]), before_ts)
                        if match.get("home_team_id") else {"n_games": 0},
                "away": self.style_vector(str(match["away_team_id"]), before_ts)
                        if match.get("away_team_id") else {"n_games": 0},
            },
        }
