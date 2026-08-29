"""
阶段 8 测试夹具：合成四个产物记录 + 聚合记录。
"""
import json

import pytest

from stage8_render.config import DEFAULT_CONFIG


@pytest.fixture
def cfg(tmp_path) -> dict:
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c["output_root"] = tmp_path / "output"
    return c


def make_analysis(match_id="1001", home="主队A", away="客队B") -> dict:
    return {
        "match_id": match_id, "league_name": "英超",
        "home_team": home, "away_team": away, "kickoff": "2026-08-11 20:00",
        "quality": {"verdict": "PASS"},
        "context": {"league": {"avg_home_goals": 1.7, "avg_away_goals": 1.2,
                               "home_win_rate": 0.48, "draw_rate": 0.25,
                               "away_win_rate": 0.27, "over25_rate": 0.56},
                    "home_advantage_pp": 21.0,
                    "teams": {"home": {"n_games": 10, "attack": 1.6, "defence": 1.0},
                              "away": {"n_games": 8, "attack": 1.1, "defence": 1.4}}},
        "model": {"p_1x2": [0.51, 0.28, 0.21],
                  "lambda": {"lam_home": 1.6, "lam_away": 1.1},
                  "ou": {"2.5": {"p_over": 0.55, "p_under": 0.45}},
                  "btts": 0.6, "score_matrix": [[0.1, 0.05], [0.2, 0.1]],
                  "ah_settlement": [{"line": 0.5, "p_win": 0.55, "p_push": 0.0,
                                     "p_lose": 0.45}],
                  "sources": {"model": "mixed-w0.70"}},
        "market": {"current_market": {"p_market": [0.44, 0.29, 0.27],
                                      "overround": 1.08, "dispersion": 0.01,
                                      "n_companies": 42},
                   "movement_1x2": {"home_probability_delta_pp": 2.1},
                   "asian_handicap": {"open_line": 0.5, "current_line": 0.75,
                                      "line_delta": 0.25},
                   "overdown": {"open_total": 2.5, "current_total": 2.5},
                   "movement_structure": {"1x2": {"velocity_pph": 1.2,
                                                  "reversal_count": 3}},
                   "cross_market": {"alignment_1x2_ah_pp": 5.0}},
    }


def make_value(match_id="1001", ev=0.12, selection="home") -> dict:
    return {"match_id": match_id, "market_type": "1x2", "selection": selection,
            "line": None, "p_model": 0.51, "edge_pp": 7.0, "ev": ev,
            "executable_quote": {"bookmaker": "36*", "odds": 2.2,
                                 "timestamp": "2026-08-11 11:00:00", "line": None}}


def make_research(match_id="1001") -> dict:
    return {"match_id": match_id, "has_key_risks": True,
            "facts": [{"claim": "主队前锋伤缺", "source": "俱乐部官网",
                       "source_type": "official", "source_level": "official",
                       "verified": True}],
            "risks": [{"type": "injury", "detail": "主队前锋拉伤"}],
            "uncertainties": ["客队轮换未知"], "notes": "发布会确认"}


def make_decision(match_id="1001", decision="WAIT", reasons=None,
                 research_gap=False, key_risks=None,
                 market_type="1x2", selection="home", line=None,
                 is_executable=False) -> dict:
    """合成 decision 记录。

    is_executable（2026-08-17 P0 阶段4）：Stage 8 只消费 Stage 7 的
    EXECUTABLE（is_executable=True）——默认 False（fail-closed），
    测试需显式声明可执行。
    """
    return {"match_id": match_id, "market_type": market_type,
            "selection": selection,
            "line": line, "decision": decision,
            "reasons": reasons if reasons is not None else ["stale_quote"],
            "ev": 0.12, "edge_pp": 7.0,
            "quote_snapshot": {"bookmaker": "36*", "odds": 2.2, "water": None,
                               "timestamp": "2026-08-11 11:00:00", "line": None},
            "research_gap": research_gap, "key_risks": key_risks or [],
            "is_executable": is_executable,
            "final_status": "EXECUTABLE" if is_executable else decision,
            "execution_blockers": []}
