"""
阶段 6 测试夹具：cfg + 合成 analysis 记录。
"""
import json
from pathlib import Path

import pytest

from stage6_research.config import DEFAULT_CONFIG


@pytest.fixture
def cfg(tmp_path) -> dict:
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c["output_root"] = tmp_path / "output"
    return c


def make_analysis_record(match_id="1001", home="主队A", away="客队B",
                         league="英超", kickoff="2026-08-11 20:00") -> dict:
    return {
        "match_id": match_id,
        "league_name": league,
        "home_team": home,
        "away_team": away,
        "kickoff": kickoff,
        # context.teams.n_games（2026-08-16 治理规则依赖）：零样本规则
        # （任一方 n_games=0 → SKIP）会检查该字段——夹具必须与真实
        # Stage 4 产物同构（缺失 → 全部候选被零样本规则拦截）
        "context": {"teams": {"home": {"n_games": 10}, "away": {"n_games": 10}}},
        "model": {"p_1x2": [0.51, 0.28, 0.21], "score_matrix": [[0.0] * 7 for _ in range(7)]},
        "market": {"current_market": {"p_market": [0.44, 0.29, 0.27]}},
    }
