"""
阶段 3 测试夹具

- cfg fixture：默认配置 + 全部路径指向 tmp_path
- make_league_matches：确定性合成联赛数据（6 队双循环，实力梯度）
  → 强队胜弱队，模型应能学到信号
- make_history_dir：构造临时历史数据库目录（供 data_prep 测试）
"""
import csv
import json
import math
import random
from pathlib import Path
from typing import Optional

import pytest

from stage3_model.config import DEFAULT_CONFIG


@pytest.fixture
def cfg(tmp_path) -> dict:
    """默认配置 + 路径全部指向临时目录（draw_base 固定保证确定性）。"""
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c["history_db_root"] = tmp_path / "历史数据库"
    c["training_db_path"] = tmp_path / "training.db"
    c["model_dir"] = tmp_path / "models"
    c["registry_db_path"] = tmp_path / "model_registry.db"
    c["output_root"] = tmp_path / "output"
    c["elo"]["draw_base"] = 0.25
    return c


@pytest.fixture
def matches() -> list[dict]:
    """合成联赛数据（6 队 3 赛季）。"""
    return make_league_matches(seed=5)


def make_league_matches(n_teams: int = 6, n_seasons: int = 3,
                        comp_id: str = "36", seed: int = 42,
                        comp_name: str = "测试联赛") -> list[dict]:
    """合成联赛：6 队双循环（每赛季 30 场），队 '1' 最强、'6' 最弱。"""
    rng = random.Random(seed)
    teams = [str(i) for i in range(1, n_teams + 1)]
    strength = {t: 1.0 + (n_teams - int(t)) * 0.25 for t in teams}

    matches = []
    for s in range(n_seasons):
        season = f"{2022 + s}-{2023 + s}"
        idx = 0
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                idx += 1
                lam_h = 1.4 * strength[h] / strength[a]
                lam_a = 0.9 * strength[a] / strength[h]
                # 泊松近似采样（标准库 Random 无 poisson；方差≈λ 的高斯近似）
                hs = int(max(0, round(rng.gauss(lam_h, math.sqrt(lam_h)))))
                as_ = int(max(0, round(rng.gauss(lam_a, math.sqrt(lam_a)))))
                matches.append({
                    "match_key": f"k{season}-{idx}",
                    "time": f"{2022 + s}-08-{1 + (idx // 4):02d} {10 + idx % 8:02d}:00",
                    "season": season,
                    "competition_id": comp_id,
                    "competition_name": comp_name,
                    "route": "leagues",
                    "country": "测试国",
                    "stage_name": "联赛",
                    "round_text": str(idx),
                    "is_neutral": 0,
                    "home_team_id": h,
                    "away_team_id": a,
                    "home_score": hs,
                    "away_score": as_,
                    "result": 0 if hs > as_ else (1 if hs == as_ else 2),
                })
    matches.sort(key=lambda m: (m["time"], m["match_key"]))
    return matches


# ── 临时历史数据库目录（data_prep 测试用） ──────────────────

CSV_HEADER = ["国家/地区", "赛事类型", "页面类型", "赛事ID", "赛事名称", "赛季",
              "阶段ID", "阶段名称", "阶段英文名", "阶段顺序", "阶段类型", "分组ID",
              "分组名称", "轮次", "回合序号", "比赛ID", "比赛全局键", "对阵身份键",
              "时间", "主队ID", "主队", "主队名称解析状态", "主队得分", "客队得分",
              "客队ID", "客队", "客队名称解析状态", "半场主队得分", "半场客队得分",
              "90分钟主队得分", "90分钟客队得分", "扩展比分类型代码", "加时后主队得分",
              "加时后客队得分", "加时赛阶段主队得分", "加时赛阶段客队得分", "点球主队得分",
              "点球客队得分", "点球字段有效", "两回合主队总比分", "两回合客队总比分",
              "单场常规时间赛果", "单场决胜赛果", "决胜方式", "晋级方或对阵胜方",
              "胜方字段语义", "扩展比分质量状态", "扩展比分异常原因", "是否中立场",
              "比赛状态", "比分质量状态", "比分异常原因", "原始比分", "原始半场比分",
              "原始说明", "跨阶段重复比赛", "同场不同比赛ID重复", "同场重复组大小",
              "同场重复处理", "同场比分冲突", "跨赛季比赛ID碰撞", "跨赛季疑似重复",
              "阶段结构完整性状态", "阶段结构完整性原因", "阶段赛果状态", "阶段比分覆盖率",
              "赛季结构完整性状态", "赛季赛果状态", "赛季比分覆盖率", "是否可用于训练",
              "训练排除原因", "脚本URL"]


def make_history_dir(root: Path, comp_id: str = "36", comp_name: str = "测试联赛",
                     season: str = "2024-2025", trainable: bool = True,
                     matches: Optional[list[dict]] = None) -> Path:
    """构造一个赛季目录（matches.csv + metadata.json），返回目录路径。"""
    season_dir = root / "leagues" / "测试国" / f"{comp_id}_{comp_name}" / season
    season_dir.mkdir(parents=True, exist_ok=True)

    matches = matches or make_league_matches(n_seasons=1, seed=1)
    with open(season_dir / "matches.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, extrasaction="ignore")
        writer.writeheader()
        for i, m in enumerate(matches):
            writer.writerow({
                "国家/地区": m.get("country", "测试国"),
                "赛事ID": comp_id,
                "赛事名称": comp_name,
                "赛季": season,
                "阶段名称": "联赛",
                "轮次": str(i + 1),
                "比赛ID": str(100000 + i),
                "比赛全局键": m["match_key"],
                "时间": m["time"],
                "主队ID": m["home_team_id"],
                "主队": f"队伍{m['home_team_id']}",
                "客队ID": m["away_team_id"],
                "客队": f"队伍{m['away_team_id']}",
                "主队得分": m["home_score"],
                "客队得分": m["away_score"],
                "90分钟主队得分": m["home_score"],
                "90分钟客队得分": m["away_score"],
                "是否中立场": m.get("is_neutral", 0),
                "比赛状态": "finished",
                "比分质量状态": "valid",
                "是否可用于训练": "1",
            })
    with open(season_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"trainable": trainable, "season": season}, f)
    return season_dir
