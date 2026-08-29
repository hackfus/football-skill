"""第三阶段 B/C/D/E 测试（2026-08-16）：赛事簇验证 + Preflight。"""
import json
from pathlib import Path

import pytest

from stage3_model.competition_diagnostics import (
    classify_competition, model_validation_status, validate_competitions,
    out_of_domain_check, CAT_CUP, CAT_WOMEN, CAT_YOUTH, CAT_SECONDARY,
    CAT_LOW_TIER, CAT_MAJOR_TOP, CAT_OTHER)
from stage3_model.poisson import PoissonModel


def _mk(home, away, result, t, comp, name, route="leagues", hs=1, as_=0,
        key=None):
    return {"match_key": key or f"{t}|{home}{away}", "time": t,
            "season": "2025-2026", "competition_id": comp,
            "competition_name": name, "route": route, "country": "X",
            "is_neutral": 0, "home_team_id": home, "away_team_id": away,
            "result": result, "home_score": hs, "away_score": as_}


# ── B. taxonomy 分类 ────────────────────────────────────────

@pytest.mark.parametrize("name,route,expect", [
    ("英超", "leagues", CAT_MAJOR_TOP),
    ("英冠", "leagues", CAT_SECONDARY),
    ("英甲", "leagues", CAT_MAJOR_TOP),
    ("英乙", "leagues", CAT_SECONDARY),
    ("瑞典丙", "leagues", CAT_LOW_TIER),
    ("中女超", "leagues", CAT_WOMEN),
    ("英乙U21", "leagues", CAT_YOUTH),
    ("英足总杯", "cups", CAT_CUP),
    ("球会友谊", "leagues", CAT_OTHER),
])
def test_classify_competition(name, route, expect):
    assert classify_competition(name, route) == expect


# ── C. 小样本不误判 MODEL_BAD ──────────────────────────────

def test_insufficient_sample_status():
    assert model_validation_status(50, 1.5, 1.0, min_sample=100) \
        == "INSUFFICIENT_SAMPLE"


def test_validated_and_weak():
    assert model_validation_status(500, 1.0, 1.1, min_sample=100) == "VALIDATED"
    assert model_validation_status(500, 1.05, 1.0, min_sample=100) \
        == "WEAK_VALIDATION"


# ── B/D. 赛事簇 walk-forward 验证（合成数据） ───────────────

def test_validate_competitions_grouped(tmp_path, cfg):
    """多赛事 walk-forward：按赛事与赛事簇输出统计 + status。"""
    matches = []
    for cid, name, n in (("36", "英超", 40), ("39", "英甲", 40),
                         ("1436", "瑞典丙", 10), ("645", "中女超", 12)):
        for i in range(n):
            res = i % 3
            hs = 2 if res == 0 else (1 if res == 1 else 0)
            as_ = 0 if res == 0 else (1 if res == 1 else 2)
            matches.append(_mk("A", "B", res, f"2026-0{(i % 9) + 1:02d}-01 12:00",
                               cid, name, hs=hs, as_=as_, key=f"{cid}-{i}"))
    result = validate_competitions(matches, lambda: PoissonModel(), cfg,
                                   min_sample=30)
    comps = result["by_competition"]
    # 40 场样本充足：VALIDATED（优于 baseline）或 WEAK_VALIDATION（不优于）
    # 均合理——关键是 10 场必须 INSUFFICIENT_SAMPLE（不误判 MODEL_BAD）
    assert comps["36"]["status"] in ("VALIDATED", "WEAK_VALIDATION")
    assert comps["39"]["status"] in ("VALIDATED", "WEAK_VALIDATION")
    assert comps["1436"]["status"] == "INSUFFICIENT_SAMPLE"  # 10 场 < 30
    assert comps["645"]["status"] == "INSUFFICIENT_SAMPLE"   # 12 场 < 30
    cats = result["by_category"]
    # "英甲" 含"甲"（未含"乙"）→ major_top；次级需名称含"乙/冠"
    assert cats["major_top"]["competitions"] == 2     # 英超 + 英甲
    assert "low_tier" in cats and "women" in cats
    assert cats["major_top"]["n"] >= 60
    for cat, info in cats.items():
        assert "logloss" in info and "brier" in info and "accuracy" in info
        assert "baseline_logloss" in info


def test_out_of_domain():
    """训练库无该赛事 → OUT_OF_DOMAIN（如友谊赛/新建赛事）。"""
    training = [_mk("A", "B", 0, "2026-01-01 12:00", "36", "英超")]
    analysis = [
        {"competition_id": "36", "competition_name": "英超"},
        {"competition_id": "9999", "competition_name": "球会友谊"},
    ]
    out = out_of_domain_check(training, analysis)
    assert "9999" in out and out["9999"]["status"] == "OUT_OF_DOMAIN"
    assert "36" not in out


# ── E. Preflight ────────────────────────────────────────────

def test_preflight_core_assets_present():
    from skill.preflight import run_preflight, CORE_ASSETS, OPTIONAL_ASSETS
    report = run_preflight()
    assert report["ok"] is True
    assert report["missing_core"] == {}
    assert report["present_core_count"] == len(CORE_ASSETS)


def test_preflight_missing_core_fails(tmp_path):
    from skill.preflight import run_preflight
    # 空目录 → 全部核心缺失 → ok=False
    report = run_preflight(root=tmp_path)
    assert report["ok"] is False
    assert "data/training.db" in report["missing_core"]


def test_preflight_missing_optional_degrades(tmp_path):
    """2026-08-17 升级：数据治理资产（locales/来源词典等）已升 CORE——
    生产模式缺 locale 不得静默 English。剩余可选（仅 master.py）缺失可降级。"""
    from skill.preflight import run_preflight, CORE_ASSETS
    import shutil
    for rel in CORE_ASSETS:
        src = Path(rel)
        if src.exists():
            dst = tmp_path / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    # CORE 齐 → ok；移除一个 CORE 数据资产 → fail（不再降级）
    report = run_preflight(root=tmp_path)
    assert report["ok"] is True
    (tmp_path / "data/competition_locales.json").unlink()
    report2 = run_preflight(root=tmp_path)
    assert report2["ok"] is False
    assert "data/competition_locales.json" in report2["missing_core"]
