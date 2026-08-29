"""关键风险语义收窄 + "已调研"徽标回归（2026-08-16）。

原则：详细情报（首发公布/轮换可能/状态）≠ 关键风险——
"关键风险"= 明确负面（伤缺/停赛/缺席等）且有证据。
"""
import json
import sqlite3
from pathlib import Path

import pytest

from project_config import is_key_risk
from stage6_research.ingest import ingest_results
from stage6_research.tests.conftest import make_analysis_record
from stage6_research.tasks import generate_tasks, save_tasks
from stage6_research.config import DEFAULT_CONFIG


def _ingest(tmp_path, cfg, facts, risks):
    tasks = generate_tasks([make_analysis_record("1001")], cfg)
    tp = tmp_path / "tasks.jsonl"
    save_tasks(tasks, tp)
    rp = tmp_path / "results.jsonl"
    rp.write_text(json.dumps({"match_id": "1001", "data": {
        "facts": facts, "risks": risks, "notes": ""}}) + "\n", encoding="utf-8")
    return ingest_results(rp, cfg, tasks_path=tp, output_dir=tmp_path / "out")


# ── is_key_risk 判定矩阵 ───────────────────────────────────

@pytest.mark.parametrize("rtype,detail,expect", [
    ("injury", "主力前锋伤缺，缺阵两周", True),
    ("injury", "主队前锋拉伤", True),
    ("injury", "主力前锋伤愈复出", False),      # 正面词排除
    ("injury", "前锋已恢复训练", False),        # 无负面词
    ("suspension", "主力后卫停赛", True),
    ("suspension", "后卫红牌禁赛", True),
    ("lineup", "主队可能轮换（双赛程）", False),  # 中性情报非关键风险
    ("lineup", "主力门将缺席名单", True),
    ("motivation", "球队状态不错", False),        # 非伤停类型
])
def test_is_key_risk_matrix(rtype, detail, expect):
    assert is_key_risk(rtype, detail) is expect


# ── ingest：关键风险 = 负面 + 证据 ─────────────────────────

def test_detailed_intel_not_key_risk(tmp_path):
    """详细情报（首发/轮换，无负面）→ has_key_risks=False。"""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["min_ev"] = 0.0
    out = _ingest(tmp_path, cfg,
                  facts=[{"claim": "主队首发公布", "intent": "lineup",
                          "source": "https://www.uefa.com/x",
                          "source_type": "official",
                          "published_at": "2099-08-16 09:00"}],
                  risks=[{"type": "lineup", "detail": "主队可能轮换（双赛程）"}])
    rec = out["records"][0]
    assert rec["has_key_risks"] is False
    assert rec["risks"][0]["type"] == "lineup"     # 声明保留（非关键）


def test_negative_injury_with_evidence_is_key_risk(tmp_path):
    """明确负面（缺阵）且有证据 → has_key_risks=True。"""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["min_ev"] = 0.0
    out = _ingest(tmp_path, cfg,
                  facts=[{"claim": "主力前锋伤缺", "intent": "injury",
                          "source": "https://www.uefa.com/x",
                          "source_type": "official",
                          "published_at": "2099-08-16 09:00"}],
                  risks=[{"type": "injury", "detail": "主力前锋伤缺，缺阵两周"}])
    rec = out["records"][0]
    assert rec["has_key_risks"] is True


# ── 渲染：已调研 vs 关键风险徽标 ───────────────────────────

def test_render_researched_badge_without_key_risk(cfg):
    """有情报（已调研）且无关键负面 → 显示"已调研"，不显示"关键风险"。"""
    from stage8_render.renderer import render_detail
    from stage8_render.tests.conftest import (make_analysis, make_value,
                                              make_decision)
    from stage8_render.main import aggregate
    m = aggregate([make_analysis("1001")], [make_value()], [],
                  [make_decision("1001", "CANDIDATE", reasons=[],
                                 research_gap=False, key_risks=[])])[0]
    m["research"] = {"has_intel": True, "facts": [{"claim": "首发公布"}],
                     "coverage": {"lineup": "FOUND_RELIABLE"}}
    page = render_detail(m)
    assert "已调研" in page
    # JS 模板源码含该词，用 HTML 类断言（无 key_risks → 无危险徽标）
    assert 'risk-chip danger' not in page


def test_render_key_risk_badge_negative(cfg):
    """明确负面且有证据 → 显示"关键风险"。"""
    from stage8_render.renderer import render_detail
    from stage8_render.tests.conftest import (make_analysis, make_value,
                                              make_decision)
    from stage8_render.main import aggregate
    m = aggregate([make_analysis("1001")], [make_value()], [],
                  [make_decision(
                      "1001", "CANDIDATE", reasons=[], research_gap=False,
                      key_risks=[{"type": "injury",
                                  "detail": "主力前锋伤缺，缺阵两周",
                                  "confirmed": True}])])[0]
    m["research"] = {"has_intel": True, "facts": [{"claim": "前锋伤缺"}],
                     "coverage": {"injuries": "FOUND_RELIABLE"}}
    page = render_detail(m)
    assert "关键·injury" in page or "关键风险" in page
