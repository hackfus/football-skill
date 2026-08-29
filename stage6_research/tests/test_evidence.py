"""Evidence Coverage 测试（2026-08-16）：COMPLETE 判定、failure reason、去重。"""
import json

from stage6_research.evidence import (
    evaluate_coverage, is_complete, failure_reason,
    FOUND_RELIABLE, FOUND_LOW_CONFIDENCE, NO_EVIDENCE, CONFLICTING)
from stage6_research.ingest import ingest_results

CFG = {"evidence_max_age_hours": 24,
       "coverage_requirements": {"LIGHT": {"core_required": 1, "tier_min": 2},
                                 "STANDARD": {"core_required": 2, "tier_min": 2},
                                 "DEEP": {"core_required": 3, "tier_min": 1}},
       "coverage_core_league": ["injuries", "suspensions"],
       "coverage_core_cup": ["injuries", "suspensions", "rotation"],
       "research_level": "STANDARD"}

NOW = "2026-08-16T12:00:00+08:00"


def _facts(*items):
    """items: (intent, claim, tier, published_at)。"""
    out = []
    for intent, claim, tier, pub in items:
        out.append({"intent": intent, "claim": claim, "source": "x",
                    "source_tier": tier, "published_at": pub})
    return out


def _diag(facts, cfg=CFG, searched=None):
    cov = evaluate_coverage(facts, cfg, NOW, searched_intents=searched)
    tier_n = {f"tier{n}_count": sum(1 for f in facts if f.get("source_tier") == n)
              for n in (1, 2, 3)}
    stale = sum(1 for f in facts if f.get("source_tier") in (1, 2, 3)
                and not (f.get("published_at") or "").startswith("2026-08-16"))
    diag = {"results_after_dedup": len(facts), **tier_n,
            "stale_reliable_count": stale}
    reason = failure_reason(cov, cfg, "STANDARD",
                            diagnostics={**diag,
                                         "alias_missing": False,
                                         "locale_fallback": False})
    return cov, reason


def test_no_search_results():
    """A. 无搜索结果 → NO_SEARCH_RESULTS。"""
    cov, reason = _diag([])
    assert reason == "NO_SEARCH_RESULTS"
    assert all(v == NO_EVIDENCE or v == "NOT_SEARCHED" for v in cov.values())


def test_all_low_quality():
    """B. 有结果但都是低质量 → NO_RELIABLE_SOURCES。"""
    facts = _facts(("injury", "前锋伤缺", 4, "2026-08-16 10:00"),
                   ("lineup", "首发预测", None, "2026-08-16 10:00"))
    _, reason = _diag(facts)
    assert reason == "NO_RELIABLE_SOURCES"


def test_reliable_but_stale():
    """C. 有可靠来源但过期 → NO_RECENT_SOURCES。"""
    facts = _facts(("injury", "前锋伤缺", 1, "2026-08-10 10:00"),   # 6 天前
                   ("suspension", "停赛", 2, "2026-08-09 10:00"))
    cov, reason = _diag(facts)
    assert reason == "NO_RECENT_SOURCES"
    assert cov["injuries"] == FOUND_LOW_CONFIDENCE   # 可靠但过期 → 低置信


def test_only_noncore_dimension():
    """D. 只有一个非核心维度（motivation）→ INSUFFICIENT_COVERAGE。"""
    facts = _facts(("motivation", "争冠战意强", 1, "2026-08-16 10:00"))
    cov, reason = _diag(facts)
    assert reason == "INSUFFICIENT_COVERAGE"
    assert cov["motivation"] == FOUND_RELIABLE


def test_early_stop_condition():
    """E. coverage 达标（核心维度可靠 + tier 满足）→ is_complete True。"""
    facts = _facts(("injury", "前锋伤缺", 1, "2026-08-16 10:00"),
                   ("suspension", "后卫停赛", 2, "2026-08-16 10:00"))
    cov = evaluate_coverage(facts, CFG, NOW,
                            searched_intents={"injury", "suspension"})
    ok, _ = is_complete(cov, "STANDARD", CFG)
    assert ok is True
    # 只有 1 个核心维度 → LIGHT 达标但 STANDARD 不达标
    facts1 = _facts(("injury", "前锋伤缺", 1, "2026-08-16 10:00"))
    cov1 = evaluate_coverage(facts1, CFG, NOW, searched_intents={"injury"})
    assert is_complete(cov1, "LIGHT", CFG)[0] is True
    assert is_complete(cov1, "STANDARD", CFG)[0] is False


def test_standard_stricter_than_light():
    """F. STANDARD 比 LIGHT 要求更高（core_required 2 vs 1）。"""
    facts = _facts(("injury", "前锋伤缺", 1, "2026-08-16 10:00"))
    cov = evaluate_coverage(facts, CFG, NOW, searched_intents={"injury"})
    assert is_complete(cov, "LIGHT", CFG)[0] is True
    assert is_complete(cov, "STANDARD", CFG)[0] is False
    assert is_complete(cov, "DEEP", CFG)[0] is False


def test_deep_not_unbounded():
    """G. DEEP 需要更高覆盖（杯赛 3 核心：injuries/suspensions/rotation）。"""
    facts = _facts(("injury", "前锋伤缺", 1, "2026-08-16 10:00"),
                   ("suspension", "停赛", 2, "2026-08-16 10:00"),
                   ("rotation", "大规模轮换", 1, "2026-08-16 10:00"))
    cov = evaluate_coverage(facts, CFG, NOW,
                            searched_intents={"injury", "suspension", "rotation"})
    assert is_complete(cov, "DEEP", CFG,
                       competition_ctx={"is_cup": True})[0] is True
    # 缺 rotation（杯赛第 3 核心）→ DEEP 不达标
    facts2 = _facts(("injury", "前锋伤缺", 1, "2026-08-16 10:00"),
                    ("suspension", "停赛", 2, "2026-08-16 10:00"))
    cov2 = evaluate_coverage(facts2, CFG, NOW,
                             searched_intents={"injury", "suspension"})
    assert is_complete(cov2, "DEEP", CFG,
                       competition_ctx={"is_cup": True})[0] is False


def test_dedup_same_url_once(tmp_path, cfg):
    """H. 同一来源多次命中只算一次（claim+来源去重）。"""
    lines = [json.dumps({"match_id": "1001", "data": {"facts": [
        {"claim": "前锋伤缺确认", "source": "https://www.uefa.com/news/1",
         "source_type": "official", "intent": "injury"},
        {"claim": "前锋伤缺确认", "source": "https://www.uefa.com/news/1",
         "source_type": "official", "intent": "injury"},
        {"claim": "后卫停赛", "source": "https://www.uefa.com/news/2",
         "source_type": "official", "intent": "suspension"},
    ]}})]
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")
    out = ingest_results(p, cfg, output_dir=tmp_path / "out")
    rec = out["records"][0]
    assert len(rec["facts"]) == 2                    # 重复只算一次
    assert rec["diagnostics"]["results_after_dedup"] == 2
    assert rec["diagnostics"]["results_found"] == 3


def test_source_conflict():
    """I. 同维度矛盾声明（伤缺 vs 将出场）→ CONFLICTING → SOURCE_CONFLICT。"""
    facts = _facts(("injury", "前锋因伤缺阵", 1, "2026-08-16 10:00"),
                   ("injury", "前锋将出场", 2, "2026-08-16 10:00"))
    cov, reason = _diag(facts)
    assert cov["injuries"] == CONFLICTING
    assert reason == "SOURCE_CONFLICT"


def test_provider_error(tmp_path, cfg):
    """J. provider 错误（结果含禁字段 → ingest FAILED）→ SEARCH_PROVIDER_ERROR 语义。"""
    lines = [json.dumps({"match_id": "1001", "data": {
        "facts": [], "ev": 0.5}})]   # 禁字段 → SchemaError → FAILED 记录
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")
    out = ingest_results(p, cfg, output_dir=tmp_path / "out")
    assert out["records"][0]["status"] == "FAILED"   # 回填失败 ≠ 球队负面


def test_budget_exhausted_flag():
    """K. query budget 用尽标记（诊断字段语义：plan 满额且未达标）。"""
    # plan 长度 == 预算上限且 coverage 未达标 → 诊断可推导 QUERY_BUDGET_EXHAUSTED
    facts = _facts(("injury", "前锋伤缺", 1, "2026-08-16 10:00"))
    cov, reason = _diag(facts)
    assert reason == "INSUFFICIENT_COVERAGE"   # 未达标
    # QUERY_BUDGET_EXHAUSTED 由执行循环在"plan 执行完 + 未达标"时标记
    from stage6_research.evidence import failure_reason as fr
    r = fr(cov, CFG, "STANDARD", diagnostics={
        "results_after_dedup": 1, "tier1_count": 1, "tier2_count": 0,
        "tier3_count": 0, "stale_reliable_count": 0, "budget_exhausted": True,
        "alias_missing": False, "locale_fallback": False})
    assert r == "QUERY_BUDGET_EXHAUSTED"


def test_complete_only_from_real_coverage(tmp_path, cfg):
    """L. COMPLETE 只能由真实 evidence coverage 产生（非"结果数>0"）。"""
    # 单条低质量结果 → 不 COMPLETE
    lines = [json.dumps({"match_id": "1001", "data": {"facts": [
        {"claim": "球迷传闻", "source": "https://twitter.com/Fan",
         "source_type": "social", "intent": "injury"}]}})]
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")
    out = ingest_results(p, cfg, output_dir=tmp_path / "out")
    rec = out["records"][0]
    assert rec["has_intel"] is False
    assert rec["diagnostics"]["coverage_complete"] is False
    assert rec["diagnostics"]["failure_reason"] in (
        "NO_RELIABLE_SOURCES", "INSUFFICIENT_COVERAGE")


def test_conflict_heuristic_subject_boundary():
    """冲突启发式边界：同主体矛盾 → CONFLICTING；不同球员声明不误报。"""
    from stage6_research.evidence import _conflicts
    assert _conflicts("前锋伤缺", "前锋将出场") is True       # 同主体
    assert _conflicts("A将出场", "B伤缺") is False            # 不同主体（防误报）
    assert _conflicts("striker injured", "striker available") is True
    facts = _facts(("injury", "A将出场", 1, "2026-08-16 10:00"),
                   ("injury", "B伤缺", 2, "2026-08-16 10:00"))
    cov, _ = _diag(facts)
    assert cov["injuries"] == FOUND_RELIABLE    # 非冲突 → 可靠
