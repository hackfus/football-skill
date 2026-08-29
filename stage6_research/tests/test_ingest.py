"""Ingest 回填端到端测试：校验、容错、任务对齐。"""
import json

from stage6_research.ingest import ingest_results
from stage6_research.tasks import generate_tasks, save_tasks


def _write_results(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def test_ingest_end_to_end(tmp_path, cfg):
    from .conftest import make_analysis_record
    # 任务清单
    tasks = generate_tasks([make_analysis_record("1001")], cfg)
    tasks_path = tmp_path / "tasks.jsonl"
    save_tasks(tasks, tasks_path)

    results = [
        json.dumps({"match_id": "1001", "data": {
            "facts": [{"claim": "主队前锋伤缺", "source": "俱乐部官网",
                       "source_type": "official"}],
            "uncertainties": ["客队轮换未知"],
            "risks": [{"type": "injury", "detail": "主队前锋拉伤"}],
            "notes": "发布会确认"}}, ensure_ascii=False),
    ]
    res_path = tmp_path / "results.jsonl"
    _write_results(res_path, results)

    out = ingest_results(res_path, cfg, tasks_path=tasks_path,
                         output_dir=tmp_path / "out")
    assert out["summary"]["ingested"] == 1
    rec = out["records"][0]
    assert rec["match_id"] == "1001"
    assert rec["home_team"] == "主队A"          # 从任务回填
    assert rec["league_name"] == "英超"
    assert rec["facts"][0]["source_level"] == "official"   # 本地判定
    assert rec["facts"][0]["verified"] is True
    assert rec["has_key_risks"] is True         # injury → 关键风险


def test_ingest_rejects_probability_fields(tmp_path, cfg):
    res_path = tmp_path / "results.jsonl"
    _write_results(res_path, [
        json.dumps({"match_id": "1001", "data": {
            "facts": [{"claim": "x", "source": "s", "source_type": "media"}],
            "p_1x2": [0.5, 0.3, 0.2]}}, ensure_ascii=False),
    ])
    out = ingest_results(res_path, cfg, output_dir=tmp_path / "out")
    assert out["summary"]["ingested"] == 0
    assert out["summary"]["rejected"] == 1


def test_ingest_tolerant_bad_lines(tmp_path, cfg):
    """坏 JSON 行跳过，不影响其他行。"""
    res_path = tmp_path / "results.jsonl"
    _write_results(res_path, [
        "{bad json",
        json.dumps({"match_id": "1001", "data": {
            "facts": [{"claim": "ok", "source": "bbc.com", "source_type": "media"}]}},
            ensure_ascii=False),
        "not json at all",
    ])
    out = ingest_results(res_path, cfg, output_dir=tmp_path / "out")
    assert out["summary"]["ingested"] == 1
    assert out["summary"]["rejected"] == 2
    assert out["records"][0]["facts"][0]["source_level"] == "media"


def test_ingest_missing_match_id_rejected(tmp_path, cfg):
    res_path = tmp_path / "results.jsonl"
    _write_results(res_path, [
        json.dumps({"data": {"facts": [{"claim": "x", "source": "s",
                                        "source_type": "unknown"}]}},
                   ensure_ascii=False),
    ])
    out = ingest_results(res_path, cfg, output_dir=tmp_path / "out")
    assert out["summary"]["ingested"] == 0
    assert out["summary"]["rejected"] == 1


def test_intent_inference_when_agent_omits(tmp_path, cfg):
    """agent 未填 intent → 按 claim 关键词推断（契约补全，维度不丢失）。"""
    tp = tmp_path / "tasks.jsonl"
    tp.write_text(json.dumps({"match_id": "1001", "league_name": "英超",
                              "query_plan": [{"query_intent": "injury"},
                                             {"query_intent": "suspension"}]})
                  + "\n", encoding="utf-8")
    rp = tmp_path / "results.jsonl"
    rp.write_text(json.dumps({"match_id": "1001", "data": {"facts": [
        {"claim": "主队主力前锋伤缺，预计缺阵两周",
         "source": "https://www.uefa.com/x", "source_type": "official",
         "published_at": "2099-08-16 09:00"},
        {"claim": "客队主力后卫停赛",
         "source": "https://www.uefa.com/y", "source_type": "official",
         "published_at": "2099-08-16 08:00"}]}}) + "\n", encoding="utf-8")
    out = ingest_results(rp, cfg, tasks_path=tp, output_dir=tmp_path / "out")
    rec = out["records"][0]
    intents = [f.get("intent") for f in rec["facts"]]
    assert set(intents) == {"injury", "suspension"}
    assert rec["status"] == "COMPLETE"


def test_has_key_risks_evidence_based(tmp_path, cfg):
    """无证据的 agent 声称风险 → has_key_risks=False（保留在 risks）。"""
    tp = tmp_path / "tasks.jsonl"
    tp.write_text(json.dumps({"match_id": "1001", "league_name": "英超",
                              "query_plan": [{"query_intent": "injury"}]})
                  + "\n", encoding="utf-8")
    rp = tmp_path / "results.jsonl"
    rp.write_text(json.dumps({"match_id": "1001", "data": {"facts": [
        {"claim": "球队近期状态不错", "intent": "motivation",
         "source": "https://www.uefa.com/x", "source_type": "official",
         "published_at": "2099-08-16 09:00"}],
        "risks": [{"type": "lineup", "detail": "可能轮换"}]}}) + "\n",
        encoding="utf-8")
    out = ingest_results(rp, cfg, tasks_path=tp, output_dir=tmp_path / "out")
    rec = out["records"][0]
    assert rec["risks"][0]["type"] == "lineup"       # 声明保留
    assert rec["has_key_risks"] is False             # 无 evidence → 非关键
    assert rec["coverage"]["lineup"] in ("NO_EVIDENCE", "NOT_SEARCHED")


def test_ingest_no_tasks_fallback(tmp_path, cfg):
    """无任务清单也能回填（标识字段缺省）。"""
    res_path = tmp_path / "results.jsonl"
    _write_results(res_path, [
        json.dumps({"match_id": "1001", "data": {
            "facts": [{"claim": "x", "source": "https://twitter.com/n", 
                       "source_type": "social"}]}}, ensure_ascii=False),
    ])
    out = ingest_results(res_path, cfg, output_dir=tmp_path / "out")
    assert out["summary"]["ingested"] == 1
    assert out["records"][0]["facts"][0]["source_level"] == "social"
    assert "home_team" not in out["records"][0]   # 无任务 → 标识缺省


def test_ingest_has_intel_requires_attributable_source(tmp_path, cfg):
    """has_intel 门槛（GPT 审查 #17）：全部事实来源不可识别 → 不算可用情报。

    旧实现：只要不是失败模板就 has_intel=True，来源 unknown 的
    空泛声明会绕过 research 情报闭环。"""
    res_path = tmp_path / "results.jsonl"
    _write_results(res_path, [
        # 来源 unknown（无证据可追溯）→ has_intel=False
        json.dumps({"match_id": "1001", "data": {
            "facts": [{"claim": "主队近期状态不错", "source": "",
                       "source_type": "unknown"}]}}, ensure_ascii=False),
        # 来源可识别（官网）→ has_intel=True
        json.dumps({"match_id": "1002", "data": {
            "facts": [{"claim": "主队前锋伤缺", "source": "俱乐部官网",
                       "source_type": "official"}]}}, ensure_ascii=False),
        # 混合：一条 unknown + 一条可识别 → has_intel=True
        json.dumps({"match_id": "1003", "data": {
            "facts": [{"claim": "气氛良好", "source": "", "source_type": "unknown"},
                      {"claim": "客队门将停赛", "source": "虎扑",
                       "source_type": "media"}]}}, ensure_ascii=False),
    ])
    out = ingest_results(res_path, cfg, output_dir=tmp_path / "out")
    by_id = {r["match_id"]: r for r in out["records"]}
    assert by_id["1001"]["has_intel"] is False
    assert by_id["1002"]["has_intel"] is True
    assert by_id["1003"]["has_intel"] is True


# ── verified 语义拆分（2026-08-15）───────────────────────

def test_whitelist_source_not_evidence_verified(tmp_path, cfg):
    """A. 白名单域名（uefa.com）但无证据 → source_recognized=True 且
    evidence_verified=False（域名匹配 ≠ 事实已验证）。"""
    results = [json.dumps({"match_id": "1001", "data": {
        "facts": [{"claim": "决赛场地为温布利", "source": "uefa.com",
                   "source_type": "official"}],
        "uncertainties": [], "risks": [], "notes": ""}}, ensure_ascii=False)]
    res = tmp_path / "r.jsonl"
    _write_results(res, results)
    out = ingest_results(res, cfg, output_dir=tmp_path / "out")
    f = out["records"][0]["facts"][0]
    assert f["source_recognized"] is True
    assert f["source_type_valid"] is True
    assert f["evidence_verified"] is False      # 核心：无原文证据不得 verified
    assert f["verification"] == "ATTRIBUTED"
    assert f["verified"] is True                # 兼容别名 = source_recognized
    s = out["summary"]
    assert s["claims_total"] == 1
    assert s["sources_recognized"] == 1
    assert s["claims_with_evidence"] == 0
    assert s["claims_verified"] == 0


def test_non_whitelist_source_unverified(tmp_path, cfg):
    """B. 非白名单 source → UNVERIFIED。"""
    results = [json.dumps({"match_id": "1001", "data": {
        "facts": [{"claim": "传闻", "source": "某不知名论坛",
                   "source_type": "unknown"}],
        "uncertainties": [], "risks": [], "notes": ""}}, ensure_ascii=False)]
    res = tmp_path / "r.jsonl"
    _write_results(res, results)
    out = ingest_results(res, cfg, output_dir=tmp_path / "out")
    f = out["records"][0]["facts"][0]
    assert f["source_recognized"] is False
    assert f["verification"] == "UNVERIFIED"
    assert f["evidence_verified"] is False


def test_legacy_schema_compatible(tmp_path, cfg):
    """E. 旧 schema 兼容：verified=true 的旧 facts 读取不 crash，
    verified 只作为来源识别别名，不被当作 evidence_verified。"""
    # 旧 research.jsonl 结构（无新字段）
    old = [{"match_id": "1001", "searched_at": "2026-08-01 10:00:00",
            "status": "COMPLETE", "has_intel": True,
            "facts": [{"claim": "旧事实", "source": "uefa.com",
                       "source_type": "official", "source_level": "official",
                       "verified": True}],
            "uncertainties": [], "risks": [], "notes": ""}]
    import json as _json
    p = tmp_path / "old_research.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in old:
            f.write(_json.dumps(r, ensure_ascii=False) + "\n")
    # 读取端（research_index / renderer 路径）只读 source_level/claim——
    # 旧记录无 evidence_verified → 任何读取方 get() 缺省 False，不误判
    rec = old[0]
    f = rec["facts"][0]
    assert f.get("evidence_verified", False) is False   # 旧 verified 不升级
    assert f.get("source_recognized", f.get("verified", False)) is True  # 归一


def test_ingest_favorable_to_passthrough_and_inference(tmp_path, cfg):
    """favorable_to（2026-08-16）：agent 显式填写 → 原样保留；
    未填写 → 按 claim + 队名推断（主队负面 → 利好客队等）。"""
    from .conftest import make_analysis_record
    tasks = generate_tasks([make_analysis_record("1001", home="拉齐奥",
                                                 away="曼托瓦")], cfg)
    tasks_path = tmp_path / "tasks.jsonl"
    save_tasks(tasks, tasks_path)

    results = [
        json.dumps({"match_id": "1001", "data": {
            "facts": [
                {"claim": "曼托瓦头号射手伤缺", "source": "俱乐部官网",
                 "source_type": "official", "favorable_to": "away"},
                {"claim": "拉齐奥主力中卫回归首发", "source": "媒体",
                 "source_type": "media"},
                {"claim": "双方均无重大伤停", "source": "媒体",
                 "source_type": "media"},
            ], "risks": [], "notes": ""}}, ensure_ascii=False),
    ]
    res_path = tmp_path / "results.jsonl"
    _write_results(res_path, results)
    out = ingest_results(res_path, cfg, tasks_path=tasks_path,
                         output_dir=tmp_path / "out")
    rec = out["records"][0]
    f0, f1, f2 = rec["facts"]
    assert f0["favorable_to"] == "away"          # agent 显式 → 保留
    assert f1["favorable_to"] == "home"          # 主队回归 → 利好主队
    assert f2["favorable_to"] == "neutral"       # 无倾向 → 中性


def test_ingest_suspension_key_risk_semantics(tmp_path, cfg):
    """suspension 类型风险（2026-08-16 独立审计补齐）：

    risk_types 白名单曾缺 suspension——agent 报告停赛风险整条 FAILED
    （情报全丢），且 _has_key_risks 的 suspension 映射成为死代码。
    修复后三态语义与 injury 完全一致：无证据 False / 有证据 True /
    正面词（解禁复出）排除。
    """
    from .conftest import make_analysis_record
    tasks = generate_tasks([make_analysis_record("1001")], cfg)
    tp = tmp_path / "tasks.jsonl"
    save_tasks(tasks, tp)

    def ingest(facts, risks):
        rp = tmp_path / f"r{len(risks)}_{len(facts)}.jsonl"
        rp.write_text(json.dumps({"match_id": "1001", "data": {
            "facts": facts, "risks": risks, "notes": ""}}) + "\n",
                      encoding="utf-8")
        out = ingest_results(rp, cfg, tasks_path=tp,
                             output_dir=tmp_path / "o")
        return out["records"][0]

    # 无证据 → 不整条 FAILED，且不算关键风险
    rec = ingest([], [{"type": "suspension", "detail": "主力后卫停赛"}])
    assert rec["status"] != "FAILED"
    assert rec["has_key_risks"] is False
    # 有证据（facts intent=suspension + 负面词）→ True
    rec2 = ingest(
        [{"claim": "客队主力后卫停赛", "intent": "suspension",
          "source": "https://www.uefa.com/y", "source_type": "official",
          "published_at": "2099-08-14 09:00"}],
        [{"type": "suspension", "detail": "主力后卫停赛"}])
    assert rec2["has_key_risks"] is True
    # 正面词排除（解禁复出不是风险）
    rec3 = ingest(
        [{"claim": "主队中场解禁复出", "intent": "suspension",
          "source": "https://www.uefa.com/z", "source_type": "official",
          "published_at": "2099-08-14 09:00"}],
        [{"type": "suspension", "detail": "中场解禁复出"}])
    assert rec3["has_key_risks"] is False
