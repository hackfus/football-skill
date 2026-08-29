"""Schema 校验与来源级别测试。"""
import pytest

from stage6_research.schema import validate_result, parse_result_line, SchemaError
from stage6_research.source_policy import judge_source_level


def _valid():
    return {
        "facts": [{"claim": "主队主力前锋伤缺", "source": "俱乐部官网",
                   "source_type": "official"}],
        "uncertainties": ["客队轮换未知"],
        "risks": [{"type": "injury", "detail": "主队前锋拉伤"}],
        "notes": "赛前发布会确认",
    }


def test_valid_result(cfg):
    r = validate_result(_valid(), cfg)
    assert r["facts"][0]["claim"] == "主队主力前锋伤缺"
    assert r["risks"][0]["type"] == "injury"
    assert r["uncertainties"] == ["客队轮换未知"]


def test_probability_fields_rejected(cfg):
    """LLM 不能改概率：任何概率/EV 字段被拒绝。"""
    bad = _valid()
    bad["p_1x2"] = [0.5, 0.3, 0.2]
    with pytest.raises(SchemaError, match="被禁止"):
        validate_result(bad, cfg)

    bad2 = _valid()
    bad2["ev"] = 0.15
    with pytest.raises(SchemaError):
        validate_result(bad2, cfg)

    bad3 = _valid()
    bad3["facts"][0]["probability"] = 0.6
    with pytest.raises(SchemaError):
        validate_result(bad3, cfg)

    bad4 = _valid()
    bad4["notes"] = "该队 EV=15% 值得关注"
    with pytest.raises(SchemaError):
        validate_result(bad4, cfg)


def test_facts_required(cfg):
    """2026-08-16：空 facts 允许（agent 明确返回无结果 → NO_SEARCH_RESULTS）；
    缺 facts 键仍是错误。"""
    assert validate_result({"facts": []}, cfg)["facts"] == []
    with pytest.raises(SchemaError, match="facts"):
        validate_result({}, cfg)


def test_fact_claim_required(cfg):
    with pytest.raises(SchemaError):
        validate_result({"facts": [{"source": "x", "source_type": "media"}]}, cfg)


def test_invalid_source_type(cfg):
    with pytest.raises(SchemaError, match="source_type"):
        validate_result({"facts": [{"claim": "x", "source": "s",
                                    "source_type": "权威"}]}, cfg)


def test_invalid_risk_type(cfg):
    with pytest.raises(SchemaError, match="type"):
        validate_result({"facts": [{"claim": "x", "source": "s",
                                    "source_type": "media"}],
                         "risks": [{"type": "referee", "detail": "裁判"}]}, cfg)


def test_defaults_applied(cfg):
    r = validate_result({"facts": [{"claim": "x", "source": "s",
                                    "source_type": "media"}]}, cfg)
    assert r["uncertainties"] == []
    assert r["risks"] == []
    assert r["notes"] == ""


def test_parse_result_line_tolerant(cfg):
    assert parse_result_line("", cfg) is None
    assert parse_result_line("{bad json", cfg) is None
    assert parse_result_line("not json", cfg) is None
    ok = parse_result_line('{"facts": [{"claim": "x", "source": "s", '
                           '"source_type": "media"}]}', cfg)
    assert ok is not None


# ── 来源级别（2026-08-15 语义拆分）────────────────────────

def test_source_level_official():
    """白名单域名 → source_recognized=True（≠ evidence_verified）。"""
    level, recognized, d = judge_source_level("俱乐部官网", "official")
    assert level == "official" and recognized is True
    assert d["source_recognized"] is True
    assert d["source_type_valid"] is True
    # 关键语义：域名白名单 ≠ 事实已验证（当前工具链无原文验证 → 恒 False）
    assert d["evidence_verified"] is False
    assert d["verification"] == "ATTRIBUTED"


def test_source_level_media():
    level, recognized, d = judge_source_level("https://www.bbc.com/sport", "media")
    assert level == "media" and recognized is True
    assert d["verification"] == "ATTRIBUTED"


def test_source_level_social():
    level, recognized, _ = judge_source_level("https://twitter.com/ClubNews", "social")
    assert level == "social" and recognized is True


def test_source_level_mismatch_not_verified():
    """LLM 声称 official 但本地判定 media → source_type_valid=False。"""
    level, recognized, d = judge_source_level("https://www.bbc.com/sport", "official")
    assert level == "media" and recognized is True
    assert d["source_type_valid"] is False


def test_source_level_unknown():
    level, recognized, d = judge_source_level("某不知名论坛", "unknown")
    assert level == "unknown" and recognized is False
    assert d["verification"] == "UNVERIFIED"


def test_source_level_empty_source():
    level, recognized, d = judge_source_level("", "media")
    assert level == "unknown" and recognized is False
    assert d["verification"] == "UNVERIFIED"


# ── favorable_to（利好主队/利好客队标识，2026-08-16） ─────────────

def test_favorable_to_normalize():
    from stage6_research.schema import normalize_favorable_to
    assert normalize_favorable_to("home") == "home"
    assert normalize_favorable_to("主队") == "home"
    assert normalize_favorable_to("AWAY") == "away"
    assert normalize_favorable_to("客队") == "away"
    assert normalize_favorable_to("中性") == "neutral"
    assert normalize_favorable_to(None) is None
    assert normalize_favorable_to("x/y") is None   # 非法值 → None（ingest 推断）


def test_favorable_to_validate_passthrough(cfg):
    v = _valid()
    v["facts"][0]["favorable_to"] = "away"
    r = validate_result(v, cfg)
    assert r["facts"][0]["favorable_to"] == "away"
    # 未填 → None（留给 ingest 用队名推断，不因缺字段丢维度）
    r2 = validate_result(_valid(), cfg)
    assert r2["facts"][0]["favorable_to"] is None


@pytest.mark.parametrize("claim,home,away,expect", [
    ("主队主力前锋伤愈复出，利好主队", "拉齐奥", "曼托瓦", "home"),
    ("客队主力后卫停赛", "拉齐奥", "曼托瓦", "home"),
    ("拉齐奥主力中卫回归首发", "拉齐奥", "曼托瓦", "home"),
    ("曼托瓦头号射手伤缺", "拉齐奥", "曼托瓦", "home"),
    ("拉齐奥官方宣布与主帅续约", "拉齐奥", "曼托瓦", "neutral"),
    ("双方均无重大伤停，预计正常首发", "拉齐奥", "曼托瓦", "neutral"),
    ("客队状态出色，近期三连胜", "拉齐奥", "曼托瓦", "away"),
    ("主队停赛两名主力，客队也有伤缺", "拉齐奥", "曼托瓦", "neutral"),
    ("Favor away: the visitors are in excellent form", "拉齐奥", "曼托瓦", "away"),
    ("", "拉齐奥", "曼托瓦", "neutral"),
])
def test_infer_favorable_to(claim, home, away, expect):
    from stage6_research.schema import infer_favorable_to
    assert infer_favorable_to(claim, home, away) == expect
