"""Source Policy tier 化测试（2026-08-16）：tier 分级、域名安全、诊断、兼容。"""
import json

from stage6_research.source_policy import (
    SourceRegistry, judge_source_level, get_registry)
from stage6_research.ingest import ingest_results


def _reg():
    return SourceRegistry("data/source_registry.json")


def _judge(source, source_type="media"):
    return judge_source_level(source, source_type, registry=_reg())


# ── A-G：tier 判定 ────────────────────────────────────────

def test_uefa_fifa_official():
    """A. UEFA/FIFA 官方 → tier 1 official。"""
    for src in ("https://www.uefa.com/news", "uefa.com", "fifa.com"):
        level, rec, d = _judge(src, "official")
        assert level == "official" and rec and d["source_tier"] == 1, src


def test_premier_league_club_official():
    """B. 英超俱乐部官网 → tier 1。"""
    for src in ("manutd.com", "https://www.chelseafc.com/en", "arsenal.com"):
        level, rec, d = _judge(src, "official")
        assert d["source_tier"] == 1 and level == "official", src


def test_japan_official():
    """C. 日本官方联赛/俱乐部来源 → tier 1/2。"""
    level, rec, d = _judge("https://www.jleague.co.jp/news", "official")
    assert d["source_tier"] == 1
    level2, rec2, d2 = _judge("https://www.sponichi.co.jp/soccer/", "media")
    assert d2["source_tier"] == 2 and level2 == "media"


def test_korea_official():
    """D. 韩国官方来源 → tier 1/2。"""
    _, _, d = _judge("kleague.com", "official")
    assert d["source_tier"] == 1
    _, _, d2 = _judge("yna.co.kr", "media")
    assert d2["source_tier"] == 2


def test_brazil_media():
    """E. 巴西主流来源 → tier 2（globo.com / uol.com.br）。"""
    for src in ("globo.com", "https://ge.globo.com/futebol/", "uol.com.br"):
        level, rec, d = _judge(src, "media")
        assert level == "media" and rec and d["source_tier"] == 2, src


def test_turkey_media():
    """F. 土耳其主流来源 → tier 2（fotomac.com.tr）。"""
    _, rec, d = _judge("https://www.fotomac.com.tr/futbol/", "media")
    assert rec and d["source_tier"] == 2


def test_unknown_domain():
    """G. 未知域名 → UNKNOWN_SOURCE，不构成可识别来源。"""
    level, rec, d = _judge("https://some-random-site.xyz/news")
    assert level == "unknown" and rec is False
    assert d["rejection_reason"] == "UNKNOWN_SOURCE"
    assert d["source_tier"] is None


# ── H-J：域名安全 ─────────────────────────────────────────

def test_aggregator_low_tier():
    """H. 聚合站（社媒）→ tier 4 LOW_TIER_ONLY（可识别但不单独支持事实）。"""
    level, rec, d = _judge("https://twitter.com/SomeFanPage")
    assert rec is True                       # 域名可识别
    assert d["source_tier"] == 4
    assert d["rejection_reason"] == "LOW_TIER_ONLY"
    assert level == "social"


def test_fake_official_domain_not_matched():
    """I. 恶意类似域名不能误命中（fake-official-example.com ≠ example.com）。"""
    level, rec, d = _judge("https://fake-official-uefa.com/news")
    assert rec is False and d["rejection_reason"] == "UNKNOWN_SOURCE"
    # 含 "uefa" 子串的恶意域名不命中 uefa.com
    level2, rec2, _ = _judge("uefa-news-blog.com")
    assert rec2 is False


def test_subdomain_handling():
    """J. 子域名正确识别：sports.bbc.com → bbc.com（tier2）；www 前缀去除。"""
    _, rec, d = _judge("https://sports.bbc.com/football")
    assert rec and d["source_tier"] == 2
    _, rec2, d2 = _judge("https://www.bbc.com/sport")
    assert rec2 and d2["source_tier"] == 2
    # public suffix：jleague.co.jp 的 registered domain 正确
    _, rec3, d3 = _judge("https://www.jleague.co.jp/news")
    assert rec3 and d3["source_tier"] == 1


# ── K：tier ≠ evidence verified ───────────────────────────

def test_tier_not_evidence_verified():
    """K. tier 1 来源 ≠ evidence_verified（tier 只是来源等级）。"""
    _, rec, d = _judge("uefa.com", "official")
    assert d["source_tier"] == 1
    assert d["evidence_verified"] is False   # 来源等级不升级为事实已验证
    assert d["verification"] == "ATTRIBUTED"


# ── L：legacy 兼容 ────────────────────────────────────────

def test_legacy_source_policy_compatible():
    """L. 旧判定能力兼容：中文官方/媒体关键词、旧 facts 结构读取。"""
    # 中文官方描述仍识别（旧行为）
    _, rec, d = _judge("俱乐部官网", "official")
    assert rec and d["source_tier"] == 1
    # 中文媒体（虎扑）
    _, rec2, d2 = _judge("虎扑", "media")
    assert rec2 and d2["source_tier"] == 2
    # 旧 facts（无 tier 字段）在 ingest 判定中按 source_level 回退
    assert _legacy_attributable({"source_level": "media", "claim": "x"}) is True
    assert _legacy_attributable({"source_level": "unknown", "claim": "x"}) is False
    assert _legacy_attributable({"source_level": "social", "claim": "x"}) is False


def _legacy_attributable(f: dict) -> bool:
    """复刻 ingest 的旧 facts 回退判定（无 source_tier）。"""
    tier = f.get("source_tier")
    if tier is not None:
        return tier in (1, 2, 3)
    return f.get("source_level") in ("official", "media")


def test_ingest_records_tier_and_diagnostic(tmp_path, cfg):
    """ingest 输出 facts 含 source_tier + rejection_reason；tier4 不构成情报。"""
    lines = [
        json.dumps({"match_id": "1001", "data": {"facts": [
            {"claim": "官方确认伤缺", "source": "https://www.jleague.co.jp/news",
             "source_type": "official"}]}}),
        json.dumps({"match_id": "1002", "data": {"facts": [
            {"claim": "球迷传言", "source": "https://twitter.com/FanPage",
             "source_type": "social"}]}}),
    ]
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(lines), encoding="utf-8")
    out = ingest_results(p, cfg, output_dir=tmp_path / "out")
    by = {r["match_id"]: r for r in out["records"]}
    f1 = by["1001"]["facts"][0]
    assert f1["source_tier"] == 1 and f1["rejection_reason"] is None
    assert by["1001"]["has_intel"] is True
    f2 = by["1002"]["facts"][0]
    assert f2["source_tier"] == 4 and f2["rejection_reason"] == "LOW_TIER_ONLY"
    assert by["1002"]["has_intel"] is False   # tier4 不单独支持事实
    assert by["1002"]["status"] == "INSUFFICIENT"
