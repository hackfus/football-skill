"""Team Entity Resolver 测试（2026-08-15）：多语言别名、归一化、防误合并、fallback。"""
import json
import sqlite3

from stage6_research.team_entity import (
    EntityResolver, TeamEntity, normalize_name)
from stage6_research.tasks import build_task


def _tr_conn(tmp_path, rows=None):
    """构造临时训练库（teams 表，仅中文结构化名）。"""
    db = tmp_path / "tr.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE teams (team_id TEXT, names TEXT, last_seen TEXT)")
    for tid, names in (rows or []):
        conn.execute("INSERT INTO teams VALUES (?, ?, '2026-08-15')",
                     (tid, json.dumps(names, ensure_ascii=False)))
    conn.commit()
    return conn


def _aliases(tmp_path, data):
    p = tmp_path / "aliases.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


def test_resolve_urawa_multilingual(tmp_path):
    """A. 浦和红钻 → 浦和レッズ / Urawa Red Diamonds（当地语言+英文）。"""
    tr = _tr_conn(tmp_path, [("188", ["浦和红钻"])])
    aliases = _aliases(tmp_path, {
        "188": {"country": "日本", "local_language": "ja", "aliases": {
            "local": ["浦和レッズ"],
            "english": ["Urawa Red Diamonds"],
            "short": ["浦和", "Urawa Reds"]}}})
    r = EntityResolver(tr, aliases)
    ent = r.resolve(team_id="188", raw_name="浦和红钻")
    assert ent.team_id == "188"
    assert ent.canonical_name == "浦和红钻"
    assert ent.country == "日本" and ent.local_language == "ja"
    names = ent.search_names()
    assert names[0] == "浦和レッズ"          # 当地语言优先
    assert "Urawa Red Diamonds" in names
    assert "浦和红钻" in names and "Urawa Reds" in names
    assert ent.alias_missing is False
    tr.close()


def test_resolve_korean_local_name(tmp_path):
    """B. 韩国球队本地韩文名（FC首尔 → FC서울）。"""
    tr = _tr_conn(tmp_path, [("741", ["FC首尔"])])
    aliases = _aliases(tmp_path, {
        "741": {"country": "韩国", "local_language": "ko", "aliases": {
            "local": ["FC서울"], "english": ["FC Seoul"], "chinese": ["FC首尔"]}}})
    r = EntityResolver(tr, aliases)
    ent = r.resolve("741", "FC首尔")
    assert ent.aliases["local"] == ["FC서울"]
    assert ent.search_names()[0] == "FC서울"
    tr.close()


def test_turkish_accent_normalization(tmp_path):
    """C. 土耳其带重音字符球队：Fenerbahçe 与 Fenerbahce 归一化后同键。"""
    tr = _tr_conn(tmp_path, [("999", ["费内巴切"])])
    aliases = _aliases(tmp_path, {
        "999": {"country": "土耳其", "local_language": "tr", "aliases": {
            "local": ["Fenerbahçe SK"], "english": ["Fenerbahce"]}}})
    r = EntityResolver(tr, aliases)
    assert normalize_name("Fenerbahçe") == normalize_name("Fenerbahce")
    # 通过英文名（无重音）能查到同一实体（team_id 不变）
    ent = r.resolve(team_id=None, raw_name="Fenerbahce")
    assert ent is not None and ent.team_id == "999"
    tr.close()


def test_alias_normalization_variants(tmp_path):
    """D. 同一 alias 大小写/空格/全角半角归一化后合并为同一实体。"""
    tr = _tr_conn(tmp_path, [("200", ["浦和红钻"])])
    aliases = _aliases(tmp_path, {
        "200": {"aliases": {"english": ["Urawa  Red  Diamonds"],
                            "chinese": ["浦和红钻"]}}})
    r = EntityResolver(tr, aliases)
    # 各种变体归一化后都指向 200
    for variant in ("urawa red diamonds", "Urawa Red Diamonds",
                    "ｕｒａｗａ　ｒｅｄ　ｄｉａｍｏｎｄｓ"):  # 全角
        ent = r.resolve(team_id=None, raw_name=variant)
        assert ent.team_id == "200", variant
    # 原始官方名不被破坏（canonical 保持训练库名）
    assert r.get("200").canonical_name == "浦和红钻"
    tr.close()


def test_u21_not_merged_with_first_team(tmp_path):
    """E. U21/女足/B队 与一线队是独立 team_id，绝不误合并。"""
    tr = _tr_conn(tmp_path, [
        ("484", ["全北现代"]),
        ("60898", ["全北现代B队"]),
        ("5600", ["浦和红钻女足"]),
        ("188", ["浦和红钻"]),
    ])
    r = EntityResolver(tr)
    # raw_name 精确匹配：不把"全北现代B队"匹配到"全北现代"
    ent_b = r.resolve(team_id=None, raw_name="全北现代B队")
    assert ent_b.team_id == "60898"
    ent_first = r.resolve(team_id=None, raw_name="全北现代")
    assert ent_first.team_id == "484"
    ent_w = r.resolve(team_id=None, raw_name="浦和红钻女足")
    assert ent_w.team_id == "5600"
    ent_m = r.resolve(team_id=None, raw_name="浦和红钻")
    assert ent_m.team_id == "188"
    tr.close()


def test_alias_missing_fallback(tmp_path):
    """F. 无当地语言 alias → 降级 raw_name，alias_missing=true，不 crash。"""
    tr = _tr_conn(tmp_path, [("300", ["天狼星"])])
    r = EntityResolver(tr)   # 无静态 alias
    ent = r.resolve(team_id="300", raw_name="天狼星")
    assert ent.team_id == "300"
    assert ent.canonical_name == "天狼星"
    assert ent.alias_missing is True             # 诊断标记
    assert ent.search_names() == ["天狼星"]      # 降级 raw
    # 完全未知球队（无 team_id、名称不在索引）→ fallback 实体，不 crash
    ent2 = r.resolve(team_id=None, raw_name="某不知名球队")
    assert ent2.team_id == ""
    assert ent2.alias_missing is True
    tr.close()


def test_team_id_is_identity_never_replaced(tmp_path):
    """G. team_id 始终是 identity：raw_name 与别名不一致时不换实体。"""
    tr = _tr_conn(tmp_path, [("188", ["浦和红钻"]), ("5600", ["浦和红钻女足"])])
    aliases = _aliases(tmp_path, {
        "188": {"aliases": {"local": ["浦和レッズ"], "english": ["Urawa Red Diamonds"]}}})
    r = EntityResolver(tr, aliases)
    # 显式 team_id=188 + raw_name="浦和红钻女足"（不一致）→ 仍是 188（不静默换实体）
    ent = r.resolve(team_id="188", raw_name="浦和红钻女足")
    assert ent.team_id == "188"
    assert ent.canonical_name == "浦和红钻"
    tr.close()


def test_build_task_uses_resolver_names(tmp_path):
    """build_task 集成：多语言搜索名进入任务（home_names/away_names + 搜索词）。"""
    tr = _tr_conn(tmp_path, [("188", ["浦和红钻"]), ("741", ["FC首尔"])])
    aliases = _aliases(tmp_path, {
        "188": {"aliases": {"local": ["浦和レッズ"], "english": ["Urawa Red Diamonds"]}},
        "741": {"aliases": {"local": ["FC서울"], "english": ["FC Seoul"]}}})
    r = EntityResolver(tr, aliases)
    match = {"match_id": "m1", "league_name": "日职", "home_team": "浦和红钻",
             "away_team": "FC首尔", "kickoff": "2026-08-15 20:00",
             "team_ids": {"home": "188", "away": "741"}}
    cfg = {"max_queries_per_match": 8}
    task = build_task(match, cfg, resolver=r)
    assert task["home_names"][0] == "浦和レッズ"
    assert task["away_names"][0] == "FC서울"
    assert "Urawa Red Diamonds" in task["home_names"]
    assert task["home_team_id"] == "188" and task["away_team_id"] == "741"
    assert task["alias_missing"] is False
    blob = json.dumps(task, ensure_ascii=False)
    assert "浦和レッズ" in blob and "FC서울" in blob   # objective/搜索词含本地名
    tr.close()


def test_build_task_without_resolver_fallback(tmp_path):
    """resolver 缺失 → 降级 raw 名 + alias_missing 标记（不 crash）。"""
    match = {"match_id": "m2", "league_name": "英甲", "home_team": "皮亚斯特",
             "away_team": "KS莫摩斯", "kickoff": "2026-08-15 20:00",
             "team_ids": {"home": "1041", "away": "30033"}}
    task = build_task(match, {"max_queries_per_match": 8}, resolver=None)
    assert task["home_names"] == ["皮亚斯特"]
    assert task["alias_missing"] is True
    assert task["home_team_id"] == "1041"   # team_id 仍透传（identity 保留）


def test_conflicting_raw_name_not_leaked_into_search(tmp_path):
    """H2. 审计修复：team_id 权威命中时，冲突 raw_name（如"浦和红钻女足"）
    绝不混入 search_names（防错误实体名称泄漏进搜索词）。"""
    tr = _tr_conn(tmp_path, [("188", ["浦和红钻"]), ("5600", ["浦和红钻女足"])])
    aliases = _aliases(tmp_path, {
        "188": {"aliases": {"local": ["浦和レッズ"], "english": ["Urawa Red Diamonds"]}}})
    r = EntityResolver(tr, aliases)
    ent = r.resolve(team_id="188", raw_name="浦和红钻女足")
    assert ent.team_id == "188"
    names = ent.search_names()
    assert "浦和红钻女足" not in names      # 冲突 raw 不泄漏
    assert "浦和レッズ" in names and "浦和红钻" in names
    # fallback 未解析实体仍以 raw 为搜索名（不 crash）
    ent2 = r.resolve(team_id=None, raw_name="某不知名队")
    assert ent2.search_names() == ["某不知名队"]
    tr.close()
