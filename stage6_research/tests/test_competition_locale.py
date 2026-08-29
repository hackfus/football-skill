"""Competition Locale Resolver 测试（2026-08-16）：赛事 → 国家 → 搜索语言。"""
import json
import sqlite3

from stage6_research.competition_locale import CompetitionLocaleResolver
from stage6_research.team_entity import EntityResolver


def _locale_resolver(tmp_path=None):
    return CompetitionLocaleResolver("data/competition_locales.json")


def _team_resolver(tmp_path):
    db = tmp_path / "tr.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE teams (team_id TEXT, names TEXT, last_seen TEXT)")
    for tid, names in [("188", ["浦和红钻"]), ("203", ["神户胜利船"]),
                       ("741", ["FC首尔"]), ("484", ["全北现代"])]:
        conn.execute("INSERT INTO teams VALUES (?, ?, 'x')",
                     (tid, json.dumps(names, ensure_ascii=False)))
    conn.commit()
    # 加载真实静态 alias（country/local_language 来自 team_aliases.json）
    return EntityResolver(conn, aliases_path="data/team_aliases.json")


def _entities(tmp_path):
    """浦和红钻(JP) 与 FC首尔(KR) 的 TeamEntity（洲际测试用）。"""
    r = _team_resolver(tmp_path)
    return r.resolve("188", "浦和红钻"), r.resolve("741", "FC首尔")


def _profile(locale, name, comp_id=None, home=None, away=None):
    return locale.resolve(competition_id=comp_id, league_name=name,
                          home_entity=home, away_entity=away)


def test_england_premier_league(tmp_path):
    """A. 英超 → en-GB。"""
    p = _profile(_locale_resolver(), "英超")
    assert p.competition_key == "eng_premier_league"
    assert p.country == "GB" and p.languages == ["en"] and p.market == "en-GB"
    assert p.locale_resolution_fallback is False


def test_spain_la_liga(tmp_path):
    """B. 西甲 → es-ES（且不误匹配 墨西甲/巴甲）。"""
    p = _profile(_locale_resolver(), "西甲")
    assert p.competition_key == "esp_la_liga"
    assert p.market == "es-ES"
    # 墨西甲不误归一为西甲
    p2 = _profile(_locale_resolver(), "墨西甲春")
    assert p2.competition_key != "esp_la_liga"


def test_japan_j1(tmp_path):
    """C. 日职（含变体 日职联/J1）→ ja-JP。"""
    r = _locale_resolver()
    for name in ("日职", "日职联", "J1", "J1联赛"):
        p = _profile(r, name)
        assert p.competition_key == "jpn_j1_league", name
        assert p.country == "JP" and p.market == "ja-JP"
        assert "ja" in p.languages


def test_korea_k_league_1(tmp_path):
    """D. K League 1 → ko-KR。"""
    p = _profile(_locale_resolver(), "K League 1")
    assert p.competition_key == "kor_k_league_1"
    assert p.country == "KR" and p.market == "ko-KR"
    assert "ko" in p.languages


def test_brazil_serie_a(tmp_path):
    """E. 巴甲/巴西甲 → pt-BR。"""
    r = _locale_resolver()
    for name in ("巴甲", "巴西甲"):
        p = _profile(r, name)
        assert p.competition_key == "bra_serie_a", name
        assert p.market == "pt-BR"


def test_argentina_primera(tmp_path):
    """F. 阿甲 → es-AR。"""
    p = _profile(_locale_resolver(), "阿甲")
    assert p.competition_key == "arg_primera"
    assert p.market == "es-AR"


def test_saudi_pro_league(tmp_path):
    """G. 沙特联 → ar-SA。"""
    p = _profile(_locale_resolver(), "沙特联")
    assert p.competition_key == "ksa_pro_league"
    assert p.market == "ar-SA"
    assert "ar" in p.languages


def test_intercontinental_team_locales(tmp_path):
    """H. 欧冠：日本球队 vs 西班牙球队 → 球队当地语言(ja) + 西语(es) + 英文(en)。"""
    jp_ent, kr_ent = _entities(tmp_path)
    # 西班牙球队实体（静态 alias 不含西甲球队——用 country 配置模拟）
    es_ent = type("E", (), {"country": "ES", "team_id": "x", "canonical_name": "皇马",
                            "raw_name": "皇马", "alias_missing": True, "aliases": {}})()
    p = _profile(_locale_resolver(), "欧冠", home=jp_ent, away=es_ent)
    assert p.competition_key == "uefa_champions_league"
    assert p.intercontinental is True
    langs = p.languages
    assert "ja" in langs and "es" in langs and "en" in langs   # 多通道搜索
    assert p.market == "en-GB"     # primary market 不变


def test_unrecognized_competition_fallback(tmp_path):
    """I. 未识别 competition → 球队 country → 语言；无球队 → en + fallback 标记。"""
    r = _locale_resolver()
    jp_ent, kr_ent = _entities(tmp_path)
    p = _profile(r, "某不知名联赛", home=jp_ent)
    assert p.locale_resolution_fallback is True
    assert "ja" in p.languages
    # 完全未知（无球队信息）→ en
    p2 = _profile(r, "某不知名联赛")
    assert p2.languages == ["en"] and p2.locale_resolution_fallback is True


def test_k_league_1_vs_2_not_merged(tmp_path):
    """J. K League 1 与 K League 2 不错误归一。"""
    r = _locale_resolver()
    p1 = _profile(r, "K League 1")
    p2 = _profile(r, "K League 2")
    assert p1.competition_key == "kor_k_league_1"
    assert p2.competition_key == "kor_k_league_2"
    assert p1.competition_key != p2.competition_key
    # K2 中文名
    p3 = _profile(r, "K2")
    assert p3.competition_key == "kor_k_league_2"


def test_build_task_locale_output(tmp_path):
    """build_task 输出 locale 字段（competition_key/preferred_languages/search_locale）。"""
    from stage6_research.tasks import build_task
    locale = _locale_resolver()
    match = {"match_id": "m1", "league_name": "日职", "home_team": "浦和红钻",
             "away_team": "FC首尔", "kickoff": "2026-08-16 20:00",
             "competition_id": "99", "team_ids": {"home": "188", "away": "741"}}
    task = build_task(match, {"max_queries_per_match": 8},
                      locale_resolver=locale)
    loc = task["locale"]
    assert loc["competition_key"] == "jpn_j1_league"
    assert loc["preferred_languages"] == ["ja", "en"]
    assert loc["search_locale"] == "ja-JP"
    assert loc["competition_id"] == "99"
    blob = json.dumps(task, ensure_ascii=False)
    assert "ja-JP" in blob and "优先使用当地语言" in blob


def test_competition_id_resolves_profile(tmp_path):
    """competition_id 优先：训练库 id → 中文名 → profile（league_name 变体也可解析）。"""
    db = tmp_path / "tr.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE matches_train (competition_id TEXT, competition_name TEXT)")
    conn.execute("INSERT INTO matches_train VALUES ('16', '荷甲')")
    conn.execute("INSERT INTO matches_train VALUES ('7', '英超')")
    conn.commit()
    r = CompetitionLocaleResolver("data/competition_locales.json", tr_conn=conn)
    conn.close()
    # id=16 → 荷甲 → ned_eredivisie（league_name 即使缺失/变体也能解析）
    p = r.resolve(competition_id="16", league_name=None)
    assert p.competition_key == "ned_eredivisie"
    assert p.market == "nl-NL"
    assert p.competition_id == "16"
    # id=7 → 英超 → eng_premier_league（英文名变体也命中）
    p2 = r.resolve(competition_id="7", league_name="EPL 2026")
    assert p2.competition_key == "eng_premier_league"
    # 未知 id → league_name 匹配仍工作
    p3 = r.resolve(competition_id="99999", league_name="西甲")
    assert p3.competition_key == "esp_la_liga"


def test_whitelist_forwards_competition_id(tmp_path, cfg):
    """select_research_targets → task：sclass_id 透传为 competition_id。"""
    from stage6_research.tasks import select_research_targets, generate_tasks
    from stage6_research.competition_locale import CompetitionLocaleResolver
    cfg["research_league_priority"] = ["荷甲"]
    ana = {"1001": {"match_id": "1001", "sclass_id": "16",
                    "league_name": "荷甲",
                    "home_team": "主", "away_team": "客",
                    "kickoff": "2099-08-16 20:00",
                    "team_ids": {"home": "188", "away": "741"}}}
    rank = {"match_id": "1001", "market_type": "1x2", "selection": "home",
            "line": None, "is_executable": True, "decision": "CANDIDATE",
            "base_stars": 2, "base_score": 70.0}
    targets, _ = select_research_targets([rank], ana, cfg)
    assert targets[0]["competition_id"] == "16"
    lr = CompetitionLocaleResolver("data/competition_locales.json")
    task = generate_tasks(targets, cfg, resolver=None, locale_resolver=lr)[0]
    assert task["match_id"] == "1001"
