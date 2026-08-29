"""Decide 端到端测试：输入加载、报价复核、判定分布、ledger。"""
import json

from stage7_decision.decide import decide
from .conftest import make_candidate, make_analysis, make_research, make_football_db, NOW


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _setup(tmp_path, cfg):
    """构造 value/analysis/research/football.db。"""
    value = [
        make_candidate("1001", ev=0.15, edge_pp=5.0),                      # 预期 CANDIDATE
        make_candidate("1002", ev=0.15, edge_pp=25.0),                     # SKIP 冲突
        make_candidate("1003", ev=0.04, edge_pp=5.0),                      # SKIP ev 不足
        make_candidate("1004", ev=0.15, edge_pp=5.0, quote_ts="2026-08-11 09:00:00"),  # WAIT 报价旧
    ]
    value_path = tmp_path / "value.jsonl"
    _write_jsonl(value_path, value)

    analysis = [make_analysis("1001"), make_analysis("1002"), make_analysis("1003"),
                make_analysis("1004")]
    analysis_path = tmp_path / "analysis.jsonl"
    _write_jsonl(analysis_path, analysis)

    research = [make_research("1001"), make_research("1002"), make_research("1003"),
                make_research("1004", has_key_risks=True)]
    research_path = tmp_path / "research.jsonl"
    _write_jsonl(research_path, research)

    for mid in ("1001", "1002", "1003", "1004"):
        make_football_db(tmp_path / "football.db", match_id=mid)
    return value_path, analysis_path, research_path


def test_decide_end_to_end(tmp_path, cfg):
    vp, ap, rp = _setup(tmp_path, cfg)
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out", now=NOW)
    s = result["summary"]
    assert s["total"] == 4
    assert s["CANDIDATE"] == 1      # 1001
    assert s["WAIT"] == 1           # 1004（报价旧）
    assert s["SKIP"] == 2           # 1002 冲突、1003 ev 不足
    assert s["ledger_verified"] is True

    # decision.jsonl 内容
    with open(result["jsonl"], encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    by_id = {r["match_id"]: r for r in rows}
    assert by_id["1001"]["decision"] == "CANDIDATE"
    assert by_id["1001"]["reasons"] == []
    assert by_id["1002"]["decision"] == "SKIP"
    assert "model_market_conflict" in by_id["1002"]["reasons"]
    assert by_id["1004"]["decision"] == "WAIT"
    assert "stale_quote" in by_id["1004"]["reasons"]
    # 2026-08-13 语义：关键伤情不阻塞（1004 有 has_key_risks=True 但只因报价旧 WAIT）
    assert "key_risk_unconfirmed" not in by_id["1004"]["reasons"]
    # 情报状态标记（不阻塞决策，供渲染/策略验证）
    for mid in ("1001", "1002", "1003", "1004"):
        assert "research_gap" in by_id[mid] and "key_risks" in by_id[mid]
    assert by_id["1001"]["research_gap"] is False   # research 已回填且 has_intel 默认 True


def test_decide_research_missing_marked_not_blocking(tmp_path, cfg):
    """2026-08-17 架构重构：无 research → research_gap=True 标记，
    决策保持 CANDIDATE（联网不改变量化裁决）。"""
    vp, ap, rp = _setup(tmp_path, cfg)
    result = decide(cfg, value_path=vp, analysis_path=ap,
                    research_path=None,   # 无 research 文件
                    output_dir=tmp_path / "out", now=NOW)
    rows = [json.loads(l) for l in open(result["jsonl"], encoding="utf-8")]
    r = next(x for x in rows if x["match_id"] == "1001")
    assert r["research_gap"] is True
    assert r["decision"] == "CANDIDATE"
    assert "research_missing" not in r["reasons"]

def test_decide_quote_gone(tmp_path, cfg):
    """报价在 football.db 消失 → SKIP(quote_gone)。
    用正常候选 1001 测试（1002 本就因 edge 冲突 SKIP，会掩盖 quote_gone）。"""
    vp, ap, rp = _setup(tmp_path, cfg)
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("DELETE FROM odds_1x2 WHERE match_id = '1001'")
    conn.commit()
    conn.close()
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out2", now=NOW)
    with open(result["jsonl"], encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    r1001 = next(r for r in rows if r["match_id"] == "1001")
    assert r1001["decision"] == "SKIP"
    assert "quote_gone" in r1001["reasons"]


def test_decide_quote_changed(tmp_path, cfg):
    """报价漂移 >2% → SKIP(quote_changed)。"""
    vp, ap, rp = _setup(tmp_path, cfg)
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("UPDATE odds_1x2 SET live_home_win = 2.5 WHERE match_id = '1001'")
    conn.commit()
    conn.close()
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out3", now=NOW)
    with open(result["jsonl"], encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    r1001 = next(r for r in rows if r["match_id"] == "1001")
    assert r1001["decision"] == "SKIP"
    assert "quote_changed" in r1001["reasons"]


def test_decide_limit(tmp_path, cfg):
    vp, ap, rp = _setup(tmp_path, cfg)
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    limit=2, output_dir=tmp_path / "out4", now=NOW)
    assert result["summary"]["total"] == 2


def test_config_paths_resolved_from_project_root(tmp_path, monkeypatch):
    """Bug13：从任意 cwd 加载 config，training_db_path 等必须解析到项目绝对路径。

    遗漏 training_db_path 会导致非项目根启动时静默退化（route 未知 →
    关键词判断杯赛），属于 silent degradation。"""
    from stage7_decision import config as s7cfg

    # 切换到临时目录（模拟从任意位置启动）
    monkeypatch.chdir(tmp_path)
    cfg = s7cfg.load_config()
    assert str(cfg["training_db_path"]).startswith(str(s7cfg.PROJECT_ROOT))
    assert cfg["training_db_path"].is_absolute()
    assert str(cfg["football_db_path"]).startswith(str(s7cfg.PROJECT_ROOT))
    assert str(cfg["output_root"]).startswith(str(s7cfg.PROJECT_ROOT))
    assert cfg["training_db_path"].name == "training.db"
    assert cfg["training_db_path"].exists()   # 指向真实项目训练库
    assert cfg["site_timezone"] == "Asia/Shanghai"


# ═══════════════ fallback 报价轮换（Stage 5 合同聚合配套） ═══════════════

def _read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _set_fallback(vp, match_id, fallback):
    """给 value.jsonl 中某 match 的候选注入 fallback_quotes。"""
    rows = _read_jsonl(vp)
    for r in rows:
        if r["match_id"] == match_id:
            r["fallback_quotes"] = [fallback]
    with open(vp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_decide_fallback_used_when_best_gone(tmp_path, cfg):
    """best 报价已消失，fallback 仍可执行 → 用 fallback 决策，不 SKIP quote_gone。"""
    vp, ap, rp = _setup(tmp_path, cfg)
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("DELETE FROM odds_1x2 WHERE company_name = '36*'")
    conn.execute(
        "INSERT INTO odds_1x2 (match_id, company_name, company_id,"
        " live_home_win, live_draw, live_away_win, created_at)"
        " VALUES ('1001', '备用*', 'fb1', 2.30, 3.6, 4.5, '2026-08-11 11:30:00')")
    conn.commit()
    conn.close()
    _set_fallback(vp, "1001", {"company_id": "fb1", "bookmaker": "备用*", "odds": 2.30,
                               "water": None, "timestamp": "2026-08-11 11:30:00",
                               "line": None})
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out_fb", now=NOW)
    rows = _read_jsonl(result["jsonl"])
    r1001 = next(r for r in rows if r["match_id"] == "1001")
    assert r1001["decision"] == "CANDIDATE"              # fallback 报价支撑决策
    assert r1001["quote_snapshot"]["bookmaker"] == "备用*"  # 记录实际执行报价


def test_decide_recheck_matches_by_company_id(tmp_path, cfg):
    """company_name 变化（展示名带后缀）但 company_id 稳定 → 复核仍命中。"""
    vp, ap, rp = _setup(tmp_path, cfg)
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("UPDATE odds_1x2 SET company_name = '36*(英国)' WHERE company_name = '36*'")
    conn.commit()
    conn.close()
    # 给 best quote 注入稳定 company_id（fixture 的 DB company_id='c1'）
    rows = _read_jsonl(vp)
    for r in rows:
        if r["match_id"] == "1001":
            r["executable_quote"]["company_id"] = "c1"
    with open(vp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out_cid", now=NOW)
    rows = _read_jsonl(result["jsonl"])
    r1001 = next(r for r in rows if r["match_id"] == "1001")
    assert r1001["decision"] == "CANDIDATE"   # company_id 命中；纯 name 匹配会 quote_gone


def test_decide_best_drifted_uses_fallback(tmp_path, cfg):
    """best 漂移超容差，fallback 未漂移 → 轮换到 fallback 决策。"""
    vp, ap, rp = _setup(tmp_path, cfg)
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("UPDATE odds_1x2 SET live_home_win = 2.5 WHERE company_name = '36*'")
    conn.execute(
        "INSERT INTO odds_1x2 (match_id, company_name, company_id,"
        " live_home_win, live_draw, live_away_win, created_at)"
        " VALUES ('1001', '备用*', 'fb1', 2.30, 3.6, 4.5, '2026-08-11 11:30:00')")
    conn.commit()
    conn.close()
    _set_fallback(vp, "1001", {"company_id": "fb1", "bookmaker": "备用*", "odds": 2.30,
                               "water": None, "timestamp": "2026-08-11 11:30:00",
                               "line": None})
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out_drift", now=NOW)
    rows = _read_jsonl(result["jsonl"])
    r1001 = next(r for r in rows if r["match_id"] == "1001")
    assert r1001["decision"] == "CANDIDATE"              # fallback 未漂移 → 采用
    assert r1001["quote_snapshot"]["bookmaker"] == "备用*"


def test_decide_all_quotes_gone_still_skips(tmp_path, cfg):
    """best + fallback 全部消失 → 保持原语义 SKIP quote_gone。"""
    vp, ap, rp = _setup(tmp_path, cfg)
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("DELETE FROM odds_1x2 WHERE company_name = '36*'")
    conn.commit()
    conn.close()
    _set_fallback(vp, "1001", {"company_id": "ghost", "bookmaker": "幽灵*", "odds": 2.30,
                               "water": None, "timestamp": "2026-08-11 11:30:00",
                               "line": None})
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out_allgone", now=NOW)
    rows = _read_jsonl(result["jsonl"])
    r1001 = next(r for r in rows if r["match_id"] == "1001")
    assert r1001["decision"] == "SKIP"
    assert "quote_gone" in r1001["reasons"]
