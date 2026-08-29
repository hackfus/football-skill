"""Model Registry 单元测试：CRUD、champion 唯一、状态检查。"""
from datetime import datetime, timedelta

from stage3_model import registry
from .conftest import make_league_matches
from stage3_model.data_prep import build_training_db
from stage3_model.config import DEFAULT_CONFIG
import json


def _register(cfg, model_type="elo", **kw):
    return registry.register_model(
        cfg["registry_db_path"], model_type,
        version=kw.get("version", "v1"),
        trained_at=kw.get("trained_at"),
        trained_until=kw.get("trained_until", "2024-12-31 23:59"),
        params={"k": 20},
        model_path=str(cfg["model_dir"] / "x.json"),
    )


def test_register_and_get(cfg):
    mid = _register(cfg)
    assert mid > 0
    m = registry.get_model(cfg["registry_db_path"], mid)
    assert m["model_type"] == "elo"
    assert m["status"] == registry.STATUS_DRAFT
    assert m["params_json"] == {"k": 20}


def test_list_models_order(cfg):
    _register(cfg, "elo")
    _register(cfg, "poisson")
    models = registry.list_models(cfg["registry_db_path"])
    assert [m["model_type"] for m in models] == ["elo", "poisson"]


def test_champion_unique(cfg):
    m1 = _register(cfg, "mixed")
    m2 = _register(cfg, "mixed")
    assert registry.set_champion(cfg["registry_db_path"], m1) is True
    ch = registry.get_champion(cfg["registry_db_path"])
    assert ch["model_id"] == m1

    registry.set_champion(cfg["registry_db_path"], m2)
    ch = registry.get_champion(cfg["registry_db_path"])
    assert ch["model_id"] == m2
    # 旧 champion 降级为 superseded
    m1_after = registry.get_model(cfg["registry_db_path"], m1)
    assert m1_after["status"] == registry.STATUS_SUPERSEDED
    # 只有一个 champion
    champions = [m for m in registry.list_models(cfg["registry_db_path"])
                 if m["status"] == registry.STATUS_CHAMPION]
    assert len(champions) == 1


def test_set_champion_missing_model(cfg):
    assert registry.set_champion(cfg["registry_db_path"], 999) is False
    assert registry.get_champion(cfg["registry_db_path"]) is None


def test_set_status(cfg):
    mid = _register(cfg)
    registry.set_status(cfg["registry_db_path"], mid, registry.STATUS_VALID)
    assert registry.get_model(cfg["registry_db_path"], mid)["status"] == "valid"


def test_get_status_no_champion(cfg):
    status = registry.get_status(cfg)
    assert status["has_valid_model"] is False
    assert status["champion"] is None
    assert status["new_results_since_training"] == 0
    assert status["elo_needs_update"] is False


def test_get_status_with_champion_and_new_data(cfg, tmp_path):
    # 构造 training.db 并写入合成数据
    make_history = tmp_path / "历史数据库"
    matches = make_league_matches(n_seasons=3, seed=1)
    from .conftest import make_history_dir
    make_history_dir(make_history, matches=matches)
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c["history_db_root"] = make_history
    c["training_db_path"] = tmp_path / "training.db"
    c["model_dir"] = tmp_path / "models"
    c["registry_db_path"] = tmp_path / "model_registry.db"
    c["output_root"] = tmp_path / "output"
    build_training_db(c)

    # 模型 trained_until 早于数据 → 有新增数据
    mid = _register(c, trained_until="2020-01-01 00:00")
    registry.set_champion(c["registry_db_path"], mid)
    status = registry.get_status(c)
    assert status["has_valid_model"] is True
    assert status["new_results_since_training"] == len(matches)
    assert status["elo_needs_update"] is True

    # 模型已是最新 → 无新增
    mid2 = _register(c, version="v2",
                     trained_until=status["data"]["last_match_time"])
    registry.set_champion(c["registry_db_path"], mid2)
    status2 = registry.get_status(c)
    assert status2["new_results_since_training"] == 0
    assert status2["elo_needs_update"] is False


def test_poisson_refit_due(cfg):
    mid = _register(cfg, "poisson",
                    trained_at=(datetime.now() - timedelta(days=200))
                    .astimezone().isoformat(timespec="seconds"))
    registry.set_champion(cfg["registry_db_path"], mid)
    status = registry.get_status(cfg)
    assert status["poisson_refit_due"] is True


def test_poisson_refit_not_due(cfg):
    mid = _register(cfg, "poisson",
                    trained_at=datetime.now().astimezone()
                    .isoformat(timespec="seconds"))
    registry.set_champion(cfg["registry_db_path"], mid)
    status = registry.get_status(cfg)
    assert status["poisson_refit_due"] is False


# ── 模型治理：artifact hash 绑定 / dataset_version（GPT 审查 #1/#10）──

def test_register_binds_artifact_hash(cfg):
    """champion（mixed）绑定 Elo/Poisson 产物 hash，线上启动可校验。"""
    from stage3_model.main import _sha256

    elo_path = cfg["model_dir"] / "elo_ratings.json"
    elo_path.parent.mkdir(parents=True, exist_ok=True)
    elo_path.write_text("{}", encoding="utf-8")
    mid = registry.register_model(
        cfg["registry_db_path"], "mixed", "v1",
        trained_at="2026-08-10T00:00:00", trained_until="2026-08-06 08:00",
        params={"weight_elo": 0.6}, weight_elo=0.6, weight_poisson=0.4,
        elo_sha256=_sha256(elo_path), dataset_version="abc123",
    )
    m = registry.get_model(cfg["registry_db_path"], mid)
    assert m["elo_sha256"] == _sha256(elo_path)
    assert m["dataset_version"] == "abc123"
    # 文件被覆盖（未验证训练）→ hash 不一致，可被校验逻辑捕获
    elo_path.write_text("{} # changed", encoding="utf-8")
    assert m["elo_sha256"] != _sha256(elo_path)


def test_dataset_version_detects_retraining_need(cfg, tmp_path):
    """dataset_version 变化 → 判定全量重训（历史修订无法被增量游标发现）。"""
    from stage3_model.main import _should_full_retrain, _current_dataset_version
    from stage3_model.data_prep import build_training_db, _compute_dataset_version
    import sqlite3
    from .conftest import make_history_dir

    make_history_dir(cfg["history_db_root"])
    build_training_db(cfg)
    v1 = _current_dataset_version(cfg)
    assert v1 is not None

    # 模拟历史修订：直接改 prep_state 指纹（如老赛季重抓后指纹变化）
    conn = sqlite3.connect(str(cfg["training_db_path"]))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT season_dir, fingerprint FROM prep_state").fetchone()
    conn.execute("UPDATE prep_state SET fingerprint = ? WHERE season_dir = ?",
                 ("9999999999:99", row[0]))
    conn.commit()
    v2 = _compute_dataset_version(conn)
    conn.close()
    assert v2 != v1

    class _FakeModel:
        trained_db_count = 30
        dataset_version = v1

    # 库内场次相同但版本变化 → 必须全量重训
    assert _should_full_retrain(_FakeModel(), 30, v2) is True
    # 版本一致且场次略增 → 增量
    assert _should_full_retrain(_FakeModel(), 32, v1) is False


def _make_training_db(cfg):
    """预建训练库（cmd_pipeline 注册 mixed 时读 MAX(time)）。"""
    import sqlite3
    cfg["training_db_path"].parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(cfg["training_db_path"]))
    conn.execute("CREATE TABLE matches_train (time TEXT)")
    conn.execute("INSERT INTO matches_train (time) VALUES ('2026-08-06 08:00')")
    conn.commit()
    conn.close()


def test_pipeline_validation_fail_rolls_back(cfg, monkeypatch):
    """验证未通过 → Elo/Poisson 产物回滚/删除（GPT 审查 #1：immutable）。

    修复前：训练先覆盖 production 文件，验证失败文件也已被覆盖，
    线上会消费未验证模型。"""
    from stage3_model import main
    from stage3_model import registry as reg

    _make_training_db(cfg)
    elo_path = cfg["model_dir"] / "elo_ratings.json"
    poi_path = cfg["model_dir"] / "poisson_models.json"
    elo_path.parent.mkdir(parents=True, exist_ok=True)
    elo_path.write_text("old-elo-verified", encoding="utf-8")

    def fake_train_elo(cfg, force=False):
        elo_path.write_text("new-elo-unverified", encoding="utf-8")
        return 0

    def fake_train_poisson(cfg, force=False):
        poi_path.write_text("new-poi-unverified", encoding="utf-8")
        return 0

    monkeypatch.setattr(main, "cmd_prep", lambda cfg, force, competitions: 0)
    monkeypatch.setattr(main, "cmd_train_elo", fake_train_elo)
    monkeypatch.setattr(main, "cmd_train_poisson", fake_train_poisson)
    monkeypatch.setattr(main, "load_matches",
                        lambda cfg, competitions=None, limit=None: [])
    monkeypatch.setattr(main, "run_backtest",
                        lambda cfg, matches, seasons=None, competitions=None:
                        {"summary": {"w_elo_optimal": 0.5}})
    monkeypatch.setattr(main, "save_backtest", lambda r, d: {"summary": "x"})
    monkeypatch.setattr(main, "run_validation",
                        lambda cfg, matches, weight_elo, holdout_seasons=None:
                        {"summary": {"passed": False,
                                     "generated_at": "2026-08-10T00:00:00"}})
    monkeypatch.setattr(main, "save_validation", lambda r, d: {"summary": "x"})

    main.cmd_pipeline(cfg, False, False, None, None, False)
    # 验证失败：Elo 回滚到训练前版本；Poisson（训练前不存在）被删除
    assert elo_path.read_text(encoding="utf-8") == "old-elo-verified"
    assert not poi_path.exists()
    # champion 未晋级（mixed 为 draft）
    assert reg.get_champion(cfg["registry_db_path"]) is None


def test_pipeline_validation_pass_promotes_champion(cfg, monkeypatch):
    """验证通过 → champion 晋级且绑定产物 hash。"""
    from stage3_model import main
    from stage3_model import registry as reg

    _make_training_db(cfg)
    elo_path = cfg["model_dir"] / "elo_ratings.json"
    elo_path.parent.mkdir(parents=True, exist_ok=True)
    elo_path.write_text("elo-verified", encoding="utf-8")

    monkeypatch.setattr(main, "cmd_prep", lambda cfg, force, competitions: 0)
    monkeypatch.setattr(main, "cmd_train_elo", lambda cfg, force=False: 0)
    monkeypatch.setattr(main, "cmd_train_poisson", lambda cfg, force=False: 0)
    monkeypatch.setattr(main, "load_matches",
                        lambda cfg, competitions=None, limit=None: [])
    monkeypatch.setattr(main, "run_backtest",
                        lambda cfg, matches, seasons=None, competitions=None:
                        {"summary": {"w_elo_optimal": 0.6}})
    monkeypatch.setattr(main, "save_backtest", lambda r, d: {"summary": "x"})
    monkeypatch.setattr(main, "run_validation",
                        lambda cfg, matches, weight_elo, holdout_seasons=None:
                        {"summary": {"passed": True,
                                     "generated_at": "2026-08-10T00:00:00"}})
    monkeypatch.setattr(main, "save_validation", lambda r, d: {"summary": "x"})

    main.cmd_pipeline(cfg, False, False, None, None, False)
    champ = reg.get_champion(cfg["registry_db_path"])
    assert champ is not None
    assert champ["model_type"] == "mixed"
    assert champ["elo_sha256"] == main._sha256(elo_path)


def test_requires_full_retrain_forces_full_refit(cfg):
    """旧 schema 模型（requires_full_retrain）→ 判定全量重训（P0#6）。"""
    from stage3_model.main import _should_full_retrain

    class _OldModel:
        trained_db_count = 1000
        dataset_version = "v"
        requires_full_retrain = True

    class _NewModel:
        trained_db_count = 1000
        dataset_version = "v"
        requires_full_retrain = False

    # 旧 schema：即使场次/版本一致也强制全量
    assert _should_full_retrain(_OldModel(), 1005, "v") is True
    # 新 schema：正常增量
    assert _should_full_retrain(_NewModel(), 1005, "v") is False


# ── Freshness 三层分离（2026-08-15）───────────────────────

def _freshness_cfg(tmp_path):
    """构造 training.db + champion，返回可测 cfg。"""
    import json as _json
    from .conftest import make_history_dir, make_league_matches
    c = _json.loads(_json.dumps(DEFAULT_CONFIG))
    c["history_db_root"] = tmp_path / "历史数据库"
    c["training_db_path"] = tmp_path / "training.db"
    c["model_dir"] = tmp_path / "models"
    c["registry_db_path"] = tmp_path / "model_registry.db"
    c["output_root"] = tmp_path / "output"
    matches = make_league_matches(n_seasons=3, seed=1)
    make_history_dir(c["history_db_root"], matches=matches)
    build_training_db(c)
    return c, matches


def test_freshness_dataset_stale_detected(tmp_path):
    """D. training db 过期（最新完赛距今天 > dataset_max_age_days）→ stale。"""
    c, matches = _freshness_cfg(tmp_path)
    c["dataset_max_age_days"] = 1
    # 合成数据是过去赛季（远早于今天）→ dataset 必 stale
    status = registry.get_status(c)
    f = status["freshness"]
    assert f["model_vs_dataset_status"] == "no_model"
    assert f["dataset_freshness_status"] == "stale"
    assert f["dataset_latest_finished"]  # 有值
    assert f["dataset_refreshed_at"]     # 文件 mtime


def test_freshness_model_synced_but_dataset_stale(tmp_path):
    """E. model 与 dataset 同步（trained_until >= db_max）但 dataset 过期 →
    仍报告 dataset stale（整体 freshness 不正常）。"""
    c, matches = _freshness_cfg(tmp_path)
    c["dataset_max_age_days"] = 1
    mid = _register(c, trained_until=registry.get_data_status(c)["last_match_time"])
    registry.set_champion(c["registry_db_path"], mid)
    f = registry.get_status(c)["freshness"]
    assert f["model_vs_dataset_status"] == "synced"   # A 层同步
    assert f["dataset_freshness_status"] == "stale"   # B 层仍过期
    assert f["model_trained_until"] == f["dataset_latest_finished"]


def test_freshness_fresh_dataset(tmp_path, monkeypatch):
    """训练库最新完赛在阈值内 → fresh（model behind 时仍可区分）。"""
    c, matches = _freshness_cfg(tmp_path)
    # 伪造"昨天"的最新比赛时间（相对今天，避免硬编码日期脆弱）
    recent = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d %H:%M")
    conn = registry.sqlite3.connect(str(c["training_db_path"]))
    try:
        conn.execute(
            "UPDATE matches_train SET time = ? "
            "WHERE time = (SELECT MAX(time) FROM matches_train)",
            (recent,))
        conn.commit()
    finally:
        conn.close()
    c["dataset_max_age_days"] = 3
    f = registry.get_status(c)["freshness"]
    assert f["dataset_freshness_status"] == "fresh"


# ── 2026-08-17：source 数据新鲜度区分 ──────────────────────

def test_freshness_source_data_unknown(tmp_path, cfg):
    """get_freshness：source_data_freshness 必须 UNKNOWN（无外部 source 时间戳），
    不得写成 fresh；local_training_db_has_new_results 与它分离。"""
    from stage3_model.registry import get_freshness
    f = get_freshness(cfg)
    assert f["source_data_freshness"] == "UNKNOWN"
    assert "local_training_db_has_new_results" in f
    assert "model_vs_dataset_status" in f
    assert "dataset_freshness_status" in f
