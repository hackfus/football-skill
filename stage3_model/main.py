"""
阶段 3：离线模型 CLI（Elo + Poisson + Backtest + Validation + Model Registry）

用法示例：
    python stage3_model/main.py --prep                            # 数据准备（增量）
    python stage3_model/main.py --prep --force                    # 全量重建训练库
    python stage3_model/main.py --prep --competitions 36,31      # 只处理指定联赛
    python stage3_model/main.py --train-elo                       # Elo 增量训练
    python stage3_model/main.py --train-poisson [--force]         # Poisson 建模/强制 refit
    python stage3_model/main.py --backtest                        # 回测 + 权重搜索
    python stage3_model/main.py --validate                        # 前向验证
    python stage3_model/main.py --pipeline                        # 一键：prep→train→backtest→validate→registry
    python stage3_model/main.py --status                          # registry 状态（总控 skill 用）

模型文件：stage3_model/models/（elo_ratings.json、poisson_models.json）
注册表：  data/model_registry.db；训练库：data/training.db
"""
import argparse
import json
import logging
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stage3_model.config import load_config, CONFIG_FILE, TOP12_LEAGUES  # noqa: E402
from stage3_model import data_prep  # noqa: E402
from stage3_model.elo import EloModel, load_or_new as load_or_new_elo  # noqa: E402
from stage3_model.poisson import PoissonModel, load_or_new as load_or_new_poisson  # noqa: E402
from stage3_model.backtest import run_backtest, save_backtest  # noqa: E402
from stage3_model.validate import run_validation, save_validation  # noqa: E402
from stage3_model import registry  # noqa: E402

logger = logging.getLogger(__name__)


# ── 训练库读取 ───────────────────────────────────────────────

def load_matches(cfg: dict, competitions: Optional[list[str]] = None,
                 limit: Optional[int] = None) -> list[dict]:
    """从 training.db 读取比赛（按 time, match_key 排序），dict 列表。"""
    db_path = cfg["training_db_path"]
    if not Path(db_path).exists():
        raise SystemExit(f"训练库不存在 {db_path}，请先运行 --prep")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        sql = ("SELECT match_key, time, season, competition_id, competition_name, "
               "route, country, is_neutral, home_team_id, away_team_id, "
               "home_score, away_score, result FROM matches_train")
        params: list = []
        if competitions:
            placeholders = ",".join("?" for _ in competitions)
            sql += f" WHERE competition_id IN ({placeholders})"
            params.extend(competitions)
        sql += " ORDER BY time, match_key"
        if limit:
            sql += " LIMIT ?"
            params.append(int(limit))
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def _out_dir(cfg: dict, tag: str) -> Path:
    return cfg["output_root"] / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{tag}"


def _sha256(path: str | Path) -> Optional[str]:
    """产物文件 sha256（champion 绑定具体文件版本用）。"""
    import hashlib
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _current_dataset_version(cfg: dict) -> Optional[str]:
    """训练库当前 dataset_version（prep 阶段写入 prep_meta）。"""
    db_path = cfg["training_db_path"]
    if not Path(db_path).exists():
        return None
    conn = sqlite3.connect(str(db_path))
    try:
        has_meta = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='prep_meta'"
        ).fetchone()
        if not has_meta:
            return None  # 旧训练库（未跑过新版 prep）
        row = conn.execute(
            "SELECT value FROM prep_meta WHERE key = 'dataset_version'").fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def _backup_if_exists(path: str | Path) -> None:
    """训练前备份当前产物文件到 .bak（验证失败时回滚到训练前版本）。"""
    import shutil
    p = Path(path)
    if p.exists():
        shutil.copy2(p, str(p) + ".bak")


def _restore_backup(path: str | Path) -> None:
    """验证失败：恢复训练前版本并删除备份。

    训练前无文件（全新训练）→ 直接删除训练产物——未验证的模型
    不得留在 production 路径被下游消费。
    """
    import shutil
    p = Path(path)
    bak = Path(str(p) + ".bak")
    if bak.exists():
        shutil.copy2(bak, str(p))
        bak.unlink()
        logger.warning("验证未通过，已回滚模型文件: %s", p)
    elif p.exists():
        p.unlink()
        logger.warning("验证未通过，已删除训练产物（训练前无旧文件）: %s", p)


# ── 命令实现 ─────────────────────────────────────────────────

def cmd_prep(cfg: dict, force: bool, competitions: Optional[list[str]]) -> int:
    stats = data_prep.build_training_db(cfg, force=force, competitions=competitions)
    print("数据准备完成：处理 %d 赛季, 跳过 %d, 新增 %d 场, 库内共 %d 场" % (
        stats["processed_seasons"], stats["skipped_seasons"],
        stats["matches_inserted"], stats["total_matches"]))
    return 0


def _should_full_retrain(model, total_matches: int,
                         dataset_version: Optional[str]) -> bool:
    """
    判断是否需要全量重训而非增量：
    - 旧 schema（venue baseline 含中立场污染，不可逆推）→ 强制全量
    - 无模型（trained_db_count 缺失）→ 全量
    - 库内场次远超训练时场次（数据范围扩展，如 3 联赛 → 全量）→ 全量
    - 库内场次少于训练时（库被替换/缩减）→ 全量
    - dataset_version 变化（任何赛季修订/补录/删除）→ 全量：
      增量游标只按时间前进，历史数据的修改不会被增量路径发现
    正常增量：库内场次 ≈ 训练时场次 + 少量新增 → 增量
    """
    if getattr(model, "requires_full_retrain", False):
        logger.warning("模型为旧 schema（venue baseline 已被中立场污染，"
                       "无法逆推恢复）→ 强制全量重训")
        return True
    trained = model.trained_db_count
    if trained is None:
        return True
    if dataset_version is not None and model.dataset_version is not None \
            and model.dataset_version != dataset_version:
        logger.warning("训练库数据版本变化（%s → %s），检测到历史修订 → 全量重训",
                       model.dataset_version, dataset_version)
        return True
    if total_matches > trained * 1.5 + 50:
        logger.warning("训练库场次(%d) 远超模型训练时(%d)，判定为数据范围扩展 → 全量重训",
                       total_matches, trained)
        return True
    if total_matches < trained:
        logger.warning("训练库场次(%d) 少于模型训练时(%d)，库被替换/缩减 → 全量重训",
                       total_matches, trained)
        return True
    return False


def cmd_train_elo(cfg: dict, force: bool = False) -> int:
    matches = load_matches(cfg)
    path = cfg["model_dir"] / "elo_ratings.json"
    ds_ver = _current_dataset_version(cfg)
    if force or _should_full_retrain(load_or_new_elo(path, cfg), len(matches), ds_ver):
        full = True
        from .model_factory import build_elo_model
        model = build_elo_model(cfg)
    else:
        full = False
        model = load_or_new_elo(path, cfg)
    # 增量游标：(time, match_key) 二元组——同开赛时间多场/补录场次不漏训
    cursor = None
    if not full and model.trained_until:
        cursor = (model.trained_until, model.trained_last_key or "")
    n = model.train(matches, from_cursor=cursor)
    model.trained_db_count = len(matches)
    model.dataset_version = ds_ver
    model.save(path)
    print(f"Elo 训练完成：{'全量重训' if full else '增量'} {n} 场"
          f"（共 {model.total_games} 场），{len(model.ratings)} 支队伍，"
          f"已训练至 {model.trained_until}")
    registry.register_model(
        cfg["registry_db_path"], "elo", version=model.trained_until or "v0",
        trained_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        trained_until=model.trained_until,
        params={"initial_rating": model.initial, "k_factor": model.k,
                "home_advantage": model.home_adv, "draw_base": model.draw_base},
        model_path=str(path),
        elo_sha256=_sha256(path),
        dataset_version=ds_ver,
    )
    return 0


def cmd_train_poisson(cfg: dict, force: bool) -> int:
    matches = load_matches(cfg)
    path = cfg["model_dir"] / "poisson_models.json"
    ds_ver = _current_dataset_version(cfg)
    loaded = load_or_new_poisson(path, cfg)
    full = force or _should_full_retrain(loaded, len(matches), ds_ver)
    if full:
        from .model_factory import build_poisson_model
        model = build_poisson_model(cfg)
    else:
        model = loaded
    cursor = None
    if not full and model.trained_until:
        cursor = (model.trained_until, model.trained_last_key or "")
    n = model.fit(matches, from_cursor=cursor)
    model.trained_db_count = len(matches)
    model.dataset_version = ds_ver
    model.save(path)
    print(f"Poisson 建模完成：{'全量 refit' if full else '增量'} {n} 场，"
          f"{len(model.comps)} 个赛事，已训练至 {model.trained_until}")
    registry.register_model(
        cfg["registry_db_path"], "poisson", version=model.trained_until or "v0",
        trained_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        trained_until=model.trained_until,
        params={"window_size": model.window, "lambda_floor": model.lambda_floor,
                "max_goals": model.max_goals, "shrink_k": model.shrink_k,
                "form_estimator": model.form_estimator,
                "form_half_life": getattr(model, "form_half_life", None),
                "shrink_fixed_mass": getattr(model, "shrink_fixed_mass", None)},
        model_path=str(path),
        poisson_sha256=_sha256(path),
        dataset_version=ds_ver,
    )
    return 0


def cmd_backtest(cfg: dict, competitions: Optional[list[str]],
                 seasons: Optional[int], include_all: bool) -> int:
    if include_all:
        competitions = None
    elif competitions is None:
        competitions = list(TOP12_LEAGUES.keys())
    matches = load_matches(cfg, competitions=competitions)
    result = run_backtest(cfg, matches, seasons=seasons, competitions=competitions)
    paths = save_backtest(result, _out_dir(cfg, "backtest"))

    s = result["summary"]
    print("Backtest 完成：")
    print(f"  窗口赛季   : {s['seasons_window']}")
    print(f"  场次       : {s['n_matches']}（Elo+Poisson 双源 {s['n_both']}，仅 Elo {s['n_elo_only']}）")
    print(f"  最优权重   : w_elo = {s['w_elo_optimal']}, w_poisson = {round(1 - s['w_elo_optimal'], 2)}")
    b = s["mixed_best"]
    print(f"  混合指标   : logloss={b['logloss']} accuracy={b['accuracy']} brier={b['brier']}")
    print(f"  输出       : {paths['summary']}")
    return 0


def cmd_validate(cfg: dict, weight_elo: Optional[float]) -> int:
    matches = load_matches(cfg)
    if weight_elo is None:
        # 无显式权重时用最近一次回测的 w*
        weight_elo = _latest_backtest_weight(cfg)
    result = run_validation(cfg, matches, weight_elo)
    paths = save_validation(result, _out_dir(cfg, "validation"))

    s = result["summary"]
    print("Validation 完成：")
    print(f"  w_elo      : {s['weight_elo']}")
    print(f"  训练/验证  : {s['n_train']} / {s['n_holdout']} 场")
    print(f"  mixed      : logloss={s['metrics']['mixed']['logloss']}")
    print(f"  baseline   : logloss={s['metrics']['baseline']['logloss']}")
    print(f"  判定       : {'通过 ✓' if s['passed'] else '未通过 ✗'}（mixed < baseline）")
    print(f"  输出       : {paths['summary']}")
    return 0


def _latest_backtest_weight(cfg: dict) -> float:
    """从 output/ 下最近的 backtest_summary.json 读取 w_elo。"""
    out_root = cfg["output_root"]
    candidates = sorted(out_root.glob("*_backtest/backtest_summary.json"),
                        reverse=True)
    if not candidates:
        raise SystemExit("未找到回测结果，请先运行 --backtest 或显式传 --weight-elo")
    with open(candidates[0], encoding="utf-8") as f:
        return json.load(f)["w_elo_optimal"]


def cmd_pipeline(cfg: dict, force_prep: bool, force_poisson: bool,
                 competitions: Optional[list[str]], seasons: Optional[int],
                 include_all: bool) -> int:
    """一键：prep → train → backtest → validate → registry（通过则设 champion）。

    产物治理：训练前备份当前 Elo/Poisson 文件；验证未通过时回滚，
    保证 production 模型文件永远来自"验证通过的训练"（champion 绑定文件 hash）。
    """
    elo_path = cfg["model_dir"] / "elo_ratings.json"
    poi_path = cfg["model_dir"] / "poisson_models.json"
    _backup_if_exists(elo_path)
    _backup_if_exists(poi_path)

    cmd_prep(cfg, force_prep, competitions)
    cmd_train_elo(cfg)
    cmd_train_poisson(cfg, force_poisson)

    if include_all:
        bt_comps = None
    elif competitions is not None:
        bt_comps = competitions
    else:
        bt_comps = list(TOP12_LEAGUES.keys())
    bt_matches = load_matches(cfg, competitions=bt_comps)
    bt = run_backtest(cfg, bt_matches, seasons=seasons, competitions=bt_comps)
    save_backtest(bt, _out_dir(cfg, "backtest"))
    w_elo = bt["summary"]["w_elo_optimal"]

    val_matches = load_matches(cfg)
    val = run_validation(cfg, val_matches, w_elo)
    val_paths = save_validation(val, _out_dir(cfg, "validation"))

    # 注册 mixed 模型
    # trained_until 统一用训练库最新比赛时间（'YYYY-MM-DD HH:MM' 口径），
    # 与 registry.get_status / matches_train.time 的字符串比较保持一致
    tr_conn = sqlite3.connect(str(cfg["training_db_path"]))
    try:
        last_time = tr_conn.execute("SELECT MAX(time) FROM matches_train").fetchone()[0]
    finally:
        tr_conn.close()
    model_id = registry.register_model(
        cfg["registry_db_path"], "mixed",
        version=val["summary"]["generated_at"][:10],
        trained_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        trained_until=last_time,
        params={"weight_elo": w_elo, "weight_poisson": round(1 - w_elo, 2)},
        metrics={"backtest": bt["summary"], "validation": val["summary"]},
        model_path=None,
        weight_elo=w_elo,
        weight_poisson=round(1 - w_elo, 2),
        status=registry.STATUS_VALID if val["summary"]["passed"] else registry.STATUS_DRAFT,
        # champion 绑定具体产物文件版本：线上链路启动时校验 hash 未被覆盖
        elo_sha256=_sha256(elo_path),
        poisson_sha256=_sha256(poi_path),
        dataset_version=_current_dataset_version(cfg),
    )
    if val["summary"]["passed"]:
        registry.set_champion(cfg["registry_db_path"], model_id)
        print(f"\n✓ 验证通过，mixed 模型 (id={model_id}, w_elo={w_elo}) 已设为 champion")
    else:
        # 验证未通过：回滚模型文件到训练前版本，线上不会用到未验证模型
        _restore_backup(elo_path)
        _restore_backup(poi_path)
        print(f"\n✗ 验证未通过（mixed logloss 未优于 baseline），模型 (id={model_id}) 保留为 draft，"
              f"Elo/Poisson 文件已回滚到训练前版本")
    print(f"  验证报告: {val_paths['summary']}")
    return 0


def cmd_competition_diagnostics(cfg: dict) -> int:
    """赛事簇验证（B/C/D）：walk-forward 输出每赛事/簇 logloss/brier/acc/
    baseline 对比 + model_validation_status（VALIDATED / WEAK_VALIDATION /
    INSUFFICIENT_SAMPLE / OUT_OF_DOMAIN）。诊断不阻断。"""
    from .competition_diagnostics import (validate_competitions,
                                          out_of_domain_check, save_diagnostics,
                                          load_matches_from_db)
    from .model_factory import build_poisson_model, build_elo_model

    matches = load_matches_from_db(cfg["training_db_path"])
    # 诊断用 Poisson-only walk-forward（不改变混合公式；与 production 同参）
    result = validate_competitions(
        matches,
        lambda: build_poisson_model(cfg),
        cfg,
        min_sample=int(cfg.get("diagnostics_min_sample", 100)),
        weak_margin=float(cfg.get("diagnostics_weak_margin", 0.02)))
    out_dir = _out_dir(cfg, "diagnostics")
    path = save_diagnostics(result, out_dir / "competition_validation.json")
    print(f"赛事验证诊断已输出: {path}")
    print(f"状态分布: {result['summary']['status_counts']}")
    for cat, info in sorted(result["by_category"].items()):
        if info["n"] > 0:
            print(f"  {cat:<12} n={info['n']:<6} ll={info['logloss']:.4f} "
                  f"base={info['baseline_logloss']:.4f} {info['status']}")
    return 0


def cmd_status(cfg: dict) -> int:
    status = registry.get_status(cfg)
    print("Model Registry 状态（总控 skill 检查项）")
    print("─" * 52)
    champion = status["champion"]
    print(f"有无有效模型 : {'是' if status['has_valid_model'] else '否'}")
    if champion:
        print(f"  champion   : model_id={champion['model_id']} "
              f"type={champion['model_type']} version={champion['version']}")
        print(f"  trained_at : {champion.get('trained_at')}")
        print(f"  trained_until : {champion.get('trained_until')}")
        print(f"  权重       : w_elo={champion.get('weight_elo')} "
              f"w_poisson={champion.get('weight_poisson')}")
        val = (champion.get("metrics_json") or {}).get("validation", {})
        if val:
            print(f"  验证判定   : {'通过' if val.get('passed') else '未通过'} "
                  f"(mixed {val.get('metrics', {}).get('mixed', {}).get('logloss')} vs "
                  f"baseline {val.get('metrics', {}).get('baseline', {}).get('logloss')})")
    data = status["data"]
    print(f"训练库       : {data.get('total_matches')} 场，最新比赛 {data.get('last_match_time')}")
    print(f"新增完赛数据 : {status['new_results_since_training']} 场"
          + (f"（Elo 需增量更新）" if status["elo_needs_update"] else ""))
    print(f"Poisson refit: {'到期（超过 %d 天）' % status['refit_interval_days'] if status['poisson_refit_due'] else '未到期'}")
    print("─" * 52)
    return 0


# ── 入口 ─────────────────────────────────────────────────────

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段 3：离线模型（Elo + Poisson + Backtest + Validation + Model Registry）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default=str(CONFIG_FILE), help="配置文件路径")
    parser.add_argument("--prep", action="store_true", help="数据准备（增量）")
    parser.add_argument("--train-elo", action="store_true", help="Elo 增量训练")
    parser.add_argument("--train-poisson", action="store_true", help="Poisson 建模")
    parser.add_argument("--backtest", action="store_true", help="回测 + 权重搜索")
    parser.add_argument("--validate", action="store_true", help="前向验证")
    parser.add_argument("--pipeline", action="store_true", help="一键全流程")
    parser.add_argument("--status", action="store_true", help="registry 状态")
    parser.add_argument("--force", action="store_true", help="--prep 全量重建 / --train-poisson 强制 refit")
    parser.add_argument("--competitions", default=None, help="联赛 ID 逗号分隔（如 36,31）")
    parser.add_argument("--seasons", type=int, default=None, help="回测窗口赛季数（默认 4）")
    parser.add_argument("--all", action="store_true", help="回测不限制联赛（全量）")
    parser.add_argument("--weight-elo", type=float, default=None, help="验证用混合权重（默认取最近回测 w*）")
    parser.add_argument("--betting-backtest", action="store_true",
                        help="EVENT-TIME 端到端投注回测（事件时点报价 + 生产链路）")
    parser.add_argument("--max-matches", type=int, default=None,
                        help="回测场次数上限（调试用）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    competitions = None
    if args.competitions:
        competitions = [c.strip() for c in args.competitions.split(",") if c.strip()]

    if args.pipeline:
        return cmd_pipeline(cfg, force_prep=args.force, force_poisson=args.force,
                            competitions=competitions, seasons=args.seasons,
                            include_all=args.all)
    if args.prep:
        return cmd_prep(cfg, force=args.force, competitions=competitions)
    if args.train_elo:
        return cmd_train_elo(cfg, force=args.force)
    if args.train_poisson:
        return cmd_train_poisson(cfg, force=args.force)
    if args.backtest:
        return cmd_backtest(cfg, competitions=competitions,
                            seasons=args.seasons, include_all=args.all)
    if args.validate:
        return cmd_validate(cfg, weight_elo=args.weight_elo)
    if args.betting_backtest:
        from stage3_model.betting_backtest import run_betting_backtest
        out_dir = cfg.get("output_root", "output") / \
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_betting_backtest"
        bt_cfg = dict(cfg)
        bt_cfg["football_db_path"] = bt_cfg.get("football_db_path") \
            or "data/football.db"
        results = run_betting_backtest(bt_cfg, out_dir,
                                       max_matches=args.max_matches)
        print("\n投注回测完成（EVENT-TIME）")
        print(f"  bets: {results['sample']['executable_bets']}")
        print(f"  报告: {out_dir}")
        return 0
    if args.status:
        return cmd_status(cfg)
    if args.competition_diagnostics:
        return cmd_competition_diagnostics(cfg)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
