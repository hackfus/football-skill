"""
总控 skill — 调度脚本（orchestrator）

两条链路（架构.md）：
  A. Offline Pipeline：prep → train(elo/poisson) → backtest → validate → registry（champion）
  B. Online Pipeline：quality → analysis → value → research → decision → render

总控流程：--check（Model Registry 六问）→ 决定直接线上或先跑离线。

本脚本是纯编排：subprocess 调用各阶段 CLI，不修改任何阶段代码。
--dry-run 打印将执行的命令序列（不执行）。
"""
import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stage3_model.config import load_config as load_model_config  # noqa: E402
from stage3_model.registry import get_status, get_champion  # noqa: E402

logger = logging.getLogger(__name__)

PYTHON = sys.executable

# 阶段命令定义（相对项目根）
STAGE_CMDS = {
    "crawl":         ("stage1_crawler/main.py", ["--all"]),
    "prep":          ("stage3_model/main.py", ["--prep"]),
    "train_elo":     ("stage3_model/main.py", ["--train-elo"]),
    "train_poisson": ("stage3_model/main.py", ["--train-poisson"]),
    "offline_pipeline": ("stage3_model/main.py", ["--pipeline"]),
    "quality":       ("stage2_quality/main.py", []),
    "analysis":      ("stage4_engine/main.py", ["--analysis"]),
    "value":         ("stage5_value/main.py", ["--value"]),
    "research_tasks": ("stage6_research/main.py", ["--tasks"]),
    "research_ingest": ("stage6_research/main.py", ["--ingest"]),
    "decision":      ("stage7_decision/main.py", ["--decide"]),
    "rank":          ("stage7_decision/main.py", ["--rank"]),
    "render":        ("stage8_render/main.py", ["--render"]),
}

# 各阶段产物定位（最新目录）
_OUTPUT_GLOBS = {
    "quality": "*_*/quality.jsonl",
    "analysis": "*_analysis/analysis.jsonl",
    "value": "*_value/value.jsonl",
    "research_tasks": "*_research/research_tasks.jsonl",   # 阶段 6 任务文件
    "research": "*_research/research.jsonl",                # 阶段 6 回填情报结果
    "decision": "*_decision/decision.jsonl",
    "rank": "*_ranking/ranking.jsonl",
    "render": "*_render/index.html",
    "prep": "*_*/history_index.json",
}

# run lineage manifest：research run 记录本次使用的精确 artifact 路径，
# 下游（decision/render）与 --from-stage 恢复从 manifest 读取，禁止 latest 混用
MANIFEST_NAME = "run_manifest.json"




# football.db 最近一次成功刷新记录（data/last_crawl.json）
LAST_CRAWL_FILE = PROJECT_ROOT / "data" / "last_crawl.json"


def _write_last_crawl(refreshed_at: str) -> None:
    """crawl 成功后记录刷新时间（供 --allow-stale-db 续跑时报告 stale 时长）。"""
    try:
        LAST_CRAWL_FILE.parent.mkdir(parents=True, exist_ok=True)
        LAST_CRAWL_FILE.write_text(json.dumps({
            "refreshed_at": refreshed_at,
            "status": "ok",
            "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        logger.warning("无法写入 %s（刷新时间记录失败，不影响运行）", LAST_CRAWL_FILE)


def _read_last_crawl() -> Optional[str]:
    """最近一次成功刷新的时间（无记录 → None）。"""
    try:
        if not LAST_CRAWL_FILE.exists():
            return None
        return json.loads(LAST_CRAWL_FILE.read_text(encoding="utf-8")).get("refreshed_at")
    except (OSError, json.JSONDecodeError):
        return None


def _latest_output(output_root: Path, glob: str) -> Optional[Path]:
    candidates = sorted(output_root.glob(glob), reverse=True)
    return candidates[0] if candidates else None


def _write_manifest(run_dir: Optional[Path], paths: dict,
                   run_id: Optional[str] = None) -> Optional[Path]:
    """编排 run 的 lineage manifest（精确 artifact 路径 + run 元数据）。

    2026-08-17 补全：decision/render/input snapshot/model info/timestamps——
    任何最终报告都能独立证明"这批数据、这版模型、这次 validation、
    这次 research、这次 decision"来自同一 run_id。
    """
    if not run_dir:
        return None
    # 2026-08-18：部分 run（--from-stage decision/rank）更新 manifest 时，
    # paths 中未跑阶段的键为 None——直接覆盖会把完整 run 的关键产物键清空
    # （research_tasks 丢失 → resume 判定不完整）。合并保留 manifest 已有值。
    _prev = {}
    mp = run_dir / MANIFEST_NAME
    if mp.exists():
        try:
            _prev = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _prev = {}
    manifest = {
        "run_id": run_id or _prev.get("run_id") or run_dir.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "quality": (str(paths["quality"]) if paths.get("quality") else _prev.get("quality")),
        "analysis": (str(paths["analysis"]) if paths.get("analysis") else _prev.get("analysis")),
        "value": (str(paths["value"]) if paths.get("value") else _prev.get("value")),
        "research_tasks": (str(paths["research_tasks"])
                            if paths.get("research_tasks")
                            else _prev.get("research_tasks")),
        "research": (str(paths["research"]) if paths.get("research") else _prev.get("research")),
        "decision": (str(paths["decision"]) if paths.get("decision") else _prev.get("decision")),
        "render": (str(paths["render"]) if paths.get("render") else _prev.get("render")),
        "ranking": (str(paths["ranking"]) if paths.get("ranking") else _prev.get("ranking")),
        # input snapshot（数据入口不可变指纹）
        "input_snapshot": {
            "football_db": _artifact_sha256(
                PROJECT_ROOT / "data" / "football.db"),
            "training_db": _artifact_sha256(
                PROJECT_ROOT / "data" / "training.db"),
        },
        # model info（registry champion 绑定）
        "model": _model_info_snapshot(),
        "timestamps": {
            "quality": paths.get("quality_ts"),
            "analysis": paths.get("analysis_ts"),
            "value": paths.get("value_ts"),
            "research_tasks": paths.get("research_tasks_ts"),
            "research": paths.get("research_ts"),
            "decision": paths.get("decision_ts"),
            "render": paths.get("render_ts"),
            "rank": paths.get("rank_ts"),
        },
    }
    p = run_dir / MANIFEST_NAME
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return p


def _model_info_snapshot() -> dict:
    """registry champion 的模型指纹（hash/model_id/trained_until/validation）。"""
    try:
        cfg = load_model_config()
        champion = get_champion(cfg["registry_db_path"])
        if not champion:
            return {"model_id": None, "status": "NO_CHAMPION"}
        metrics = champion.get("metrics_json") or {}
        val = metrics.get("validation") or {}
        return {
            "model_id": champion.get("model_id"),
            "elo_sha256": champion.get("elo_sha256"),
            "poisson_sha256": champion.get("poisson_sha256"),
            "trained_until": champion.get("trained_until"),
            "validation_passed": bool(val.get("passed")),
        }
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return {"model_id": None, "status": "UNREADABLE"}


def _latest_manifest() -> Optional[dict]:
    """最新 research run 的 manifest（无则 None）。

    优先取"完整 run"（analysis/value/research_tasks 齐全）——部分 run
    （如 --from-stage research_tasks 只生成任务）不应顶掉完整 run 的
    恢复目标；没有完整 run 时回退最新。

    Release Gate（2026-08-17 P0 修复）：返回 dict 附带 "_manifest_path"
    精确文件路径——恢复逻辑（cmd_online 断点续跑）依赖它定位 manifest；
    此前缺失导致 Path("")=Path(".") 恒 exists，反查 fallback 被跳过，
    render 收到 "--manifest ." 失败（断点恢复链路阻断）。
    """
    cands = sorted((PROJECT_ROOT / "output").glob(f"*_research/{MANIFEST_NAME}"),
                   reverse=True)
    if not cands:
        return None
    for p in cands:
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        m["_manifest_path"] = str(p)
        if all(m.get(k) for k in ("analysis", "value", "research_tasks")):
            return m
    try:
        m = json.loads(cands[0].read_text(encoding="utf-8"))
        m["_manifest_path"] = str(cands[0])
        return m
    except (OSError, json.JSONDecodeError):
        return None


def _manifest_paths(manifest: dict) -> dict[str, Path]:
    """manifest → paths（只取仍存在的文件）。"""
    paths: dict[str, Path] = {}
    for key in ("quality", "analysis", "value", "research_tasks", "research",
                "decision", "ranking", "render"):
        v = manifest.get(key)
        if v and Path(v).exists():
            paths[key] = Path(v)
    return paths


# ═══════════════════════════════════════════════════════════
# --check：离线链路六问
# ═══════════════════════════════════════════════════════════

def run_check() -> dict:
    """Model Registry 六问 → recommendation。"""
    cfg = load_model_config()
    status = get_status(cfg)
    champion = status.get("champion")
    champion_validated = bool(champion and
        (champion.get("metrics_json") or {}).get("validation", {}).get("passed"))
    recommendation = "direct_online"
    if not status["has_valid_model"]:
        recommendation = "run_offline_first"
    elif status["new_results_since_training"] > 0:
        recommendation = "run_offline_first"
    elif status["poisson_refit_due"]:
        recommendation = "run_offline_first"
    elif champion and not champion_validated:
        # champion 存在但 validation 未通过：模型未经前向验证，不得直接上线
        recommendation = "run_offline_first"
    result = {
        "six_questions": {
            "has_valid_model": status["has_valid_model"],
            "trained_until": champion.get("trained_until") if champion else None,
            "new_results_since_training": status["new_results_since_training"],
            "elo_needs_update": status["elo_needs_update"],
            "poisson_refit_due": status["poisson_refit_due"],
            "champion_validated": champion_validated,
        },
        # 2026-08-17 lineage：champion 完整指纹（freshness audit 消费——
        # 之前 check 缺 champion 键导致 audit 的 model_id/hash 恒 None）
        "champion": champion,
        "data": status.get("data"),
        # Freshness 三层分离（2026-08-15）：model vs dataset vs 现实时间
        "freshness": status.get("freshness"),
        "recommendation": recommendation,
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    return result


def _artifact_sha256(path: Optional[Path]) -> Optional[str]:
    import hashlib
    if not path or not path.exists():
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def check_artifact_integrity() -> Optional[str]:
    """线上链路启动校验：production 模型文件必须等于 champion 绑定的版本。

    champion 记录训练通过时的 elo/poisson 文件 hash；若文件被未验证的
    训练覆盖（hash 不匹配），拒绝进入线上链路（防"验证失败的模型上线"）。
    无 champion / 无 hash 记录 → 返回 None（由六问检查兜底）。
    """
    cfg = load_model_config()
    champion = get_champion(cfg["registry_db_path"])
    if not champion:
        return None
    model_dir = Path(cfg["model_dir"])
    checks = [
        (champion.get("elo_sha256"), model_dir / "elo_ratings.json", "Elo"),
        (champion.get("poisson_sha256"), model_dir / "poisson_models.json",
         "Poisson"),
    ]
    for bound, path, label in checks:
        if not path.exists():
            return f"{label} 模型文件缺失: {path}"
        if bound is None:
            # 2026-08-17 P0 审查修复：champion 无 hash 绑定（旧训练）→
            # 无法证明模型文件未被未验证覆盖 → fail-closed（不静默跳过）
            return (f"{label} champion(model_id={champion['model_id']}) 缺 "
                    f"模型 hash 绑定——无法审计文件完整性，请重新训练后上线")
        if _artifact_sha256(path) != bound:
            return (f"{label} 模型文件与 champion(model_id={champion['model_id']}) "
                    f"绑定的版本不一致——文件可能被未验证的训练覆盖，"
                    f"请先运行 --offline 重新训练并验证")
        # 旧 schema 拦截：Poisson v1（venue baseline 含中立场污染）即使
        # champion hash 匹配也不得继续使用——污染不可逆推，必须全量重训
        if label == "Poisson":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                ver = int(data.get("schema_version") or 1)
                if ver < 2:
                    return ("Poisson 模型为旧 schema v%(v)d（venue baseline 含"
                            "中立场污染，无法逆推恢复）——请先运行 --offline "
                            "全量重训后再上线" % {"v": ver})
            except (OSError, ValueError, KeyError, TypeError):
                pass
        # 旧 schema 拦截：Elo v1（draw 训练状态不可靠 / expected 方向错误）
        # 不得继续使用——不静默迁移，必须全量重训
        if label == "Elo":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                ver = int(data.get("schema_version") or 1)
                if ver < 2:
                    return ("Elo 模型为旧 schema v%(v)d（draw 训练状态不可靠，"
                            "无法安全增量）——请先运行 --offline 全量重训后再上线"
                            % {"v": ver})
            except (OSError, ValueError, KeyError, TypeError):
                pass
    return None


def print_check(result: dict) -> None:
    q = result["six_questions"]
    print("总控检查（Offline 链路六问）")
    print("─" * 52)
    print(f"有无 VALID 模型 : {'是' if q['has_valid_model'] else '否'}")
    print(f"trained_until   : {q['trained_until']}")
    print(f"新增完赛数据    : {q['new_results_since_training']} 场")
    print(f"Elo 需增量更新  : {'是' if q['elo_needs_update'] else '否'}")
    print(f"Poisson refit   : {'到期' if q['poisson_refit_due'] else '未到期'}")
    print(f"champion 验证   : {'通过' if q['champion_validated'] else '—'}")
    f = result.get("freshness") or {}
    print(f"model_trained_until : {f.get('model_trained_until')}")
    print(f"dataset_latest      : {f.get('dataset_latest_finished')}"
          f"（{f.get('dataset_freshness_status')}，阈值 {f.get('dataset_max_age_days')} 天）")
    print(f"dataset_refreshed_at: {f.get('dataset_refreshed_at')}")
    print(f"model vs dataset    : {f.get('model_vs_dataset_status')}")
    print(f"建议           : {'先运行离线 Pipeline' if result['recommendation'] == 'run_offline_first' else '直接进入线上链路'}")


# ═══════════════════════════════════════════════════════════
# 阶段执行
# ═══════════════════════════════════════════════════════════

def run_stage(name: str, extra_args: Optional[list[str]] = None,
              dry_run: bool = False) -> dict:
    """执行一个阶段；返回 {name, cmd, status, output}。"""
    script, base_args = STAGE_CMDS[name]
    cmd = [PYTHON, str(PROJECT_ROOT / script)] + base_args + (extra_args or [])
    if dry_run:
        print("  [dry-run] " + " ".join(cmd))
        return {"name": name, "cmd": " ".join(cmd), "status": "dry-run",
                "output": None}

    logger.info("执行阶段 %s: %s", name, " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT),
                          capture_output=True, text=True, encoding="utf-8")
    status = "ok" if proc.returncode == 0 else "failed"
    stderr_tail = proc.stderr[-800:] if proc.stderr else ""
    if proc.stdout:
        print(proc.stdout[-600:])
    if status == "failed" and stderr_tail:
        print(stderr_tail, file=sys.stderr)
        # 失败原因进报告（事后可排查）
        if name == "crawl":
            print("\n⚠ 爬虫失败：临时库数据可能过期/不完整，"
                  "后续阶段将基于现有数据运行，请确认数据可用性。", file=sys.stderr)
    return {"name": name, "cmd": " ".join(cmd), "status": status,
            "output": _stage_output(name) if status == "ok" else None,
            "stderr_tail": stderr_tail if status == "failed" else None}


def _stage_output(name: str) -> Optional[str]:
    """阶段完成后定位最新产物。"""
    output_root = PROJECT_ROOT / "output"
    if name in ("crawl", "train_elo", "train_poisson", "offline_pipeline",
                "backtest", "validate", "research_ingest"):
        return None  # 无固定产物目录（由下游阶段自动衔接）
    glob = _OUTPUT_GLOBS.get(name)
    if not glob:
        return None
    latest = _latest_output(output_root, glob)
    return str(latest) if latest else None


def print_stages(stages: list[dict]) -> None:
    print("─" * 52)
    for s in stages:
        mark = {"ok": "✓", "failed": "✗", "skipped": "—", "dry-run": "…"}.get(
            s["status"], "?")
        out = f"  → {s['output']}" if s.get("output") else ""
        print(f"  {mark} {s['name']:<18} {s['status']}{out}")


# ═══════════════════════════════════════════════════════════
# 链路编排
# ═══════════════════════════════════════════════════════════

def cmd_offline(dry_run: bool, force: bool) -> list[dict]:
    """离线 pipeline：prep → train → backtest → validate → registry（champion）。"""
    print("═══ 离线链路 Offline Pipeline ═══")
    stages = []
    extra = ["--force"] if force else []
    stages.append(run_stage("offline_pipeline", extra, dry_run=dry_run))
    print_stages(stages)
    return stages


def cmd_online(dry_run: bool, crawl: bool, from_stage: Optional[str],
               ingest_research: Optional[str],
               allow_stale_db: bool = False,
               debug: bool = False) -> list[dict]:
    """线上链路：quality → analysis → value → research → decision → render。

    显式传递上游产物路径（run lineage）：下游只消费本次 run 的 artifact，
    禁止 latest glob 混用旧 run 数据。
    """
    print("═══ 线上链路 Online Pipeline ═══")
    if not dry_run:
        # 启动 Preflight（E，2026-08-16）：必要核心资产缺失 → fail fast，
        # 不大量 silent fallback 让系统表面正常运行
        from skill.preflight import run_preflight
        pf = run_preflight()
        if not pf["ok"]:
            print("✗ 启动 Preflight 失败——缺失必要核心资产:")
            for rel, desc in pf["missing_core"].items():
                print(f"  - {rel}  （{desc}）")
            print("  请先运行离线 Pipeline 补齐后重试（python skill/master.py --offline）")
            raise SystemExit("preflight failed: 必要核心资产缺失")
        # 强制离线链路检查：模型未就绪（含 champion 未验证）→ 拒绝直接上线
        check = run_check()
        if check["recommendation"] == "run_offline_first":
            print_check(check)
            raise SystemExit("模型状态未就绪（六问检查未通过），请先运行 "
                             "--offline 或 --all 再进入线上链路")
        # champion 绑定产物校验：模型文件被未验证训练覆盖 → 拒绝上线
        mismatch = check_artifact_integrity()
        if mismatch:
            raise SystemExit(f"模型产物校验失败：{mismatch}")
    stages = []
    paths: dict[str, Optional[Path]] = {}
    if crawl:
        st = run_stage("crawl", dry_run=dry_run)
        # crawl fail-fast（2026-08-15）：用户显式请求 --crawl 时，爬虫失败
        # 默认终止线上链路——绝不静默使用旧 football.db 产出"看起来正常"的结果
        if st["status"] in ("ok", "dry-run"):
            st["crawl_status"] = "ok"
            st["database_refreshed_at"] = datetime.now().astimezone().isoformat(
                timespec="seconds") if not dry_run else None
            st["using_stale_database"] = False
            if not dry_run:
                _write_last_crawl(st["database_refreshed_at"])
        else:
            st["crawl_status"] = "failed"
            st["database_refreshed_at"] = _read_last_crawl()
            st["using_stale_database"] = allow_stale_db
            if allow_stale_db:
                print("\n⚠ 爬虫失败，但指定了 --allow-stale-db："
                      "继续使用现有 football.db（using_stale_database=true，"
                      f"上次成功刷新 {st['database_refreshed_at'] or '未知'}）")
            else:
                print("\n✗ 爬虫失败：默认终止线上链路——不基于过期/不完整数据继续。")
                print("  确认数据可用后可用 --crawl --allow-stale-db 显式继续，"
                      "或用 --match-list-file 重新导入赛程后重试。")
                for n in ("quality", "analysis", "value", "research_tasks",
                          "decision", "rank", "render"):
                    stages.append({"name": n, "cmd": None, "status": "skipped",
                                   "output": None, "reason": "crawl_failed"})
                stages.append(st)
                print_stages(stages)
                return stages
        stages.append(st)
    if ingest_research:
        # 绑定最新 research run 的 manifest：任务文件与输出目录必须来自
        # 同一 run（精确路径，防回填到别的 run / 串 run）
        manifest = _latest_manifest()
        ingest_extra = ["--input", ingest_research]
        res_dir = None
        if manifest and manifest.get("research_tasks") \
                and Path(manifest["research_tasks"]).exists():
            ingest_extra += ["--tasks-input", manifest["research_tasks"]]
            res_dir = Path(manifest["research_tasks"]).parent
            ingest_extra += ["--output-dir", str(res_dir)]
            paths.update(_manifest_paths(manifest))
            print(f"  （回填绑定 run {manifest['run_id']} 的任务清单）")
        stages.append(run_stage("research_ingest", ingest_extra, dry_run=dry_run))
        if manifest and res_dir:
            # ingest 输出到 manifest 所在目录，并更新 manifest 的 research 路径
            paths["research"] = res_dir / "research.jsonl"
            if not dry_run:
                _write_manifest(res_dir, paths)   # 保留 manifest 原 run_id
            # 回填后的 decision 需要同 run 的 analysis/value：缺则拒绝，
            # 防止 B 轮 analysis/value + A 轮 research 的串 run 组合
            missing = [k for k in ("analysis", "value") if k not in paths]
            if missing and not dry_run:
                raise SystemExit(
                    f"run {manifest['run_id']} 缺少 {missing} 产物——该 run 未跑完整上游，"
                    f"无法安全回填。请先补跑上游：--online --from-stage {missing[0]}")
        else:
            # 无 manifest（旧流程）：fallback 最新 research.jsonl
            out_root = PROJECT_ROOT / "output"
            latest_res = sorted(out_root.glob("*_research/research.jsonl"),
                                reverse=True)
            if latest_res:
                paths["research"] = latest_res[0]
        paths["research_tasks"] = None  # 已回填，无需再生成任务

    # 2026-08-17 lineage：run 身份与 manifest（正式编排唯一来源）。
    # 2026-08-18 修复：decision/rank 需要 run_id，但 manifest 在 research_tasks
    # 才创建——用旧 manifest 的 run_id 会把本次 decision 挂到旧 run。
    # 本次运行生成新 run_id（resume 时沿用 manifest 的 run_id）。
    debug_mode = bool(debug)
    run_id = None
    manifest_path = None
    _m0 = _latest_manifest()
    if _m0:
        manifest_path = Path(_m0.get("_manifest_path") or "")
    if from_stage and _m0:
        run_id = _m0.get("run_id")          # 断点续跑：沿用同一 run
    elif not from_stage:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_run"
        if not manifest_path.exists():
            # 从 research 目录反查 manifest 文件
            res_dir = Path(str(_m0.get("research") or "")).parent                 if _m0.get("research") else None
            cand = res_dir / MANIFEST_NAME if res_dir else None
            manifest_path = cand if cand and cand.exists() else None
    # stage7/8 传 --run-id 需要 run_id 已知——manifest 在 research 目录，
    # 其 run_id 即本 run 身份（同一 run 内多 manifest 覆盖时以最新为准）
    if run_id and manifest_path:
        print(f"  （lineage: run_id={run_id}，manifest={manifest_path.name}）")

    order = ["quality", "analysis", "value", "decision", "rank",
             "research_tasks", "render"]
    if ingest_research and not from_stage:
        # 回填后直接从 Stage 7 继续（上游已在 manifest run 完成，不重跑）
        order = ["decision", "rank", "render"]
    if from_stage:
        if from_stage not in order:
            raise SystemExit(f"未知阶段: {from_stage}（可选 {order}）")
        order = order[order.index(from_stage):]
        # 断点恢复：research_tasks 之后的阶段从最新 manifest 读取精确路径，
        # 防止 latest glob 串到另一个 run（analysis_B + value_B + research_A）
        if from_stage in ("decision", "rank", "research_tasks", "render"):
            m = _latest_manifest()
            if m:
                paths.update(_manifest_paths(m))
                print(f"  （断点恢复：从 run {m['run_id']} 的 manifest 加载产物路径）")
                missing = [k for k in ("analysis", "value", "ranking") if k not in paths]
                if missing and not dry_run:
                    raise SystemExit(
                        f"run {m['run_id']} 缺少 {missing} 产物——该 run 未跑完整上游，"
                        f"无法安全恢复。请先补跑：--online --from-stage {missing[0]}")
            else:
                # 2026-08-17 lineage：断点恢复（decision/render）无 manifest
                # → fail-closed（绝不 latest 串 run）；--debug 才允许回退
                if dry_run:
                    print("  ⚠ 未找到 run manifest（dry-run 不阻断）")
                elif getattr(args, "debug", False):
                    print("  ⚠ 调试模式：未找到 manifest，允许 latest 回退（仅排查）")
                else:
                    raise SystemExit(
                        "lineage gate: 断点恢复（decision/render）找不到 run "
                        "manifest——无法证明产物来自同一 run。请从完整 run 继续，"
                        "或用 --debug（仅手动排查）")

    for name in order:
        extra: list[str] = []
        if name == "analysis" and paths.get("quality"):
            extra = ["--quality", str(paths["quality"])]
        elif name == "value" and paths.get("analysis"):
            extra = ["--analysis", str(paths["analysis"])]
        elif name == "research_tasks":
            if (paths.get("research_tasks") is None
                    and paths.get("research") is None
                    and paths.get("ranking")):
                # 2026-08-17 架构重构：任务选择在 Quant Ranking 之后——
                # 显式传本 run 的 ranking + analysis + decision（联网任务
                # 只能读取已完成 base_stars；禁止 latest 串 run）
                extra = ["--ranking", str(paths["ranking"])]
                if paths.get("analysis"):
                    extra += ["--analysis", str(paths["analysis"])]
                if paths.get("decision"):
                    extra += ["--decision", str(paths["decision"])]
                if run_id:
                    extra += ["--run-id", run_id]
            elif paths.get("research"):
                print("  （research 已回填，跳过任务生成）")
                continue
        elif name == "decision":
            extra = []
            if paths.get("value"):
                extra += ["--value", str(paths["value"])]
            if paths.get("analysis"):
                extra += ["--analysis", str(paths["analysis"])]
            if paths.get("research"):
                extra += ["--research", str(paths["research"])]
            # C2（2026-08-16）：research_tasks 必须来自同一 run——
            # 经 manifest 的精确路径显式传入，禁止 Stage 7 回退 latest glob
            if paths.get("research_tasks"):
                extra += ["--tasks", str(paths["research_tasks"])]
            # 2026-08-17 lineage：run_id 写入决策记录（render 前校验）
            if run_id:
                extra += ["--run-id", run_id]
        elif name == "rank":
            # Stage 7B Quant Ranking：消费同 run 的 decision/value/analysis
            extra = []
            if paths.get("decision"):
                extra += ["--decision", str(paths["decision"])]
            if paths.get("value"):
                extra += ["--value", str(paths["value"])]
            if paths.get("analysis"):
                extra += ["--analysis", str(paths["analysis"])]
        elif name == "render":
            extra = []
            for key, flag in (("analysis", "--analysis"), ("value", "--value"),
                              ("research", "--research"), ("decision", "--decision"),
                              ("ranking", "--ranking")):
                if paths.get(key):
                    extra += [flag, str(paths[key])]
            # 2026-08-17 lineage：正式编排传 run_id + manifest（render 侧
            # 跨 artifact 校验；--debug 走手动模式）
            if run_id:
                extra += ["--run-id", run_id]
                if manifest_path:
                    extra += ["--manifest", str(manifest_path)]
            if debug_mode:
                extra += ["--debug"]
        st = run_stage(name, extra, dry_run=dry_run)
        stages.append(st)
        # 2026-08-17 lineage：decision/rank/render 完成后更新 manifest（同 run
        # 的精确路径 + 时间戳），保证报告可追溯完整链路
        if st["status"] == "ok" and name in ("decision", "rank", "render"):
            out = _stage_output(name)
            if out:
                # rank 阶段产物键为 ranking（manifest/render 消费名）
                key = "ranking" if name == "rank" else name
                paths[key] = Path(out)
                paths[f"{key}_ts"] = datetime.now().astimezone().isoformat(
                    timespec="seconds")
                if manifest_path:
                    _write_manifest(manifest_path.parent, paths, run_id=run_id)
        if st["status"] == "failed":
            # fail-fast：后续阶段全部跳过——不基于坏产物继续，也不回捡旧产物
            for n in order[order.index(name) + 1:]:
                stages.append({"name": n, "cmd": None, "status": "skipped",
                               "output": None})
            break
        out = _stage_output(name)
        if out:
            paths[name] = Path(out)
            # 阶段 6 任务 run 完成：写 lineage manifest（精确路径供下游/恢复）
            if name == "research_tasks" and not dry_run:
                _write_manifest(Path(out).parent, paths, run_id=run_id)
                if not dry_run and not ingest_research:
                    # 暂停：联网情报未回填，render 不得自动继续。
                    # 回填后运行 --ingest-research 或 --online --from-stage render 续跑
                    print("⏸ 阶段 6 搜索任务已生成——线上链路暂停，等待联网情报回填。")
                    print("  请加载 football-research skill 联网搜索，完成后运行:")
                    print("    python skill/master.py --ingest-research "
                          "output/research_results.jsonl")
                    print("    python skill/master.py --online --from-stage render")
                    print("  （research 仅 annotation，不改变量化裁决）")
                    for n in order[order.index(name) + 1:]:
                        stages.append({"name": n, "cmd": None, "status": "skipped",
                                       "output": None, "reason": "research_pause"})
                    break

    print_stages(stages)
    return stages


def cmd_all(dry_run: bool, crawl: bool, force: bool,
            allow_stale_db: bool = False, debug: bool = False
            ) -> tuple[list[dict], dict]:
    """check → (offline if needed) → online。"""
    print("═══ 总控全链路 ═══")
    check = run_check()
    print_check(check)
    stages = []
    if check["recommendation"] == "run_offline_first":
        stages += cmd_offline(dry_run=dry_run, force=force)
        if any(s["status"] == "failed" for s in stages):
            print("（离线 Pipeline 失败，跳过线上链路——不基于坏模型继续）")
            return stages, check
    else:
        print("（模型状态正常，跳过离线 Pipeline）")
    stages += cmd_online(dry_run=dry_run, crawl=crawl, from_stage=None,
                         ingest_research=None, allow_stale_db=allow_stale_db,
                         debug=debug)
    return stages, check


def save_report(check: Optional[dict], stages: list[dict]) -> dict:
    out = PROJECT_ROOT / "output" / \
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_master"
    out.mkdir(parents=True, exist_ok=True)
    # 数据入口状态（禁止静默 fallback：报告必须明确记录）
    crawl_stage = next((s for s in stages if s["name"] == "crawl"), None)
    data_entry = {
        "crawl_status": (crawl_stage.get("crawl_status", "skipped")
                         if crawl_stage else "skipped"),
        "database_refreshed_at": (crawl_stage.get("database_refreshed_at")
                                  if crawl_stage else None),
        "using_stale_database": bool(crawl_stage
                                     and crawl_stage.get("using_stale_database")),
    }
    # 2026-08-17 freshness audit：每次生产运行保存完整 freshness 指纹
    # （check 可能为 None 的路径——--online/--offline 分支也补跑 check）
    fresh = {}
    if check:
        champ = (check.get("six_questions") or {}).get("trained_until")
        _ch = check.get("champion") or {}
        _val = (_ch.get("metrics_json") or {}).get("validation") or {}
        fresh = {
            "model_id": _ch.get("model_id"),
            "model_version": _ch.get("model_id"),
            "model_hash_elo": _ch.get("elo_sha256"),
            "model_hash_poisson": _ch.get("poisson_sha256"),
            "trained_until": champ,
            "training_dataset_latest": ((check.get("data") or {})
                                        .get("last_match_time")),
            # validation 指纹（registry 无独立 validation_id 列——
            # 用 validation 产物时间戳派生唯一指纹，可追溯到具体验证运行）
            "validation_id": _val.get("generated_at"),
            "validation_passed": (check.get("six_questions") or {})
                                 .get("champion_validated"),
            # 诚实标注验证范围：当前 validate 仅 1X2 分市场（AH/OU 未验证）
            "validation_market_scope": "1x2_only",
            "new_results_since_training": (check.get("six_questions") or {})
                                          .get("new_results_since_training"),
            "freshness_status": ((check.get("freshness") or {})
                                 .get("dataset_freshness_status")),
            "freshness_reason": ((check.get("freshness") or {}).get("reason")),
            "checked_at": check.get("checked_at"),
        }
    report = {
        "check": check,
        "freshness_audit": fresh,
        "stages": stages,
        "data_entry": data_entry,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    path = out / "master_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return {"path": str(path), "dir": str(out)}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="总控 skill：检查离线链路 → 调度全链路（离线/线上）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--preflight", action="store_true",
                        help="启动资产检查（必要核心资产缺失 → fail fast）")
    parser.add_argument("--check", action="store_true", help="离线链路六问检查")
    parser.add_argument("--offline", action="store_true", help="运行离线 Pipeline")
    parser.add_argument("--online", action="store_true", help="运行线上链路")
    parser.add_argument("--all", action="store_true", help="全链路（check → offline? → online）")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令序列（不执行）")
    parser.add_argument("--crawl", action="store_true", help="线上前先跑爬虫刷新临时库")
    parser.add_argument("--allow-stale-db", action="store_true",
                        help="--crawl 失败时仍继续使用现有 football.db（显式确认，否则终止）")
    parser.add_argument("--force", action="store_true", help="离线强制全量重建/refit")
    parser.add_argument("--from-stage", default=None, help="线上断点续跑（如 decision）")
    parser.add_argument("--debug", action="store_true",
                        help="调试模式：允许 latest fallback（正式编排禁止串 run）")
    parser.add_argument("--ingest-research", default=None, help="阶段 6 搜索回填文件路径")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    stages: list[dict] = []
    check = None
    if args.check:
        check = run_check()
        print_check(check)
        save_report(check, stages)
        return 0
    if args.offline:
        stages = cmd_offline(dry_run=args.dry_run, force=args.force)
        # 2026-08-17 freshness：--offline 也记录模型状态（非 dry-run）
        if not args.dry_run:
            check = run_check()
    elif args.online:
        # 2026-08-17 freshness：正式线上运行前必须跑六问检查（非 dry-run）
        if not args.dry_run:
            check = run_check()
        stages = cmd_online(dry_run=args.dry_run, crawl=args.crawl,
                            from_stage=args.from_stage,
                            ingest_research=args.ingest_research,
                            allow_stale_db=args.allow_stale_db,
                            debug=args.debug)
    elif args.all:
        stages, check = cmd_all(dry_run=args.dry_run, crawl=args.crawl,
                                force=args.force,
                                allow_stale_db=args.allow_stale_db,
                                debug=args.debug)
    else:
        parser.print_help()
        return 0

    paths = save_report(check, stages)
    failed = [s for s in stages if s["status"] == "failed"]
    print("─" * 52)
    print(f"总控完成: {len(stages)} 个阶段，失败 {len(failed)}")
    print(f"报告: {paths['path']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
