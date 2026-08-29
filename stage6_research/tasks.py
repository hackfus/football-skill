"""
搜索任务生成 — 数据流隔离（防 confirmation bias 的代码级保证）

只读取 analysis.jsonl 的**比赛标识字段**（match_id / league_name / home_team /
away_team / kickoff），绝不读取 model / market 字段；生成的任务对象在
JSON 序列化后不含任何模型概率、EV、市场判断信息。

任务对象结构：
    {
      "match_id": "...",
      "league_name": "...", "home_team": "...", "away_team": "...",
      "kickoff": "...",
      "objective": "给 agent 的自然语言搜索指令（客观问题清单 + 期望 schema）",
      "expected_schema": {...}
    }

Predecision whitelist（2026-08-15）：
- Research 任务只来自"经过 Value + static eligibility 后仍可能成为最终
  CANDIDATE"的比赛（select_research_targets，星级驱动）联网搜索
- whitelist 复用 Stage 7 的静态规则（rules.precheck，单一来源）——
  低 EV / no_history / conflict / cup / kickoff 已过 的比赛不生成任务
- 同一比赛多个 contract 只生成一个比赛级任务（去重）
"""
import json
import logging
from pathlib import Path
from typing import Optional

from stage7_decision.rules import precheck, CandidateContext, _site_now
from stage7_decision.config import DEFAULT_CONFIG as _DECISION_DEFAULTS
from .team_entity import EntityResolver
from .competition_locale import CompetitionLocaleResolver
from .query_planner import get_planner, _is_cup_competition

logger = logging.getLogger(__name__)

# 任务中的客观情报问题（精简核心，降低单任务执行难度）
QUERIES = [
    "伤停/停赛（关键球员，含来源）",
    "预计首发/阵容轮换",
    "近期状态（近 5 场正式比赛）",
    "战意与赛季目标（保级/争冠/杯赛轮换）",
]

# 推荐搜索词模板（agent 直接用，减少摸索）
SEARCH_HINT_TEMPLATES = [
    "{home} {away} 伤停 首发 阵容",
    "{home} 近5场战绩",
    "{away} 近5场战绩",
    "{league} {home} {away} 赛前新闻",
]

# 期望返回的 JSON schema 说明（与 schema.py 一致，供 agent 填写）
SCHEMA_HINT = """{
  "facts": [
    {
      "claim": "可验证的事实陈述",
      "intent": "injury|suspension|lineup|rotation|press_conference|schedule|motivation|other",
      "favorable_to": "home|away|neutral|null（该情报利好主队/客队/中性；无明确倾向填 null）",
      "source": "来源名称或URL",
      "source_type": "official|media|social|unknown",
      "published_at": "ISO8601 时间戳（该情报的发布/发生时间；未知则填 null，不要用搜索时间冒充）"
    }
  ],
  "uncertainties": ["未能确认的信息"],
  "risks": [{"type": "injury|suspension|lineup|motivation|weather|coach|other", "detail": "风险描述"}],
  "notes": "其他说明"
}"""


def _whitelist_context(cand: dict, analysis: Optional[dict],
                       comp_routes: dict, cfg: dict, now) -> CandidateContext:
    """为 value 候选构造静态 eligibility 上下文（不含任何市场方向/EV 输出）。"""
    quote = cand.get("executable_quote") or {}
    ana_ctx = (analysis or {}).get("context") or {}
    teams = ana_ctx.get("teams") or {}
    comp_id = str((analysis or {}).get("sclass_id") or "")
    route = comp_routes.get(comp_id) if comp_routes else None
    # 2026-08-16 审计：kickoff 优先取候选，缺省回退 analysis 记录——
    # precheck 对缺失 kickoff 已保守 SKIP（rules.py），value 记录不带
    # kickoff 时若 analysis 有则必须用上，否则 whitelist 会误过滤
    kickoff = cand.get("kickoff") or (analysis or {}).get("kickoff")
    return CandidateContext(
        ev=float(cand.get("ev") or 0.0),
        edge_pp=cand.get("edge_pp"),
        selection=cand.get("selection") or "home",
        market_type=cand.get("market_type") or "1x2",
        league_name=cand.get("league_name"),
        kickoff=kickoff,
        quote_timestamp=quote.get("timestamp"),
        quote_odds=quote.get("odds"),
        quote_water=quote.get("water"),
        quote_line=quote.get("line"),
        team_n_games={
            "home": (teams.get("home") or {}).get("n_games", 0),
            "away": (teams.get("away") or {}).get("n_games", 0),
        },
        research=None,
        quote_current=None,
        is_cup=None if route is None else (route == "cups"),
        now=now,
    )


def _norm_name(value: Optional[str]) -> str:
    """名称归一化：去空白、全角→半角（精确匹配用，不做子串）。"""
    if not value:
        return ""
    out = []
    for ch in str(value).strip():
        code = ord(ch)
        if code == 0x3000:
            out.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    return "".join(out).strip()


def _priority_entries(cfg: dict) -> list:
    """规范化 priority 白名单条目：str → {"name": str}（旧配置兼容）。"""
    out = []
    for k in cfg.get("research_league_priority", []):
        if isinstance(k, dict):
            out.append(k)
        elif isinstance(k, str) and k:
            out.append({"name": k})
    return out


def _entry_aliases(entry: dict) -> list[str]:
    aliases = [entry.get("name")] + list(entry.get("aliases") or [])
    return [a for a in aliases if a]


def _league_rank(league_name: Optional[str], cfg: dict,
                 competition_id: Optional[str] = None) -> Optional[int]:
    """联赛优先级：-1=排除（不搜索）；None=普通（仅 ★★ 联网判定用）；
    >=0=research priority 序号（可联网）。

    2026-08-16 精确匹配重构（禁止无边界 substring 判断重点赛事）：
      - exclude（黑名单）：子串刻意宽松（友谊赛等命名变体多）
      - priority（白名单）：
          1. competition_id 精确匹配（= sclass_id，跨 stage 稳定）
          2. 无 ID 命中 → 规范化 name / alias 精确匹配
        绝不 substring——"日职" 不会命中日职乙/日职丙/日职女乙，
        "西甲" 不会命中墨西甲。
    """
    name = _norm_name(league_name)
    for k in cfg.get("research_league_exclude", []):
        if k and k in str(league_name or ""):
            return -1
    cid = _norm_name(competition_id)
    for i, entry in enumerate(_priority_entries(cfg)):
        # competition_id 精确匹配优先
        if cid and entry.get("competition_id") and \
                _norm_name(entry["competition_id"]) == cid:
            return i
        for alias in _entry_aliases(entry):
            if name and _norm_name(alias) == name:
                return i
    return None


def select_research_targets(ranking_records: list[dict],
                             analysis_index: dict,
                             cfg: dict,
                             comp_routes: Optional[dict] = None,
                             limit: Optional[int] = None) -> tuple[list[dict], dict]:
    """Research Target Selection（2026-08-17 架构重构，Stage 7B 之后）。

    联网任务只能读取已经完成的 base_stars / base_score——输入为
    ranking.jsonl（Quant Ranking 产物）+ analysis + decision。

    选择规则（严格，priority 名单只用于 ★★ 判定，绝不覆盖三星）：
      base_stars == 3          → RESEARCH_REQUIRED（不区分联赛）
      base_stars == 2 + priority → RESEARCH_REQUIRED
      其余（★ / SKIP / WAIT / 无 ranking）→ 不联网

    预算截断优先级：★★★ score 高→低，其次 ★★ priority score 高→低
    （绝不先按 league 筛再看星级）。

    返回 (targets, stats)：
      targets — 每场一条（标识字段 + base_stars + is_research_priority），
                不输出任何 EV/概率/方向（联网 agent 只需标识 + 星级）
      stats   — 严格独立统计（见 docstring 字段说明）
    """
    cfg = {**_DECISION_DEFAULTS, **cfg}
    stats = {
        "eligible_matches": 0,          # 有 ranking 且 EXECUTABLE 的场次
        "three_star_matches": 0,        # ★★★ 场次
        "priority_two_star_matches": 0, # ★★ + priority 场次
        "research_required_matches": 0, # 实际选中联网的场次（= 上述两者）
        "tasks_created": 0,             # 真正创建的任务数（== len(research_tasks)）
        "tasks_succeeded": 0,           # 回填成功数（ingest 阶段填）
        "tasks_failed": 0,              # 搜索/回填失败数（ingest 阶段填）
        "tasks_skipped": 0,             # 未创建任务（★/SKIP/WAIT/无 ranking）
        "filtered_by_reason": {},
        "league_excluded": 0,
    }
    targets: list[dict] = []
    for rank in ranking_records:
        mid = str(rank.get("match_id") or "")
        if not mid:
            continue
        ana = analysis_index.get(mid)
        # 仅 EXECUTABLE CANDIDATE 进入联网候选：ranking 记录自身携带决策
        # 状态（Stage 7B 只对 executable 评分并写入 decision/is_executable；
        # SKIP/WAIT 无 ranking → 永远不联网）。不依赖 decision_index——
        # 同场多合同 last-wins 可能覆盖为 REJECTED_CONFLICT 记录。
        if not (rank.get("is_executable") is True
                and rank.get("decision") == "CANDIDATE"):
            stats["tasks_skipped"] += 1
            continue
        stars = int(rank.get("base_stars") or 0)
        league = (ana or {}).get("league_name")
        competition_id = str((ana or {}).get("sclass_id") or "") or None
        lrank = _league_rank(league, cfg, competition_id=competition_id)
        if lrank == -1:
            # 明确排除赛事（友谊赛等）不生成任务
            stats["league_excluded"] += 1
            stats["tasks_skipped"] += 1
            continue
        is_priority = lrank is not None and lrank >= 0
        stats["eligible_matches"] += 1
        if stars >= 3:
            required = True
            stats["three_star_matches"] += 1
        elif stars == 2 and is_priority:
            required = True
            stats["priority_two_star_matches"] += 1
        else:
            required = False
            stats["tasks_skipped"] += 1
        if not required:
            continue
        stats["research_required_matches"] += 1
        targets.append({
            "match_id": mid,
            "league_name": league,
            "home_team": (ana or {}).get("home_team"),
            "away_team": (ana or {}).get("away_team"),
            "kickoff": (ana or {}).get("kickoff"),
            "team_ids": {
                "home": ((ana or {}).get("team_ids") or {}).get("home"),
                "away": ((ana or {}).get("team_ids") or {}).get("away"),
            },
            "competition_id": competition_id,
            # 联网读取已完成星级（只读，不改写）
            "base_stars": stars,
            "base_score": rank.get("base_score"),
            "is_research_priority": is_priority,
        })
    # 预算截断优先级：★★★ score 高→低；★★ priority score 高→低
    targets.sort(key=lambda t: (-t["base_stars"], -(t.get("base_score") or 0.0)))
    if limit and len(targets) > limit:
        targets = targets[:limit]
    return targets, stats


def _search_team_names(match: dict, side: str, cfg: dict,
                       resolver: Optional[EntityResolver]) -> dict:
    """解析球队搜索名（Team Entity Resolver）：返回 {names, team_id, alias_missing}。"""
    raw = match.get(f"{side}_team") or ""
    team_id = ((match.get("team_ids") or {}).get(side)) or None
    entity = (resolver.resolve(team_id, raw, match.get("league_name"))
              if resolver else None)
    if entity is None:
        return {"names": [raw] if raw else [], "team_id": team_id,
                "alias_missing": True}
    return {"names": entity.search_names(), "team_id": entity.team_id,
            "alias_missing": entity.alias_missing}


def build_task(match: dict, cfg: dict,
               resolver: Optional[EntityResolver] = None,
               locale_resolver: Optional[CompetitionLocaleResolver] = None) -> dict:
    """从 whitelist match 记录生成一个搜索任务。

    球队名经 Team Entity Resolver 解析为多语言搜索名（当地语言/英文/中文/
    简称），提升当地语言搜索召回率；resolver 缺失或解析失败时降级 raw 名
    （alias_missing=true 诊断标记），绝不 crash。
    """
    home = match.get("home_team") or ""
    away = match.get("away_team") or ""
    league = match.get("league_name") or ""
    home_info = _search_team_names(match, "home", cfg, resolver)
    away_info = _search_team_names(match, "away", cfg, resolver)
    home_main = home_info["names"][0] if home_info["names"] else home
    away_main = away_info["names"][0] if away_info["names"] else away
    # Competition Locale：赛事 → 国家/地区 → 搜索语言（当地语言优先）
    locale = None
    home_entity = away_entity = None
    if resolver is not None:
        home_entity = (resolver.resolve(home_info["team_id"], home, league)
                       if home_info["team_id"] or home else None)
        away_entity = (resolver.resolve(away_info["team_id"], away, league)
                       if away_info["team_id"] or away else None)
    if locale_resolver is not None:
        locale = locale_resolver.resolve(
            competition_id=match.get("competition_id"),
            league_name=league,
            home_entity=home_entity,
            away_entity=away_entity)
    locale_dict = locale.to_dict() if locale else {
        "competition_key": None, "competition_id": match.get("competition_id"),
        "country": None, "region": None, "preferred_languages": [],
        "search_locale": None, "fallback_languages": ["en"],
        "intercontinental": False, "locale_resolution_fallback": True}
    # Multi-language Query Plan（按球队 × intent × 语言，budget 内去重）
    # 预算按赛事重要性分配：priority 联赛（locale 命中）用 research_level；
    # 普通联赛用 research_level_normal（默认 LIGHT）——搜索资源聚焦重点赛事
    _root = Path(__file__).resolve().parent.parent
    planner = get_planner(_root / cfg.get("research_terms_path",
                                          "data/research_terms.json"))
    is_cup = _is_cup_competition(locale_dict.get("competition_key"),
                                 match.get("league_name"))
    # Research budget 基于真正的 research priority（2026-08-16）：
    # locale 只用于搜索本地化，不参与 budget 判定。
    # 直接调用（未经 select_research_targets）的记录缺字段 → 现场计算
    is_priority = match.get("is_research_priority")
    if is_priority is None:
        rank = _league_rank(match.get("league_name"), cfg,
                            competition_id=match.get("competition_id"))
        is_priority = rank is not None and rank >= 0
    plan_level = (cfg.get("research_level", "STANDARD")
                  if is_priority
                  else cfg.get("research_level_normal", "LIGHT"))
    query_plan = planner.plan(
        home_entity, away_entity, locale,
        competition_ctx={"is_cup": is_cup,
                         "competition_key": locale_dict.get("competition_key"),
                         "league_name": match.get("league_name")},
        level=plan_level)
    home_alt = ", ".join(home_info["names"][1:5]) if len(home_info["names"]) > 1 else ""
    away_alt = ", ".join(away_info["names"][1:5]) if len(away_info["names"]) > 1 else ""
    alt_note = ""
    if home_alt or away_alt:
        alt_note = ("\n球队别称（搜索命中率低时使用）：\n"
                    f"- 主队 {home_main}：{home_alt or '（无）'}\n"
                    f"- 客队 {away_main}：{away_alt or '（无）'}\n"
                    "\n")
    objective = (
        f"请联网搜索以下足球比赛的情报，只报告可验证的事实与证据，"
        f"不提供任何预测、比分判断或投注建议。\n"
        f"比赛：{home_main} vs {away_main}（{league}，北京时间 {match.get('kickoff')}）\n"
        f"搜索语言：{', '.join(locale_dict['preferred_languages']) or 'en'}\n"
        f"（语言区域 {locale_dict['search_locale'] or 'en'}，优先使用当地语言检索新闻与官方公告）\n"
        f"需要查找：\n" +
        "\n".join(f"{i + 1}. {q}" for i, q in enumerate(QUERIES[:cfg.get("max_queries_per_match", 8)])) +
        f"\n\n推荐搜索词（可直接使用，每场 2-3 次搜索即可）：\n" +
        "\n".join(f"- {t.format(home=home_main, away=away_main, league=league)}"
                  for t in SEARCH_HINT_TEMPLATES[:cfg.get("max_queries_per_match", 8)]) +
        f"\n\n请严格按以下 JSON 结构返回（不要添加其他字段）：\n{SCHEMA_HINT}"
    )
    return {
        "match_id": str(match["match_id"]),
        "league_name": league,
        "home_team": home,
        "away_team": away,
        "kickoff": match.get("kickoff"),
        # 多语言搜索名（Team Entity Resolver 输出；供 agent 检索）
        "home_names": home_info["names"],
        "away_names": away_info["names"],
        "home_team_id": home_info["team_id"],
        "away_team_id": away_info["team_id"],
        "alias_missing": home_info["alias_missing"] or away_info["alias_missing"],
        # Competition Locale（赛事 → 国家 → 搜索语言）
        "locale": locale_dict,
        # Multi-language Query Plan（可观测：搜索过什么、用什么语言/主题）
        "query_plan": [q.to_dict() for q in query_plan],
        # 执行引导（降低总搜索量）：P1 当地核心优先，情报充足时无需执行全部
        "search_guidance": (
            "按 search_pass 顺序执行：P1（当地语言核心，如伤停/首发）优先；"
            "P1 已获得可靠情报时无需执行全部 query。"
            if plan_level == "LIGHT" else
            "按 search_pass 顺序执行：P1 优先；P2/P3 仅在 P1 情报不足时执行。"),
        # provider capability（2026-08-16）：当前为外部 agent 执行模式——
        # language/market 由 query_plan 的 query_language/search_locale 表达；
        # domain filter（site:）未实现，如实记录而非假装支持
        "provider_capability": {
            "mode": "external_agent",
            "language_param": "query_language",
            "locale_param": "search_locale",
            "domain_filter": False,
            "freshness_param": False,
        },
        # 推荐搜索词（agent 直接用）
        "search_hints": [t.format(home=home_main, away=away_main, league=league)
                         for t in SEARCH_HINT_TEMPLATES[:cfg.get("max_queries_per_match", 8)]],
        "objective": objective,
        "expected_schema": json.loads(SCHEMA_HINT),
    }


def generate_tasks(matches: list[dict], cfg: dict, limit: Optional[int] = None,
                   resolver: Optional[EntityResolver] = None,
                   locale_resolver: Optional[CompetitionLocaleResolver] = None) -> list[dict]:
    """从 select_research_targets 选中的 match 列表生成任务。

    matches 每场一条；无队伍名的记录跳过；limit 截断。
    （选择已在 select_research_targets 完成——此处只构建任务。）
    """
    tasks = []
    for rec in matches:
        if not (rec.get("home_team") and rec.get("away_team")):
            continue
        # 2026-08-17 架构重构：联网选择已在 select_research_targets（星级驱动）
        # 完成——generate_tasks 只做任务构建（不再二次过滤/二次选择）
        tasks.append(build_task(rec, cfg, resolver=resolver,
                                locale_resolver=locale_resolver))
        if limit and len(tasks) >= limit:
            break
    return tasks



def save_tasks(tasks: list[dict], path: str | Path) -> dict:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    logger.info("搜索任务已生成: %s（%d 场）", p, len(tasks))
    return {"path": str(p), "count": len(tasks)}


def load_tasks(path: str | Path) -> list[dict]:
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks
