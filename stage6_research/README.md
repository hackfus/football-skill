# 阶段 6：Web Research 情报系统（skill + 结构化回填）

对应架构.md 步骤五。核心规则（架构原文）：
- **搜索请求不告诉 LLM 模型判断**（防 confirmation bias）
- **LLM 只负责找到证据**；本地决定来源级别；系统判断来源是否合法；**LLM 不能改概率**
- 联网情报**结构化回填**，传入阶段 7

按用户确认方式实现：**阶段 6 = skill（SKILL.md，调用 Trae 联网搜索）+ 任务生成 + 结构化回填管道**，不直接集成 LLM API。

## 工作流

```
1. python stage6_research/main.py --tasks
   → output/<ts>_research/research_tasks.jsonl（每场一个任务：比赛标识 + 客观问题 + 期望 schema）
2. agent 加载 SKILL.md → 对每个任务联网搜索（WebSearch/WebFetch）→ 按 schema 填写 JSON
3. python stage6_research/main.py --ingest --input <agent 结果文件>
   → 校验（拒绝概率字段）→ 来源级别标注（本地规则）→ output/<ts>_research/research.jsonl
```

## 防 confirmation bias（三层保证）

1. **数据流隔离**：`--tasks` 只读 analysis.jsonl 的标识字段（match_id/队伍/联赛/开赛），
   代码不读取 model/market；任务 JSON 序列化后不含任何模型概率/EV/市场信息（有测试断言）
2. **SKILL.md 硬性规则**：只报告可验证事实与来源；不预测比分、不给建议、不评价盘口；
   不确定信息放 uncertainties；无可靠信息时如实声明"未获取到可靠情报"
3. **LLM 不能改概率（代码级）**：ingest 校验拒绝任何 p_*/probability/ev/edge/odds 字段；
   notes 中夹带概率/EV 表述同样拒绝

## 结构化 schema（agent 按此填写）

```json
{
  "facts": [
    {
      "claim": "可验证的事实",
      "intent": "injury|suspension|lineup|rotation|press_conference|schedule|motivation|other",
      "source": "来源名称或URL",
      "source_type": "official|media|social|unknown",
      "published_at": "ISO8601 时间戳（该情报的发布/发生时间；未知则填 null，不要用搜索时间冒充）"
    }
  ],
  "uncertainties": ["未能确认的信息"],
  "risks": [{"type": "injury|lineup|motivation|weather|coach|other", "detail": "描述"}],
  "notes": "其他说明"
}
```

> **published_at 语义（2026-08-16）**：published_at = 情报何时发布/发生；
> searched_at = 什么时间搜到。两者不等价——对 injury/suspension/lineup/
> rotation/press_conference 等强时效情报，无可靠 published_at → 标
> UNKNOWN_FRESHNESS（不算 fresh），绝不因"今天刚搜索"判 fresh。

## 联网范围（2026-08-16）

- `research_scope = priority_only`（正式默认）：只有 Priority 白名单联赛
  产生联网任务；普通赛事不联网
- Priority 判定：`competition_id` 精确匹配优先，其次规范化 name/alias
  **精确匹配**（禁止 substring——"日职" 不命中日职乙/日职丙，"西甲" 不命中墨西甲）
- `research_league_exclude` 为黑名单子串（友谊赛等命名变体多，刻意宽松）
- Competition Locale 只用于搜索本地化（语言/区域/关键词），**绝不**用于
  判定是否联网或 research budget（budget 由 `is_research_priority` 决定）

## 来源级别（本地判定，不依赖 LLM 自评）

| source_level | 判定规则 | verified |
|---|---|---|
| official | 组织/俱乐部官网、UEFA/FIFA、联赛官网、`official`/`官网` 等关键词 | 与 LLM 声称一致（或 LLM 声称 unknown）→ True |
| media | BBC/Sky/ESPN/Goal/Transfermarkt/WhoScored/虎扑/懂球帝/直播吧… | 同上 |
| social | Twitter/X/Facebook/Instagram/微博 | 同上 |
| unknown | 其他/空来源 | False（unverified） |

## 输出（research.jsonl）

每场一条：match 标识（从任务回填）+ `facts[]`（含 source_level/verified）+
`uncertainties` + `risks[]`（类型化）+ `has_key_risks`（injury/lineup 风险标记）+
`notes` + `searched_at`。**无任何概率字段**——阶段 7 只消费事实与风险，不做概率修改。

## 测试与验证

```bash
python -m pytest stage6_research/tests -v      # 24 个用例
python tools/verify_artifacts.py                # 产物验证（42 项，含 stage6 字段/来源/风险校验）
```

用例覆盖：任务不含模型信息（序列化断言）、schema 校验（概率字段拒绝/类型白名单/必填）、
来源级别判定（官方/媒体/社媒/未知/空来源）、ingest 端到端（含坏行容错、match_id 缺失拒绝、
任务对齐回填）。

## 冒烟结果

- `--tasks`：161 场任务生成，序列化后无任何模型/市场信息
- `--ingest`：3 行样例（官方/媒体/社媒来源 + 1 行含非法 p_1x2 字段）→ 2 场回填、
  1 行被拒；事实来源级别全部本地识别正确（official/media/social），关键风险（injury）标记正常

## 说明

- 真实联网搜索由用户在 Trae 执行（agent 加载 SKILL.md 后按流程操作），代码不直接调外部 API
- 结果文件建议放在 `output/research_results.jsonl`，`--ingest` 可多次重跑（幂等）

### Predecision whitelist（2026-08-15）

Research 任务不再对全部 Quality PASS 比赛生成，只来自**经过 Value + static
eligibility 后仍可能成为最终 CANDIDATE 的比赛**：

- `--tasks` 读最新 value.jsonl + analysis.jsonl → `build_whitelist()` 复用
  Stage 7 静态规则（`rules.precheck`，单一来源，min_ev 等阈值来自
  project_config / stage7 默认配置）→ 每场比赛一个任务（去重）
- 同一比赛多个 contract 只生成一个比赛级任务；task 仍只含标识字段
  （match_id/队伍/联赛/开赛时间），**不含任何 EV/概率/方向/报价信息**
- 输出 `research_whitelist.json` 统计：whitelist_matches / candidates_eligible /
  filtered_total / filtered_by_reason

真实数据对比：619 场 → 297 场搜索任务（-52%）。

### Research 状态

research.jsonl 每条记录带 `status`：COMPLETE（有可用情报）/ INSUFFICIENT
（已搜但无可用情报）/ FAILED（回填校验失败，搜索失败 ≠ 球队负面）。
决策层（Stage 7）根据任务清单推导 PENDING / NOT_REQUIRED，并按
`research_max_age_hours` 判定 STALE。
