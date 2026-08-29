# 阶段 7：Decision / Risk（CANDIDATE / WAIT / SKIP + Immutable Forward Ledger）

对应架构.md 步骤六。第一版极简（架构原文）：只产生 CANDIDATE / WAIT / SKIP，
不做复杂 confidence gate；**Decision 产生后立即写入 Immutable Forward Ledger**。

## 运行

```bash
python stage7_decision/main.py --decide                          # 读最近 value/analysis/research
python stage7_decision/main.py --decide --value <path> --research <path> --analysis <path>
python stage7_decision/main.py --decide --limit 500              # 只判定前 N 条候选
python stage7_decision/main.py --decide --min-ev 0.1             # 覆盖阈值
python stage7_decision/main.py --verify-ledger --ledger <path>   # 哈希链完整性校验
```

## 决策规则（stage5 README 草案定稿，全部可配置）

优先级：SKIP > WAIT > CANDIDATE（顺序检查，命中即止）：

| 规则 | 判定 | 原因代码 | 默认阈值 |
|---|---|---|---|
| EV 不足 | SKIP | ev_insufficient | min_ev=0.05 |
| 历史不足队伍（场次 <10）且背离 >10 | SKIP（优先） | no_history | min_history_games=10 / no_history_edge_pp=10 |
| 模型-市场背离过大（abs） | SKIP | model_market_conflict | edge_skip_pp=10 |
| 杯赛（联赛名含 杯/冠/欧）且背离 >5 | SKIP | cup_distortion | cup_edge_pp=5 |
| 报价消失（决策时点重查 football.db） | SKIP | quote_gone | — |
| 报价漂移 >2% | SKIP | quote_changed | quote_tolerance=0.02 |
| 数据异常（quote 无效） | SKIP | data_error | — |
| 报价时间戳距今 >60 分钟（缺失同判） | WAIT | stale_quote | stale_quote_minutes=60 |
| 距开赛 <90 分钟（首发即将公布） | WAIT | lineup_imminent | kickoff_wait_minutes=90 |
| research 存在关键风险（injury/lineup） | CANDIDATE（标记 key_risks） | — | 伤情/阵容未确认是信息获取问题（靠搜索不靠等待），不阻塞；风险在记录与渲染中提示 |
| 以上全过 | **CANDIDATE** | — | — |

> 阈值收紧说明（2026-08-11 全链路运行后按证据调整）：edge_skip_pp 20→10、
> min_history_games 0→10（5-10 场历史的低级别联赛队伍样本噪声同样巨大）、
> cup_edge_pp 10→5（杯赛建模失真）。运行证据：旧阈值下 CANDIDATE 34.9%
> （59% edge 5-10pp，集中在苏挑杯/英南超/英北超等低级别赛事，EV p90 达 47%）。

- 无 research 情报 → 不拦截（标记 research_gap；require_research=True 时 WAIT）
- WAIT 原因可叠加

## Immutable Forward Ledger

- `output/<ts>_decision/ledger.jsonl`：**append-only**（代码只提供 append，无 update/delete API）
- 每行：seq、decision_id、match 信息、market_type/selection/line、decision、reasons、
  ev、edge_pp、p_model、**quote_snapshot**（price+bookmaker+timestamp+line 四要素绑定）、
  created_at、prev_hash、hash
- **哈希链**：`hash = sha256(prev_hash + canonical(行内容))`——篡改/删除任何历史行
  都会导致后续链断裂；`--verify-ledger` / 产物验证随时可校验
- `decision.jsonl` 同 ledger 内容（阶段 8 HTML 渲染消费）

### 性能与并发（Stage 7 优化 2026-08-15）

- **O(N) 写入**：初始化时只全文件扫描一次恢复 last_seq/last_hash；后续
  append / append_many 基于内存状态 O(1) 追加，不再逐条重扫文件
  （旧实现写 N 条 O(N²)，6 万条耗时数小时）
- **批量写**：`append_many(records)` 文件只打开一次、哈希链逐条连接、统一
  flush、整批一次 fsync；decide 流水线每 2000 条批量落盘
- **并发安全**：`<ledger>.lock`（filelock 文件锁）跨进程互斥，append 前锁内
  按文件尾部对齐，避免两个 writer 取得相同 seq 或哈希链分叉；同进程多线程
  由 threading.Lock 串行化。损坏 / 分叉 / 外部截断 → 抛 LedgerError 拒绝写入
- **verify 增强**：除 hash 链外，额外校验 seq 连续递增、duplicate seq、seq gap、
  JSON 损坏 / 截断 / 非法记录；`verify_report()` 返回具体原因与行号

## 输入

| 数据 | 来源 | 用途 |
|---|---|---|
| value.jsonl | 阶段 5 最新 | EV、edge_pp、selection、quote |
| analysis.jsonl | 阶段 4 最新 | context teams n_games（队伍历史） |
| research.jsonl | 阶段 6 最新 | has_key_risks / has_intel（标记 research_gap/key_risks，不阻塞；require_research=True 恢复闭环） |
| football.db | 爬虫 | 决策时点报价复核（消失/漂移 → SKIP） |

## 测试与验证

```bash
python -m pytest stage7_decision/tests -v      # 25 个用例
python tools/verify_artifacts.py                # 产物验证（48 项，含 ledger 链）
```

用例覆盖：10 条规则独立测试（边界值：edge 恰 20 不触发、n_games=0/10、杯赛名、报价时间、
kickoff 临近、风险类型）+ SKIP 优先于 WAIT、ledger append-only/哈希链/篡改检测（改行/删行）、
decide 端到端（报价消失/漂移/limit）。

## 冒烟结果（真实数据 14,947 条候选）

| 判定 | 数量 | 说明 |
|---|---|---|
| CANDIDATE | 0 | 当前 football.db 数据过期（报价 6+ 小时前）→ 全部被 stale_quote 拦截；符合 V1 预期 |
| WAIT | 7,237 | 全部 stale_quote（报价旧），部分叠加 lineup_imminent（566）/关键风险 |
| SKIP | 7,710 | cup_distortion 3,114 + model_market_conflict 2,197 + ev_insufficient 2,019 + no_history 380 等 |

**CANDIDATE=0 是诚实的正确结果**：V1 模型假信号被 SKIP 规则拦截、过期报价被 WAIT 拦截。
数据刷新（重新爬取 + 全链路重跑）后才会出现少量 CANDIDATE。

## 不做的事（V1 边界）

- 不做 BETTABLE（架构：策略验证后才允许）与投注额度/凯利（风控后续）
- 不做 HTML 渲染（阶段 8）
- 不改任何概率、不修改 value/analysis/research 产物

### Pipeline 优化（2026-08-15）

三段式决策流水线，消除逐候选 SQLite N+1：

1. **静态 precheck（0 次 SQL）**：`rules.precheck()` 按原规则顺序前置
   ev_insufficient / kickoff_passed / ev_extreme / no_history /
   model_market_conflict / cup_distortion——被淘汰候选**不再访问 quote DB**
   （data_error 依赖最终选中报价，留在 evaluate；动态规则
   quote_gone / quote_changed 及 WAIT 组亦留在 evaluate，语义不变）
2. **批量 quote 加载**：`QuoteIndex` 每市场类型一次
   `match_id IN (...)` 查询，内存索引 `(match_id, company_id)` 优先 +
   `(match_id, company_name)` 回退，语义与单条 `recheck_quote` 完全一致
3. **survivor 内存 pick + 全量 evaluate**

运行指标进 summary.metrics：`input_candidates` / `precheck_skipped` /
`quote_recheck_candidates` / `quote_queries` / `quote_rows_loaded` /
`final_skip|wait|candidate` / `elapsed_precheck|quote_load|final_decision`。

真实数据（2,427 候选）：precheck 淘汰 1,857（76.5%，零 SQL），
quote SQL 2,427 → 3（809x）；72,697 条历史候选同样仅 3 次批量 SQL。

### Research 业务闭环（2026-08-15）

Predecision → Research → Final Decision：

- **research 是最终决策必须环节**（`require_research: true` 默认）：
  - research COMPLETE（未过期）→ 进入最终 CANDIDATE 判断
  - PENDING / FAILED / INSUFFICIENT → WAIT(research_missing)
  - STALE（超过 `research_max_age_hours`=24h）→ WAIT(research_stale)
  - `require_research: false` 恢复旧行为（research 仅标记 research_gap）
- 状态按比赛（match_id）关联：同一比赛多个 contract 共享一份 research，
  **不重复联网调查**；旧 research.jsonl（无 status 字段）按 has_intel 兼容推导
- 任务来源是 Stage 6 的 predecision whitelist（research_tasks.jsonl）——
  whitelist 内无结果 → PENDING；无 whitelist 文件 → 保守 PENDING（安全方向）
- metrics 新增 `decision_waiting_for_research`；决策记录新增 `research_status`
