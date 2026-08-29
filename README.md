# football-skill-zcode

足球量化分析项目（分阶段实施，每阶段 pytest 全绿 + 真实数据冒烟通过后进入下一阶段）。

总设计见 [架构.md](架构.md)：线上（采集 → 质量判断 → 三引擎分析 → Value → 情报 → 决策 → HTML）
与离线（训练 → 回测 → 验证 → Model Registry）两条链路，由总控 skill（阶段 9）调度。

## 阶段一览

| 阶段 | 目录 | 职责 | 状态 |
|---|---|---|---|
| 1 爬虫 | `stage1_crawler/` | titan007 数据抓取（比赛/欧赔/亚盘/大小球/分析页）→ `data/football.db` | ✅ |
| 2 质量判断 | `stage2_quality/` | 10 项检查 → PASS/CONDITIONAL/FAIL（jsonl） | ✅ |
| 3 离线模型 | `stage3_model/` | Data Prep → Elo + Poisson → Backtest → Validation → Model Registry | ✅ |
| 4 核心分析引擎 | `stage4_engine/` | Context / Model / Market 三引擎完全隔离 → analysis.jsonl | ✅ |
| 5 Value Engine | `stage5_value/` | P_model vs 真实 quote → edge/EV（绑定 price+bookmaker+timestamp+line） | 待建 |
| 6 Web Research | `stage6_research/` | LLM 只抽事实证据（防 confirmation bias）+ SKILL.md 联网搜索 + 结构化回填（来源级别本地判定，LLM 不改概率） | ✅ |
| 7 Decision/Risk | `stage7_decision/` | CANDIDATE / WAIT / SKIP + Immutable Forward Ledger（哈希链 append-only，决策规则见 stage5 README 草案） | ✅ |
| 8 HTML 渲染 | `stage8_render/` | 无业务逻辑静态页面（index + 每场详情页，离线可打开） | ✅ |
| 9 总控 skill | `skill/` | SKILL.md + master.py：检查 Model Registry 六问 → 决定离线/线上 → 调度全链路 | ✅ |

## 数据流

```
历史数据库/(CSV) ──→ data/training.db ──→ models/(Elo/Poisson) ──→ Model Registry
       ▲                                                        │
       │                                                        ▼
data/football.db(临时库) ──→ 阶段2 quality.jsonl ──→ 阶段4 analysis.jsonl ──→ 阶段5+
```

## 测试

```bash
python -m pytest -q   # 全量（stage1-8 + skill，261 项）
```

## 常用命令

```bash
python skill/master.py --all --dry-run       # 预览全链路调度序列
python skill/master.py --all                 # 一键：check → (offline?) → online
python skill/master.py --check               # 只检查离线链路六问
python skill/master.py --online --crawl      # 线上链路（先爬取刷新数据）
python skill/master.py --ingest-research output/research_results.jsonl   # 阶段 6 搜索回填
python stage1_crawler/main.py --all          # 单独爬取
python stage2_quality/main.py                # 单独质量判断
python stage3_model/main.py --pipeline       # 单独离线模型一键
python stage4_engine/main.py --analysis      # 单独三引擎分析
```

## 2026-08-13 深度审查修复记录（对照外部审查报告）

外部审查（ChatGPT `0813审核.md`）18 项中确认属实并已修复 15 项：

| # | 问题 | 修复 |
|---|------|------|
| 1 | 训练直接覆盖 production，验证失败也覆盖（immutable 破坏） | pipeline 训练前备份，验证失败回滚/删除；champion 绑定 Elo/Poisson 文件 sha256；`--online` 启动校验产物 hash |
| 2 | backtest 窗口为全局 season 字符串集合，跨联赛串窗 | 窗口改为 `(competition_id, season)` 组合键 |
| 3 | draw_base 把未来 holdout 赛季读入（未来泄漏） | 改为时间约束：只用窗口开始前的比赛 |
| 4 | AH/OU 去水概率方向写反（返回客队/小球概率） | 修正为 `q_h/(q_h+q_a)`、`q_o/(q_o+q_u)`（4 处） |
| 5 | AH/OU edge 用含 push 的二元概率对比市场二元概率（口径不可比） | edge 改用条件公平概率 `p_win/(p_win+p_lose)`；p_model 展示保留原值 |
| 6 | reference market 不同盘口线混平均 | 按 line 分组统计同线公司 |
| 7 | `--online` 绕过 Model Registry check | 强制六问检查，未就绪拒绝上线 |
| 8 | champion_validated 不参与 recommendation | 验证未通过 → `run_offline_first` |
| 9 | 阶段失败后仍回捡旧产物 | fail-fast：失败阶段 output=None，下游全部 skipped |
| 10 | 历史修订（老赛季重抓）增量游标发现不了 | prep 计算 dataset_version（赛季指纹聚合 hash），变化触发全量重训 |
| 11 | 不可训赛季旧数据残留训练库 | 无数据/不可训时仍删除该赛季旧行 |
| 12 | Poisson probs() 固定 max_goals=6 截断，高 λ 失真 | 截断跟随动态 support（`len(matrix)-1`） |
| 14 | 单边队伍 ID 未知仍施主场优势 | 任一方 unknown → is_neutral（关闭主场优势） |
| 15 | validation 训练集含跨联赛"未来"比赛 | 全局时间约束：训练数据不得晚于最早验证比赛 |
| 17 | has_intel 门槛弱（来源不可识别也算情报） | 至少一条事实来源可识别（source_level != unknown） |

未修复（结构性/数据源限制，已在设计中预留）：#13 中立场信息数据源无字段、
#16 research lineage（ingest 未绑定 analysis 版本）、#18 freshness 语义
（created_at 为抓取时间）、以及 #15 的完整滚动 walk-forward（V1 为固定 holdout）。

验证：261 项测试全绿（新增 22 项回归），54 项产物检查通过，
真实数据 AH ref 与同线 no-vig 均值 83/83 一致。

## 2026-08-13 二次深度审查：决策语义修正（候选 0 问题）

用户反馈：修复后候选场次为 0，且"关键伤情未确认"不应作为等待原因。深度审查后修正：

1. **关键伤情/阵容风险不再 WAIT**（`key_risk_unconfirmed` 规则移除）：
   伤情确认靠搜索不靠等待，WAIT 只保留"时间可解"的问题（报价过期、首发即将公布）。
   风险信息改经 `key_risks` 标记进入决策记录，渲染显示"关键风险"徽标 + 明细。
2. **情报缺口不再默认阻塞**（`require_research` 默认改 False）：
   research 缺失/空情报 → 标记 `research_gap`（渲染"情报缺失"徽标），决策照常；
   config.json 同步改为 false；需要严格闭环时可设回 True。
3. 决策记录新增 `research_gap` / `key_risks` 字段（渲染提示 + 策略验证 feature）。
4. 验证：候选从 0 恢复到 2914（18.2%，同轮数据对比），
   research_missing / key_risk_unconfirmed 从 WAIT 原因中完全消失，
   剩余 WAIT 仅为 lineup_imminent（2 条）。

> **注意**：报价时间戳距今超过 `stale_quote_minutes`（60 分钟）仍会 WAIT——
> 这是"价格可能已变"的保守策略。运行 `--online --crawl` 刷新临时库后
> 候选才会正常出现；长时间未爬取时全量 stale 属预期行为。

## 2026-08-14 P0 审查修复：编排链路 Bug（3 项）

1. **阶段 6 阶段名/产物映射不一致**：总控阶段名 `research_tasks` 未登记
   到 `_OUTPUT_GLOBS`（登记的是旧名 `research`）→ 任务生成后总控认不出产物，
   decision/render 照常自动继续。修复：映射修正 + **任务生成后自动暂停**——
   未回填 research 时 decision/render 标记 skipped 不执行。
2. **各 Stage 自行找 latest 会串 run**：引入 **run manifest**
   （`output/<ts>_research/run_manifest.json`），research_tasks 生成时记录本次
   run 的 analysis/value/research_tasks 精确路径；回填绑定同 run 任务清单、
   输出到同目录并更新 manifest；`--from-stage decision/render` 断点恢复从
   manifest 读取路径（A/A/A 而非 B/B/A）；manifest 缺上游产物时拒绝并提示补跑。
3. **Stage 6 CLI 参数冲突**：`--tasks`（boolean）被文档当 path 用。拆分：
   `--tasks` 保持 boolean（生成任务），新增 `--tasks-input <path>`（回填指定
   任务清单，精确路径防串 run）。

验收：暂停（decision/render skipped）、dry-run 完整序列、回填绑定（--tasks-input
+ --output-dir 同 run）、断点恢复（--from-stage decision 用 manifest 路径）、
--tasks/--tasks-input 分离，全部测试覆盖；真实链路验证 暂停→回填→恢复 全流程。

## 2026-08-14 P0 模型修复：中立场 Poisson（2 项）

4. **中立场预测错误保留主场优势**：Poisson λ 原逻辑不知道比赛是否中立，
   mixed 模型对"名义主队"系统性偏置。修复：`is_neutral` 从比赛数据完整
   传递（ModelEngine → lambdas/probs → backtest/validate）；中立场双方
   使用同一 **overall scoring baseline**（取消 venue 差异，非交换主客场）。
5. **中立场历史污染 venue baseline**：原训练把所有比赛（含中立场）的
   home/away 进球累计进主客场均值——中立场"主/客"只是数据标签。修复：
   CompState 拆三套累计（非中立 home / 非中立 away / 全部 overall）；
   训练时中立比赛只更新 overall；预测时 venue 缺失（全中立赛事）fallback
   overall，不人为制造主场优势。

真实数据：8433 场中立场（欧协联 428、世界杯 153 等）不再污染基线；
欧协联 venue baseline home=1.681/away=1.075 仅来自 1645 场非中立比赛，
中立预测名义主队胜率 0.450 → 0.293（正确反映实力）。模型已全量重训
（493548 场）；champion 旧 hash 失效属预期——需 `--offline` 重新
backtest/validate 注册新 champion 后 `--online` 才放行（防串机制生效）。

## 2026-08-14 P0 模型治理：旧模型文件不可直接继续使用（#6）

Poisson 持久化增加 **schema_version**（v2 = 中立场三套 baseline）：
- 旧模型文件（无 schema_version / v1，venue home/away 已被中立场污染）
  加载时**不重建数据**（污染不可逆推——历史场次哪些是中立已不可知），
  标记 `requires_full_retrain`：训练侧强制全量重训；重训前 lambdas/probs
  拒绝预测（返回 None）。
- `--online` artifact 校验新增旧 schema 拦截：Poisson 文件版本 < 2 时
  即使 champion hash 匹配也拒绝上线（防"验证过但已污染"的模型继续使用）。
- 验证：旧文件加载 → requires_full_retrain → 无 --force 自动全量重训
  （493548 场），新文件 schema_version=2。

## 2026-08-14 P0 Elo 修复（3 项）

7. **expected() 客队方向返回错对象概率**：`expected(rating, opp, is_home=False)`
   原实现交换主客后实际返回主队（对手）概率。修复：**API contract 恒返回
   第一个 rating 参数所属球队的 expected score**（主队给自己加 adv、客队给
   对手加 adv、中立都不加）；update/predict 改用客队视角调用。对称性测试：
   P(主队视角) + P(客队视角) = 1（普通场与中立场）。
8. **draw_base 增量更新被冻结**：原用 `draw_base is None` 判断"是否继续学习"，
   首次训练后变数值 → 被误判为固定参数。修复：**数值与状态分离**——
   `draw_fixed`（配置固定/数据学习）+ `draw_count` 持久化；学习模式下
   新增平局持续滚动更新 draw_base。
9. **旧 Elo 模型必须 full retrain**：Elo 持久化加 schema_version v2
   （draw_count/draw_fixed）；旧文件（无此状态）→ `requires_full_retrain`
   （训练状态不可靠，不静默迁移）→ offline 自动全量重训；`--online`
   artifact 校验新增 Elo 旧 schema 拦截。

验证：286 测试全绿（新增 7 项：对称性×2、客队视角正确、draw 增量学习/
配置固定、旧 schema full retrain、v2 往返）；真实数据重训 493548 场，
draw_base 学习值 0.2406（118731/493548），真实 rating 对称性 200/200。

## 2026-08-14 P1 数据版本检测：内容 hash 指纹（#10）

`_season_fingerprint` 从 (mtime, size) 改为 **matches.csv + metadata.json 的
内容 SHA-256**：同长度比分修正（2-1 → 1-2）、复制/还原等 mtime/size 检测
不到的变更现在都能被发现（验收测试覆盖）；内容未变时指纹稳定
（复制/还原不误判）。dataset_version（赛季指纹聚合）随之升级，模型侧
自动触发一次全量重训级联。全量扫描 3703 赛季约 6 秒（单目录 1.6ms）。

## 2026-08-14 P0/P1 修复：Stage 7 时间与路径（3 项）

11. **无时区时间按 runner 本地时区解释**：crawler 的 kickoff/quote
    timestamp 无时区但属于站点时区。新增 `site_timezone` 配置
    （默认 Asia/Shanghai），rules 的"现在"一律按站点时区取值
    （ZoneInfo 不可用时回退固定 UTC+8，绝不落入 OS 时区）——
    UTC server / Docker 部署不再漂移。
12. **已开赛比赛被误判 WAIT**：原逻辑把负的距开赛分钟也当
    `< kickoff_wait_minutes` → 已开赛比赛被 lineup_imminent 卡死。
    修复：kickoff <= now → **SKIP(kickoff_passed)**（先于所有 WAIT
    判定）；WAIT 条件改为 `0 < 距开赛 < 阈值`。
13. **training_db_path 未 resolve**：统一相对 PROJECT_ROOT 解析
    （football_db_path/output_root/training_db_path），非项目根启动
    不再静默退化到关键词杯赛判断。

长期方案：Stage 1 输出 ISO8601 timezone-aware timestamp（更干净，
届时 site_timezone 仅作兼容层）。

## 2026-08-14 P1 修复：多 Selection 原因污染主 Verdict（#14）

同一场比赛的 1X2/AH/OU 各有独立判定；旧聚合把全部 selection 的 reasons
union 后挂在比赛主判定上（如"CANDIDATE + EV不足 + 模型市场冲突"自相矛盾，
首页高风险统计虚高）。修复：
- `reasons` 只含**最终 verdict 对应 selection** 的原因（CANDIDATE > WAIT >
  SKIP > NONE 优先级不变）；
- `all_reasons` 保留全部（详情页"其他方向的判定原因（调试）"折叠区展示，
  首页统计与主卡片不用）；
- 真实产物验证：55 场 CANDIDATE/WAIT 场次曾被其他 selection 的 SKIP 原因
  污染（如 WAIT 挂 ev_extreme），修复后主判定只显示自身原因。

## 2026-08-14 P1 修复：SKIP 比赛不得显示"当前盘口推荐"（#15）

严格区分三个概念：模型预测 / 盘口倾向 / 最终可执行信号：
- 非 CANDIDATE 页面（SKIP/WAIT/NONE）：区块标题改为
  **"模型盘口倾向（非执行信号）"**，附说明"未经 Stage 7 决策放行，
  不得据此计算 ROI"；
- 仅 Stage 7 final decision = CANDIDATE 时显示**"执行候选（Stage 7
  判定通过）"**；
- 数据侧 `recommendations()` 每条带 `executable` 标志（True 仅当
  CANDIDATE），供策略 ROI 计算方区分信号来源。
