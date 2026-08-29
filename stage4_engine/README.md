# 阶段 4：核心分析引擎（Context / Model / Market 三引擎完全隔离）

对应架构.md 步骤三。输入：阶段 2 质量通过的比赛（quality.jsonl）+ 阶段 3 champion 模型 + football.db 赔率。输出：每场比赛的三引擎完整分析结果（analysis.jsonl），传给阶段 5 Value Engine。

## 架构隔离（硬约束）

| 引擎 | 只做 | 数据源（只读） | 文件 |
|---|---|---|---|
| Context Engine | 联赛基线、主场优势、攻防强度、风格向量 | training.db（赛果） | context_engine.py |
| Model Engine | λ、比分矩阵、1X2/OU/BTTS/AH settlement | 模型文件（**永不读赔率**） | model_engine.py |
| Market Engine | 六组市场特征 | football.db（赔率，**永不改 P_model**） | market_engine.py |

三引擎模块**互不 import**（有 pytest 隔离测试把关）；pipeline.py 统一编排。

## 运行

```bash
python stage4_engine/main.py --analysis                        # 读最近一次质量结果（passable 场次）
python stage4_engine/main.py --analysis --quality output/<ts>/quality.jsonl
python stage4_engine/main.py --analysis --skip-quality         # 跳过质量过滤（调试全部比赛）
python stage4_engine/main.py --analysis --limit 20             # 只分析前 N 场
```

## 输出（output/<ts>_analysis/）

- `analysis.jsonl`：每场一行，含 match 信息、quality 摘要、team_ids（来源 analysis/name）、
  `context` / `model` / `market` 三引擎结果、`sources`（模型/权重标识）
- `summary.json`：场次、各引擎覆盖率（context_league / model_p_1x2 / market_current / team_ids）、
  按联赛分布、模型来源分布

## 各引擎要点

### Context Engine
- 联赛基线：场均进球（主/客）、主胜/平/客胜率、over2.5 率（`min_baseline_matches=20` 场以下 → None）
- `home_advantage_pp` = 主胜率 − 客胜率
- 风格向量（数据化，无人工标签）：{attack, defence, form, home_bias, goal_volume, draw_tendency} × 主客两队
- **无泄漏**：所有统计只含该场 time 之前的比赛

### Model Engine
- 加载 champion 的 weight_elo/weight_poisson（无 champion → 默认 0.5）
- `p_1x2` = w_elo×P_elo + w_poisson×P_poisson（归一化）；Elo 缺失 → poisson_only，反之 elo_only
- `score_matrix` 7×7（0-6 截断）→ `ou`（1.5/2.5/3.5 线）、`btts`、`ah_settlement`（11 个常见盘口）
- **AH 结算语义**：赢=全赢、走水=本金全退（push 计 1.0）、输=全输；0.25 刻度盘按两半拆分
  （如让平半 = 一半平手 + 一半半球）。净胜球 d vs 盘口 line（正=主让）

### Market Engine（六组特征）
- **current_market**：P_market（去水共识）、overround、consensus、dispersion、n_companies
- **movement_1x2**：home/draw/away_probability_delta_pp（初盘→即时）
- **asian_handicap**：open/current_line（众数）、line_delta、水位变化
- **overdown**：open/current_total、total_delta、大/小球水位变化
- **movement_structure**（快照轨迹）：velocity_pph、acceleration、reversal_count、volatility
  （1X2 概率 + 亚盘/大小球盘口与水位共 5 条轨迹）
- **cross_market**：alignment_1x2_ah / 1x2_ou / ah_ou（pp）、bookmaker_divergence
- 缺数据组 → `{"unavailable": true, "reason": ...}`，不抛错
- **口径**：odds_1x2 与 odds_1x2_change 的概率均为**百分比**（48.8 = 48.8%）；
  引擎去水自算（P_market）、轨迹统一转小数后再算 velocity（pp/小时）；
  快照轨迹按 event_time 聚合取均值（多公司混合序列，避免公司差异污染 reversal/volatility）

## 队伍 ID 映射（pipeline）

football.db 无队伍 ID：先查 `analysis` 表 home_team_id/away_team_id（titan007 球队 ID，与训练库同源）→
缺失时按队伍名匹配 training.teams.names（内存索引）→ 仍缺失 = None（模型用默认 1500/默认强度）。

## 测试

```bash
python -m pytest stage4_engine/tests -v
```

32 个用例：context 基线/无泄漏/风格向量、model AH 结算手工验证（-0.5/-0.25/0/+0.25 边界）/
混合概率/未知队伍、market 六组特征数值/口径/缺数据、pipeline 端到端/ID 映射/limit/空输出、
**架构隔离**（Model Engine 源码无赔率引用、三引擎 import 图互不引用）。
全部 139 个用例（阶段 2/3/4）全绿为阶段验收标准。

## 已知限制

- 当前真实库数据过期（阶段 2 全 FAIL）→ 正式路径输出空；`--skip-quality` 可验证引擎全链路
- Model Engine 的 λ 完全来自 Poisson（Elo 只贡献 1X2 概率），未做 λ×Elo 修正
- 杯赛队伍若不在任何联赛模型中 → Poisson 返回默认强度（league 无数据）
- cross_market 的 1X2↔OU alignment 为纯数值特征（P_home − P_over），无强因果，仅作数据化输入
- 轨迹 volatility 为水平值标准差（单调趋势会抬高），非一阶差分口径——V1 语义"离散程度"
- 亚盘/大小球轨迹的 velocity 键名含 pph 但实际单位为"盘口值/小时"（scale=1），
  仅 1X2 概率轨迹为 pp/小时；消费方按数值特征使用即可
- AH/OU 当前盘共识用众数（平票时取首个出现公司），line_delta 为 init/live 两个公司集合
  的众数之差——公司集合不一致时 delta 含"集合变化"成分（V1 接受）
- MarketEngine 实例持有最近一场的 rows（run 内串行使用，非线程安全/不可重入）
