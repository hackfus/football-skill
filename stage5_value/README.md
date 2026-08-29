# 阶段 5：Value Engine（P_model vs 真实 quote → EV）

对应架构.md 步骤四。核心规则（架构原文）：
- **不比较 P_market 和自己**：EV = P_model 与**真实 quote** 对比产生
- P_market（去水共识）只作 benchmark / market state（edge 信息字段）
- **Value 必须绑定 price + bookmaker + timestamp + line**
- **Reference Market 和 Executable Quote 必须显式区分**

## 运行

```bash
python stage5_value/main.py --value                        # 读最近一次 analysis.jsonl（阶段 4）
python stage5_value/main.py --value --analysis output/<ts>_analysis/analysis.jsonl
python stage5_value/main.py --value --min-ev 0.02          # 只输出 EV > 2% 的候选
python stage5_value/main.py --value --limit 20
```

## 输入与 EV 公式

| 数据 | 来源 |
|---|---|
| P_model | 阶段 4 analysis.jsonl（`model.p_1x2` 混合概率 + `model.score_matrix` 7×7） |
| P_market（reference） | analysis.jsonl 的 `market.current_market.p_market`（去水共识）+ 水位隐含概率 |
| executable quote | football.db 即时数据：odds_1x2（live 三向）、odds_asian_current（盘口+水位，未封盘）、odds_overdown_current（线+水位，未封盘） |

```
1X2 : EV = P_model[selection] × odds − 1
亚盘: EV(主) = P_win(line) × home_water − P_lose(line)     （走水退本）
      EV(客) = P_lose(line) × away_water − P_win(line)
大小球: EV(大) = P_over(line) × over_water − P_under(line) （无走水）
        EV(小) = P_under(line) × under_water − P_over(line)
edge_pp = (P_model − P_market_reference) × 100             （仅信息字段，不参与 EV）
```

任意盘口线（如 0.75/1.25）用 score_matrix 重算（复用 stage4 纯函数 `ah_settlement`/`ou_probability`）。

## 输出（output/<ts>_value/）

- `value.jsonl`：每条 = 一个候选（EV > min_ev，默认 0）：
  match 信息 + `market_type`(1x2/ah/ou) + `selection` + `line` + `p_model` +
  `edge_pp` + `reference_market`{p_market, overround} + `executable_quote`
  {bookmaker, odds/water, timestamp, line} + `ev`（AH 候选含 `p_push`，OU 含另一方向概率）
- `summary.json`：候选总数、按市场类型/方向/联赛分布、EV 分桶（>5%/>2%/>0）、有候选场次数

## 重要事实与已知限制

1. **市场正抽水（overround>1）时，三向概率和为 1 的模型对完整报价必有一个方向 EV>0**
   （Σp=1 > Σ1/odds）——EV>0 候选天然大量存在，**min_ev 阈值与阶段 7 决策是必要的**
2. **模型与市场可能严重背离**（实测最高 edge +48.5pp、EV 7.4）：
   根源是 V1 模型信息量不足（如客队训练库 0 场历史 → 默认强度，而市场知道客队实力）。
   这是模型局限，不是 EV 计算错误——EV 是诚实的数值。架构已设计应对：
   阶段 6 Web Research 补充信息、阶段 7 以"重大情报冲突 → SKIP"拦截
3. 实测系统性偏差检查：home/draw/away 三方向 over/under 均衡，无单方向系统偏置
4. EV 只对 football.db 当前抓取窗口有效（quote 带 created_at），过期判定留给阶段 7

## 深度审查结论（2026-08-11）

对 161 场真实产物做了三层分析（校准/分层/机制），结论如下：

**EV 计算正确，但大量正向 EV 候选不可信——它们是"模型信息不足"产生的假信号，不是市场错误定价。**

1. **计算层（正确）**：37 项产物交叉验证全过（14,947 条候选 EV 逐条重算一致、
   p_model 与 analysis 逐条一致、归一化/走水/0.25 刻度全部正确）
2. **信号层（不可信）**：backtest 校准检验显示模型概率 ≈ 历史频率（预测 0.6-0.7 →
   实际 0.60、0.7-0.8 → 0.73）——但校准良好只证明"模型概率与历史结果自洽"，
   **不证明模型比市场准**。市场（155 家公司共识）是极强基准，信息更少的 V1 模型
   没有理由在背离处系统性优于市场
3. **背离机制（三证据）**：
   - 高 EV 集中指向**杯赛**（欧冠/苏挑杯/亚冠/南美杯等）：杯赛 57 场 median 背离 13pp
     （42% 场次 >15pp）；联赛 104 场 median 10pp（26% >15pp）
   - 杯赛建模失真：队伍 attack/defence 来自"杯赛资格赛弱旅混战"样本，相对化后失真
     （欧冠场次模型给客队 47.7% vs 市场 33.9%）
   - 模型系统性信息缺失：无近期状态（主队近 5 场 0 分模型仍给 30%）、无阵容/伤停、
     无历史队伍用默认强度
4. **定性结论**：大部分正向 EV = "模型不知道市场知道的事"。这不是代码 bug，
   是架构预期的张力（Value Engine 如实计算，阶段 7 负责拦截）。V1 模型的真实价值
   发现能力有限（回测 logloss 仅比 baseline 好 2.7%），真实价值需模型升级
   （近期状态、阵容特征、市场学习）——后续迭代方向

## 阶段 7 决策规则草案（已确认，阶段 7 实现时采用）

以下规则在阶段 7（Decision/Risk）实现时生效，用于拦截 V1 模型的假信号：

| 规则 | 判定 | 理由 |
|---|---|---|
| `edge_pp > 20`（模型 vs 市场去水概率背离超 20pp） | **SKIP**（重大冲突） | 模型信息量远小于市场时，背离大概率是模型错误；V1 下大部分"正向 EV"会被正确拦截 |
| `edge_pp > 10` 且模型方队伍无历史（n_games=0） | **SKIP** | 无历史队伍的默认强度不可信 |
| `min_ev < 0.05` 的候选 | 默认不进入 CANDIDATE | 过滤市场抽水造成的微小正 EV 噪音 |
| 杯赛候选 | 附加 `edge_pp > 10` 即 SKIP | 杯赛建模失真（资格赛弱旅样本），阈值收紧 |
| EV>0 但报价 timestamp 超过抓取窗口（过期） | **WAIT/SKIP** | 报价有效性只限当前窗口 |

## 测试与验证

```bash
python -m pytest stage5_value/tests -v          # 13 个用例
python tools/verify_artifacts.py                 # 产物重算验证（37 项，含 stage5 EV 逐条重算）
```

用例覆盖：1X2/AH/OU EV 手工值、走水不进 EV、0.25 刻度线重算、min_ev 过滤、
reference/executable 字段分离、无报价 → 无候选、限流、模型概率只来自 analysis（不查模型文件）。

## 架构隔离

- 阶段 5 不读模型文件、不重新计算模型概率（消费 analysis.jsonl 冻结快照）
- 不修改任何赔率数据；EV 计算独立于阶段 1-4 代码（仅复用 stage4 两个纯函数）

## Contract 聚合与 Top-K 报价（2026-08-15）

candidate explosion 修复：同一投注合同在多家 bookmaker 的重复报价不再各自
成为完整候选。

- **合同唯一键** `(match_id, market_type, selection, line)`：
  1x2 的 line=None；AH 保留原始让球值（quarter-line 与正负方向严格区分）；
  OU 保留原始总进球线（2.5 ≠ 2.75）。不同 line/selection/market 绝不合并。
- **每合同保留 Top K（默认 3）可执行报价**：best 进 `executable_quote`，
  其余进 `fallback_quotes`；Stage 7 决策时按序复核轮换（best 消失/漂移 →
  fallback）。排序：EV 降序 → 报价时间新者优先 → company_id 字典序。
- **报价携带稳定 `company_id`**（football.db 三张 odds 表均有该列），
  Stage 7 复核优先 company_id 匹配，company_name 仅作回退。
- **EV eligibility 与 Stage 7 同源**：`min_ev` 来自项目根
  `project_config.py` 的 `DECISION_MIN_EV`（=0.05），Stage 5 不再制造
  Stage 7 必然淘汰的低 EV 候选。两阶段 config 禁止各自硬编码。
- **summary 新增统计**：`raw_quote_candidates`（= filtered_invalid +
  filtered_low_ev + eligible_candidates）、`unique_contracts`、
  `quotes_after_top_k`、`filtered_low_ev`、`filtered_invalid`、
  `compression_ratio`（raw / quotes_after_top_k）。

真实运行对比（619 场）：候选 72,697 → 2,427（合同级）；合格报价
61,056 → Top-K 保留 5,959；compression_ratio ≈ 35。
