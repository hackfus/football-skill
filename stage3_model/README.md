# 阶段 3：离线模型（Elo + Poisson + Backtest + Validation + Model Registry）

对应架构.md 离线链路：
`Historical Data → Data Preparation → Elo Incremental + Poisson Refit → Backtest → Validation → Model Registry → Champion Model`

模型只消费比赛赛果，**不接触赔率**（防 Market Leakage）；
模型本体存文件（`stage3_model/models/`），注册表库存元数据（`data/model_registry.db`）。

## 运行

```bash
python stage3_model/main.py --prep                          # 数据准备（增量，只处理新赛季/变更）
python stage3_model/main.py --prep --force                  # 全量重建训练库
python stage3_model/main.py --prep --competitions 36,31    # 只处理指定联赛（快速冒烟）
python stage3_model/main.py --train-elo                     # Elo 增量训练（数据范围扩展时自动全量重训）
python stage3_model/main.py --train-elo --force             # 强制全量重训
python stage3_model/main.py --train-poisson [--force]       # Poisson 建模（--force = 3 个月 refit）
python stage3_model/main.py --backtest                      # 回测 + 权重搜索（默认 12 大联赛 × 最近 4 赛季）
python stage3_model/main.py --backtest --all                # 回测全量联赛
python stage3_model/main.py --validate                      # 前向验证（权重取最近回测 w*，可用 --weight-elo 覆盖）
python stage3_model/main.py --pipeline                      # 一键：prep→train→backtest→validate→registry
python stage3_model/main.py --status                        # registry 状态（总控 skill 检查项）
```

## 数据流与产物

| 环节 | 输入 | 输出 |
|---|---|---|
| Data Preparation | 历史数据库/（CSV，trainable 赛季 + 行级质量过滤） | `data/training.db`（matches_train/teams/prep_state，增量指纹） |
| Elo | training.db | `models/elo_ratings.json`（ratings + 场次 + trained_until） |
| Poisson | training.db | `models/poisson_models.json`（按联赛 λ + 滚动窗口） |
| Backtest | training.db | `output/<ts>_backtest/backtest.jsonl` + `backtest_summary.json`（含 w_elo 最优） |
| Validation | training.db | `output/<ts>_validation/validation.json`（含通过判定） |
| Registry | 以上 | `data/model_registry.db`（元数据 + champion） |

## 模型设计（V1 极简，遵循架构）

- **Elo**：全局单 ratings 空间（初始 1500、K=20、主队 +65），结果分 胜1/平0.5/负0；
  1X2 概率：`P_draw = draw_base × 2×min(E_home, E_away)`（势均力敌平局多），剩余按 E 比例分配。
  增量训练：只处理 trained_until 之后的比赛；模型记录 trained_db_count，
  训练库场次远超训练时（数据范围扩展）→ 自动全量重训。
- **Poisson**：按 competition 建模（联赛差异化）。
  `attack_i = 近10场场均进球/联赛场均`、`defense_i = 近10场场均失球/联赛场均`（下限 0.5 防退化）；
  `λ_home = league_avg_home × attack_home × defense_away`；λ 下限 0.2；
  独立双变量比分矩阵（0-6 截断）→ 1X2 / O/U 2.5 / BTTS。
  refit 周期 90 天（架构：每 3 个月重新采集训练），由总控 skill 判定。
- **Backtest**：无泄漏滚动模拟（每场只用当时已知信息），最近 N 个完整赛季（默认 4）为窗口；
  指标 accuracy / Brier / log loss；权重网格搜索 w_elo ∈ {0, 0.1, …, 1} 选 logloss 最优。
- **Validation**：每个联赛最新完整赛季 holdout（严格无泄漏），
  判定 = 混合模型 logloss < baseline（训练集 1X2 频率）。
- **Registry**：models 表（draft/valid/champion/superseded），champion 唯一约束；
  `get_status()` 输出总控 skill 六问：有无 VALID 模型、trained_until、新增完赛数据、
  Elo 增量时机、Poisson refit 是否到期、champion 验证状态。

## 编码约定（重要）

- **result 编码：0=主胜 1=平 2=客胜**（与概率数组 (p_home, p_draw, p_away) 索引一致）
- 时间统一北京时间字符串 `YYYY-MM-DD HH:MM`（可字符串排序）
- 队伍以数字 ID 为主键（跨赛事统一、跨赛季稳定）

## 测试

```bash
python -m pytest stage3_model/tests -v
```

54 个用例：data_prep 过滤/增量/指纹、Elo 公式/增量/持久化、Poisson 强度/λ/矩阵/持久化、
backtest 无泄漏/权重搜索/指标、validate holdout/无泄漏/判定、registry CRUD/champion 唯一/状态。
（另有阶段 2 的 53 个用例，全绿为阶段验收标准。）

## 已知限制（后续阶段处理）

- 回测结果显示 w_elo=1.0：V1 的独立 Poisson（滚动窗口未校准）整体弱于 Elo，
  混合机制已就绪，Poisson 校准/修正（资料中的 λ 修正、Dixon-Coles 等）留待后续迭代
- 全量数据验证 margin 很小（mixed 1.0789 vs baseline 1.0790）：小联赛样本少、模型信号弱属预期
- 杯赛与联赛共用一个 competition 模型，无淘汰赛/加时特殊处理（V1 极简）
- 增量边界以分钟粒度时间戳为准：同一天同一开球时间的补录比赛可能漏训（罕见场景，
  可通过 --force 全量重训修复）
- data_prep 赛季重抓后若过滤结果为 0 行，旧数据会残留（指纹已更新不再重扫）——
  爬虫回滚重抓场景建议 --force 重建
- backtest/validate 的混合权重对 Poisson 无数据场次用 baseline 兜底并计入指标
  （n_fallback 未单列，审计时注意）
