---
name: football-master
description: "足球量化分析全链路总控（阶段 9 orchestrator）。运行前先检查离线链路（Model Registry 六问：有无 VALID 模型、trained_until、新增赛果、Elo 增量时机、Poisson refit 周期、champion 验证状态），决定直接线上或先跑离线 Pipeline，再调度线上链路（质量判断→三引擎分析→Value→联网情报→决策→HTML）。总控只做编排，不修改任何阶段代码。"
---

# 足球量化分析总控（skill/master.py）

两条链路（架构.md）：
- **Offline Pipeline**：历史数据 → Data Prep → Elo 增量 + Poisson refit → Backtest → Validation → Model Registry（champion）
- **Online Pipeline**：爬取(可选) → 质量判断 → 三引擎分析 → Value → 联网情报 → 决策 → HTML 渲染

总控在 agent 上运行，**先检查离线链路**再进入线上。

## 执行流程

### 1. 检查离线链路（必须最先做）

```bash
python skill/master.py --check
```

六问解读：

| 问题 | 检查项 | 何时需要 Offline |
|---|---|---|
| 有没有 VALID 模型？ | `has_valid_model` | 否 → 必须先离线训练 |
| trained_until 什么时候？ | `trained_until` | 与训练库最新比赛对比 |
| 有没有新增结束比赛？ | `new_results_since_training` | > 0 → 先离线增量更新 |
| Elo 是否需要增量更新？ | `elo_needs_update` | 同上 |
| Poisson 是否到 refit 时间？ | `poisson_refit_due` | 是 → 先离线 refit |
| champion 是否通过 validation？ | `champion_validated` | 否 → 不信任 champion |

输出 `recommendation: direct_online | run_offline_first`。

> **硬性保护（v2）**：`--online` 启动时自动强制跑六问检查 + 产物校验
> （champion 绑定的 Elo/Poisson 文件 hash 与当前 production 文件比对），
> 任一不通过直接拒绝进入线上链路（报错退出，提示先跑 `--offline`）。
> 上游阶段失败时 fail-fast：后续阶段标记 skipped，不执行、不回捡旧产物。

### 2. 按建议分支

**run_offline_first**（先跑离线 Pipeline）：
```bash
python skill/master.py --offline            # prep → train → backtest → validate → registry
python skill/master.py --offline --force    # 数据范围变化/强制全量 refit 时
```

**direct_online**（直接线上）：
```bash
python skill/master.py --online                          # quality → analysis → value → tasks → decision → render
python skill/master.py --online --crawl                 # 线上前先爬取刷新临时库（外部网络请求，显式开启）
python skill/master.py --online --from-stage decision   # 断点续跑（阶段 6 搜索完成后）
```

**一键**：
```bash
python skill/master.py --all                 # check → (offline if needed) → online
python skill/master.py --all --dry-run       # 预览完整调度序列（不执行）
```

### 3. 阶段 6 联网搜索衔接（总控与 football-research skill 协作）

`--online` 跑到阶段 6 生成搜索任务后**自动暂停**——decision/render 不会继续
（除非 research 已回填）。暂停时总控写入 run manifest
（`output/<ts>_research/run_manifest.json`，记录本次 run 的 analysis/value/
research_tasks 精确路径，下游与断点恢复一律从 manifest 读取，禁止 latest 混用）。

1. 加载 **football-research** skill，对 `output/<ts>_research/research_tasks.jsonl`
   逐场联网搜索，按 schema 填写到结果文件（建议 `output/research_results.jsonl`）
2. 回填并续跑（二选一）：
   ```bash
   python skill/master.py --ingest-research output/research_results.jsonl   # 绑定同 run 任务清单 → 从 Stage 7 继续
   python skill/master.py --online --from-stage decision                    # 断点恢复（manifest 精确路径）
   ```
   回填会校验 manifest 完整（analysis/value 齐全），缺上游产物时拒绝并提示补跑

## 硬性规则

1. **模型过期/数据未处理时必须先跑 Offline**——绝不带过期模型直接线上
2. **绝不跳过质量判断**：阶段 2 是线上链路的必经环节，FAIL 的比赛不得进入分析
3. **阶段 6 搜索遵循 football-research 的防 bias 规则**：搜索请求不含模型概率/EV/
   方向判断；LLM 只报告可验证事实；LLM 不能修改概率
4. **总控不改任何阶段代码**：纯编排（subprocess 调用各阶段 CLI）
5. 决策产物写入 Immutable Forward Ledger 后不可修改；重跑产生新链
6. `--crawl` 会发起外部网络请求（titan007），默认不启用

## 产物

- `output/<ts>_master/master_report.json`：六问结果 + recommendation + 每阶段
  {命令, 状态, 产物路径}
- 各阶段产物在 `output/` 下按阶段后缀区分，下游阶段自动读取最近上游产物

## 故障处理

- 某阶段失败：`master_report.json` 中 status=failed，修复后可用 `--from-stage`
  从失败阶段续跑（不会重复上游）
- 爬虫被限流：重试 `--crawl` 或稍后运行
- 模型训练慢：`--offline` 全量 refit 需数分钟（49 万场），属正常
