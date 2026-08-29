# 阶段 2：质量判断（Quality Gate）

对应架构.md「步骤二：对比赛做质量判断」。

读取爬虫阶段写入的临时库 `data/football.db` 与 `历史数据库/` 目录，
对每场比赛执行 10 项检查，输出**多级判定**（非二元通过/不通过），
将具备分析资格的比赛（PASS / CONDITIONAL）以 jsonl 传给阶段 3。

## 运行

```bash
# 全量检查（默认库 data/football.db，输出到 output/<时间戳>/）
python stage2_quality/main.py

# 常用参数
python stage2_quality/main.py --limit 20          # 只检查前 20 场
python stage2_quality/main.py --league-id 628     # 只检查某联赛
python stage2_quality/main.py --match-id 3055644  # 只检查某场比赛
python stage2_quality/main.py --db-path data/football.db
python stage2_quality/main.py --history-index output/<ts>/history_index.json  # 复用索引缓存，跳过全盘扫描
python stage2_quality/main.py --verbose           # 逐场打印判定与风险
```

## 10 项检查（config.json 可调阈值）

| check_id | 严重级 | 含义 |
|---|---|---|
| kickoff_status | critical | 已过开赛时刻的比赛不进入分析（match_state 是抓取时点快照，不可信） |
| basic_info | normal | 主客队齐全、开赛时间可解析（日期按 M-D 不补零） |
| odds_1x2_exists | critical | 欧赔记录存在、三向即时赔率非空、返还率在正常区间 |
| bookmaker_1x2_count | critical | 欧赔独立公司数 ≥ 5（company_id 优先、company_name 兜底去重） |
| bookmaker_asian_count | normal | 亚盘/大小球当前盘公司数 ≥ 3 |
| odds_freshness | critical | 最新快照距当前 ≤ 60 分钟；同时比对当前值 vs 快照末行概率偏差 |
| odds_sufficiency | normal | 欧赔快照 ≥ 20 条、亚盘/大小球 ≥ 10 条 |
| asian_overdown_current | normal | 亚盘/大小球当前盘存在、未全部封盘、盘口数值可解析 |
| history_matches | info | 该联赛历史完赛场次（历史数据库/ 聚合），仅提示 |
| history_coverage | info | 历史赛季数、最新赛季赛果覆盖率、trainable 标记，仅提示 |

## 判定规则（多级）

- **FAIL**：任一 critical 级检查 fail（欧赔缺失 / 公司不足 / 赔率严重过期 / 已开赛）→ 不传阶段 3，明细仍完整输出供补抓与审计
- **CONDITIONAL**：critical 全 ok，但存在 normal 级 fail 或 warn → 传阶段 3，携带风险提示列表
- **PASS**：全部检查 ok（info 级仅提示，不参与判定）

## 输出（output/<时间戳>/）

- `quality.jsonl`：每场比赛一行 JSON（阶段 3 消费入口，过滤 `passable=true` 即 PASS/CONDITIONAL）
- `summary.json`：总体统计（各判定数量、按联赛分布、各检查项 fail 计数）
- `history_index.json`：历史数据库索引缓存（下次运行用 `--history-index` 复用）

## 配置

阈值全部在 `stage2_quality/config.json`（架构原则：参数不写源码），
也可用环境变量覆盖：`FOOTBALL_QUALITY_<KEY>`（如 `FOOTBALL_QUALITY_ODDS_EXPIRY_MINUTES=30`）。

## 测试

```bash
python -m pytest stage2_quality/tests -v
```

53 个用例覆盖：各检查项边界值（0 家公司 / 阈值临界 / 恰好达标）、
判定聚合规则（critical fail→FAIL、normal fail→CONDITIONAL、info 不降级）、
jsonl 输出往返、历史索引解析。全部通过方可进入下一阶段。

## 已知数据口径（踩坑记录）

1. **概率/返还率口径**：`odds_1x2` 与 `odds_1x2_change` 的 home_prob/draw_prob/away_prob
   均为**百分比**（48.8 = 48.8%，快照值如 22.89 也是百分比），return_rate 同理（90.4 = 90.4%）。
   跨表比较直接使用，无需换算（早期误判快照为小数导致 drift 虚高，已修正）。
2. **match_state 不可信**：是抓取时点快照，凌晨运行时库里会残留"未开始"的昨日比赛，
   以 kickoff_status 检查（match_year+match_date+match_time_str）为准。
3. **时间口径**：统一按北京时间 naive（Asia/Shanghai 本地时间去 tzinfo），与快照表一致。
