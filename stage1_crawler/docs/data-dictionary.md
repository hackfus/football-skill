# 数据字典（Data Dictionary）

> 覆盖爬虫 SQLite `data/football.db`。字段名以 2026-08-06 实测为准。

当前为**活动比赛窗口**（当日全天 + 次日凌晨，未开始 + 进行中）。
`--all` 会自动清理完场与旧窗口比赛，**该库不保留历史赛果**。

## 1. matches（比赛列表）

| 字段 | 类型 | 说明 |
|---|---|---|
| match_id | TEXT PK | 比赛 ID，7 位数字串（如 `3055644`） |
| league_name | TEXT | 联赛/赛事显示名 |
| home_team / away_team | TEXT | 主/客队显示名 |
| match_date | TEXT | `M-D` 格式，**不补零**（如 `8-6`） |
| match_time_str | TEXT | `HH:MM`（站点北京时间） |
| match_year | INTEGER | 从 bfdata field 43 提取，缺失时回填 |
| match_state | TEXT | 未开始/上半场/中场/下半场/完场/…（中文） |
| home_score / away_score | INTEGER | 当前比分（进行中为滚动比分） |
| ht_home_score / ht_away_score | INTEGER | 半场比分 |
| home_red / away_red | INTEGER | 红牌数 |
| sclass_id | TEXT | 赛事（联赛）ID，如 `628` |
| lottery_id | TEXT | 彩票类 ID |
| raw_data | TEXT | 原始 bfdata `^` 分隔行（field 0=id、11=HH:MM、36=M-D、43=年份） |

## 2. odds_1x2（欧赔当前值，每场比赛每公司一行）

`match_id, company_id, company_name` 唯一（脱敏短名，如 `36*`）。
字段：`init_home_win/init_draw/init_away_win`（初盘）、
`live_home_win/live_draw/live_away_win`（即时盘）、
`home_prob/draw_prob/away_prob/return_rate`（按即时盘计算）、
`kelly_home/kelly_draw/kelly_away`。

## 3. odds_1x2_change（欧赔历史快照，长表）

每行 = 一家公司 + 一个时间点。关键字段：

- `change_time_raw`：源端 `MM-DD HH:MM`；
- `event_time`：`YYYY-MM-DD HH:MM:SS`（按比赛年补全）；
- `minutes_to_kickoff`：距开赛分钟，**统一按 matches 表开赛时间口径**；
- `source_kickoff_time` / `source_minutes_to_kickoff` / `source_is_pre_match`：
  **欧赔 JS 自身 MatchTime 口径**，与统一口径可能不同；
- `home_win/draw/away_win`、`home_prob/draw_prob/away_prob/return_rate`；
- `source_year`、`raw_data`（原始 `|` 分隔行，可逐条回溯校验）。

## 4. odds_asian_change / odds_overdown_change（亚盘/大小球历史快照）

长表，**无 company_id，只有 company_name（规范化短名）**。
字段：`change_time_raw/event_time/minutes_to_kickoff/score_raw/is_pre_match`
（带比分行视为走地盘，`score_raw` 如 `2-1`）；
亚盘：`handicap_text/handicap_value`（如 `平手/半球` → 0.25，受让为负）；
大小球：`total_line_text/total_line_value`（如 `4`、`5/5.5` → 5.25）；
水位：`home_water/away_water`（亚盘）、`over_water/under_water`（大小球）。

## 5. odds_asian_current / odds_overdown_current（即时盘口）

每场每公司一行（`UNIQUE(match_id, company_name)`），含：
`company_name_raw`（页面原文，可能带"封"）、`company_id`（页面可提取时）、
`is_closed`（封盘）、初盘 `init_*` 与即时 `live_*` 各一套
（盘口文字 + 数值 + 水位 + 变化时间）。

## 6. 其他表

- `analysis`：分析页 + sb.htm 数据（积分/未来赛程/赛季统计/交锋等 JSON 字符串，
  `home_team_id/away_team_id` 为球队 ID）；字段级 UPSERT。
- `fetch_log`：**仅欧赔**（odds_1x2）最终抓取状态
  （success / no_odds / fetch_failed / invalid_response / parse_failed / …）。
- `source_payloads`：`(match_id, data_type)` 唯一；zlib 压缩原始响应 +
  SHA-256 + 原始长度，可离线复核解析结果。

## 已知数据风险

1. **数据库只保留活动窗口**：完场与旧窗口比赛会被 `--all` 清理，无历史赛果，
   赔率历史快照随比赛移出窗口而删除。
2. **公司名脱敏**：`36*`、`Crow*` 等短名；亚盘/大小球历史表无 company_id，
   与欧赔表关联只能靠规范化名，存在同名不同司风险。
3. **时间口径混杂**：`match_list` 用 tz-aware（Asia/Shanghai），
   `odds_detail` 用 naive + 硬编码 +8h，亚盘/大小球用 naive 本地时间假设；
   SQLite `created_at` 为 naive localtime。跨表比较时间需统一补时区。
4. **`match_date` 不补零**（`8-6`），解析须按 `M-D` 处理。
5. **fetch_log 只覆盖欧赔**，亚盘/大小球/分析失败无日志，
   覆盖缺口只能从 `source_payloads` 反推。
6. **欧赔"当前值 ≠ 最新快照"**：源站更新快于快照表，跨市场比较以
   `odds_1x2` 当前值为准，勿用快照末行代替。
7. **分析页部分字段解析失配**（2026-08-10 实测）：`media_prediction`（媒体预测）、
   积分排名（`home_standings/away_standings`）长期解析为 0，`venue` 仅约 16%
   的场次有值——站点页面结构调整后解析器未跟上，其余字段
   （赛季统计/对比数据/近 2 季/球队 ID）覆盖正常。
