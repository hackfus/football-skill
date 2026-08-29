# Football Crawler — Titan007 足球数据抓取工具

从 [titan007.com](https://www.titan007.com) 抓取足球比赛数据,写入 SQLite
`data/football.db`。仅依赖 `filelock`。

## 功能

- **比赛列表**:`live.titan007.com/vbsxml/bfdata_ut.js` 动态比分脚本,
  失败时自动回退到 `bf.titan007.com` 静态赛程页(Next/Over)
- **欧赔 1X2**:当前值 + `gameDetail` 历史快照(`txt.titan007.com/1x2/{id}.js`
  与 `1x2d.titan007.com/{id}.js` 双来源轮换)
- **亚盘 / 大小球**:变化快照 + 即时盘口(初盘/即时盘),每页面一次访问
  (`vip.titan007.com/AsianOdds_n.aspx` / `OverDown_n.aspx`)
- **分析页**:场地/天气/媒体预测/积分排名/未来赛程/赛季统计/交锋往绩
  (`zq.titan007.com/analysis/{id}cn.htm` + `{id}sb.htm`)
- 多轮重试、请求限速、断点恢复、原始响应留档(`source_payloads` 表)
- 只读数据库审计(`--audit-db`)

## 目录结构

```
stage1_crawler/
  main.py                # CLI 入口(所有抓取命令)
  core/
    fetcher.py           # HTTP 抓取:连接池 / 重试 / 编码检测 / curl 降级
    match_list.py        # 比赛列表解析(动态脚本 + 静态赛程页)
    odds_detail.py       # 欧赔 1X2 解析(当前值 + 历史快照)
    odds_asian_overdown.py # 亚盘 / 大小球解析(变化快照 + 即时盘口)
    analysis.py          # 分析页解析
    storage.py           # SQLite 存储层(10 张表,含旧库迁移)
    audit.py             # 只读数据库审计
    config.py            # 数据库路径配置(项目根 = 向上三级)
data/football.db         # SQLite 数据库(项目根下)
docs/data-dictionary.md  # football.db 表结构数据字典
requirements.txt         # filelock / tzdata / pytest
```

## 快速开始

```bash
pip install -r requirements.txt

python stage1_crawler/main.py --stats                       # 数据库统计
python stage1_crawler/main.py                               # 抓取比赛列表(默认命令)
python stage1_crawler/main.py --odds                        # 抓取欧赔
python stage1_crawler/main.py --odds-asian-overdown         # 抓取亚盘+大小球(合并,推荐)
python stage1_crawler/main.py --analysis                    # 抓取分析数据
python stage1_crawler/main.py --all                         # 全部任务,统一比赛 ID 集合(仅未开始+进行中)
python stage1_crawler/main.py --audit-db                    # 只读深度审计数据库
```

### 常用选项

| 选项 | 说明 |
|---|---|
| `--all` | 比赛列表 → 欧赔 → 亚盘/大小球 → 分析,同场比赛集合;列表更新失败时默认终止 |
| `--all --match-list-file <bfdata_ut.js>` | 从浏览器保存的列表文件继续全量抓取 |
| `--all --use-existing-matches` | 网络不可达时显式使用数据库旧窗口 |
| `--limit N` | 限制每阶段抓取数量 |
| `--prune-missing` | 危险选项:删除不在本次列表窗口中的历史比赛及关联数据 |
| `--include-finished` | 包含完场/异常状态比赛,且不自动清理数据库 |
| `--odds-workers N` | 欧赔并发数(默认 3,建议 ≤4) |
| `--odds-retry-passes N` | 欧赔失败自动重试轮数(默认 3) |
| `--proxy http://127.0.0.1:7890` | HTTP/HTTPS 代理(同时供 curl 降级使用) |

### 环境变量

| 变量 | 说明 |
|---|---|
| `FOOTBALL_DB_PATH` | 自定义数据库路径(默认 `data/football.db`) |
| `FOOTBALL_MATCH_LIST_URLS` | 追加比赛列表脚本来源(分号分隔,优先于内置来源) |
| `FOOTBALL_ODDS_1X2_URLS` | 追加欧赔来源模板(需含 `{match_id}`) |
| `FOOTBALL_ODDS_WORKERS` / `FOOTBALL_ODDS_MIN_INTERVAL` | 欧赔限速配置 |
| `FOOTBALL_STATIC_RUNNING_WINDOW_MINUTES` | 静态页"进行中(推算)"窗口(默认 210,范围 60-360) |
| `FOOTBALL_DISABLE_CURL_FALLBACK` | 设为 `1` 禁用系统 curl 降级 |

## 数据库

- 10 张表:`matches`、`odds_1x2`、`odds_1x2_change`、`odds_asian_change`、
  `odds_overdown_change`、`odds_asian_current`、`odds_overdown_current`、
  `analysis`、`fetch_log`、`source_payloads`
- 完整字段说明见 `docs/data-dictionary.md`
- 数据库为**活动比赛窗口**(当日全天 + 次日凌晨);`--all` 默认同步窗口,
  完场与旧窗口比赛会被清理(不保留历史赛果)

## 已知限制

- 项目无自动化测试(爬虫层代码经 `--stats` / `--audit-db` 冒烟验证)
- `--days-ahead` 已弃用不再生效;列表窗口始终与 `oldIndexall.aspx` 一致

### 审查结论（2026-08-11 代码审查记录，均为历史遗留取舍，未改动）

1. 亚盘/大小球快照与即时盘口保存为"整场 DELETE+INSERT"，**无**欧赔表那样的 30%
   新旧公司数完整性校验——页面截断时可能以残缺数据覆盖历史（可用 source_payloads 追溯）
2. 变化时间跨年推断基于 ±60 天对称阈值：被推迟/取消比赛的变盘时间可能被推错年份
3. `_parse_change_table` 表头与数据行列数不一致时按固定公司顺序命名，存在公司错位风险
4. 亚盘/大小球快照排序键为 MM-DD 数值，跨年窗口（12 月+次年 1 月）内顺序颠倒
   （filter_snapshots(sample=True) 未启用，影响有限）
5. fetch_log 无 UNIQUE(match_id, data_type)，同场多次失败可产生重复行
   （get_failed_fetch_ids 调用方已去重）
6. 分析页抓取无限速（6 并发 × 2 请求/场），zq 主机限流时可能整批失败
7. match_year 缺失时事件年份回绕基于"now-200 天"推断，超长历史数据可能误判年份

`--audit-db` 可定期复核数据一致性；已在 2026-08-11 修复：audit 概率比对对 NULL
值的 TypeError 崩溃（缺失值按不一致计数）。
