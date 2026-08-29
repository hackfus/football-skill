---
name: football-research
description: "足球比赛联网情报搜索与结构化回填（阶段 6 Web Research）。在运行 python stage6_research/main.py --tasks 生成搜索任务清单后，对每场比赛联网搜索客观情报（近期状态/伤停/阵容/战意/场地/交锋/教练动态），按 JSON schema 填写，再运行 --ingest 回填。硬性规则：只报告可验证事实，绝不涉及模型概率/EV/盘口方向（防 confirmation bias），LLM 不能修改概率。"
---

# 足球比赛联网情报搜索（stage6_research）

用于为已通过质量判断与核心分析的足球比赛收集客观情报，供阶段 7 决策使用。

## 执行流程

1. **生成任务清单**（已有则跳过）：
   ```bash
   python stage6_research/main.py --tasks
   # 或指定分析结果：--tasks --analysis output/<ts>_analysis/analysis.jsonl
   ```
   产物：`output/<ts>_research/research_tasks.jsonl`（每场一个任务）。

2. **逐场联网搜索**：读取任务文件，对每个任务：
   - **直接使用任务中的 `search_hints` 作为搜索查询词**（如"曼彻斯特联 阿森纳 伤停 首发 阵容"），
     每场 **2-3 次搜索即可**，不要无限制深挖
   - 优先权威来源：俱乐部官网、联赛/赛事官网、UEFA/FIFA、BBC/Sky/ESPN、Transfermarkt、WhoScored、虎扑/懂球帝等
   - 只提取**可验证的事实**，附上来源与时间
   - 搜索结果不理想时，换一个 search_hint 再试一次（如加"赛前新闻"或改用英文查询）
   - **时间预算**：单场不超过 3 次搜索；全部任务较多时可分批完成（先做前 30 场，
     回填后再继续剩余）

3. **按 schema 填写 JSON**，写入结果文件（建议 `output/research_results.jsonl`），
   每行一个任务的结果：
   ```json
   {"match_id": "3050082", "data": {
     "facts": [{"claim": "主队主力前锋因伤缺阵", "intent": "injury",
                "source": "俱乐部官网", "source_type": "official",
                "published_at": "2026-08-16 09:30"}],
     "uncertainties": ["客队是否轮换未知"],
     "risks": [{"type": "injury", "detail": "主队主力前锋肌肉拉伤缺阵"}],
     "notes": "赛前发布会确认轮换 2 人"
   }}
   ```

4. **结构化回填**：
   ```bash
   python stage6_research/main.py --ingest --input output/research_results.jsonl
   ```
   产物：`output/<ts>_research/research.jsonl`（facts 带本地判定的 source_level/verified，
   risks 类型化，无任何概率字段）→ 阶段 7 消费。

## 硬性规则（防 confirmation bias，违反即失败）

1. **绝不向搜索请求传递模型判断**：任务文件已隔离模型/市场信息（不含 p_1x2、EV、
   edge、盘口方向）。搜索时**不得**向任何工具/页面透露"模型认为主队很值"之类的信息，
   也不得根据模型判断引导搜索。
2. **只报告事实与证据**：不预测比分、不给投注建议、不评价盘口方向、不做"主队该赢"类推断。
3. **不确定的信息必须放 `uncertainties`**，不得猜测。
4. **每个事实必须附来源**（名称或 URL）；无法确认来源的事实不得写入 facts。
4b. **每个事实必须给 intent**（injury/suspension/lineup/rotation/press_conference/
    schedule/motivation/other）——证据覆盖按维度归类。
4c. **published_at = 情报发布/发生时间**（ISO8601）；未知填 null——
    **绝不要用"搜索时间"冒充发布时间**（时效判定会据此保守处理为
    UNKNOWN_FRESHNESS，不会因今天刚搜就判 fresh）。
5. **结果中禁止出现概率/EV/盘口相关字段**（p_*、probability、ev、edge、odds 等）——
   ingest 会拒绝此类记录（LLM 不能修改概率）。
6. `source_type` 只填 `official | media | social | unknown`；系统会按本地规则
   重新判定来源级别，LLM 自评不一致不影响最终 source_level。

## 来源优先级（搜索时按此顺序取用）

official（官方/组织）> media（权威媒体）> social（社媒，需交叉验证）> unknown（谨慎）

常见可用来源：俱乐部官网、联赛官网、UEFA/FIFA、BBC Sport、Sky Sports、ESPN、
Goal、Transfermarkt、WhoScored、FBref、虎扑足球、懂球帝、直播吧。

## 失败处理（重要：禁止批量填充失败模板）

**必须逐场实际搜索**：对每个任务执行 WebSearch/WebFetch 后填写结果。
**禁止**不搜索就直接返回"未获取到可靠情报"失败模板——本 skill 会识别该模板
并标记为"情报不足"，不得以此冒充搜索完成。

仅当**确实搜索过且确认无法获取**可靠信息时，才允许返回：
```json
{"match_id": "...", "data": {
  "facts": [{"claim": "未获取到可靠情报", "source": "", "source_type": "unknown"}],
  "uncertainties": ["该场情报不足"], "risks": [], "notes": ""
}}
```
- 批量任务中如有少数场次确实搜不到，允许单独使用；**绝大多数场次应返回真实情报**
- 结果文件每行必须包含 match_id 与 data（同任务文件中的 match_id 一致）

## 批量执行建议（任务多时）

- 任务文件按价值排序（质量 PASS 的场次在前）——**优先完成前面的任务**
- 一次会话建议完成 20-40 场，回填后再继续剩余（`--ingest` 可重复执行，幂等）
- 每场只需：伤停/首发/近况/战意 中能确认的 1-3 项即可，不必 4 项全有；
  只确认了 1 项也要返回真实情报（不要因为不完整就用失败模板）
