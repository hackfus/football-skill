"""
Renderer — Football Intelligence Terminal v3（纯渲染函数，无业务逻辑）

输入：按 match_id 聚合好的记录（main.py 负责加载与合并产物）。
所有文本经 html.escape 转义；所有数值原样展示；推荐/Top比分/排序/统计均为
「从已有产物字段做选择与展示」的视图逻辑（不重算分析数值、不读数据库、
不 import 引擎模块）。

v3 变更（2026-08-12）：
- 新增推荐组件：1X2 / 让球 / 大小球（基于当前盘口 + 模型概率）
- 新增比分矩阵 Top 概率比分
- 公司分歧可读化（修复 dict 文本乱码）
- 首页单列卡片 + Candidate 优先按信心排序 + 卡片内嵌详情抽屉（点击展开）
- 字体优化 + 全面汉化
"""
import html
import json
from collections import Counter
from typing import Any, Optional

# ═══════════════════════════════════════════════════════════
# Design Tokens
# ═══════════════════════════════════════════════════════════

_CSS = """


:root {
  --bg: #0b0e14; --surface: #11151f; --elevated: #171c28;
  --border: #232a38; --border-strong: #2e3748;
  --text: #e6e9ef; --text2: #9aa3b2; --muted: #5c6575;
  --positive: #34d399; --negative: #f87171; --warning: #fbbf24; --accent: #60a5fa;
  --radius: 8px; --radius-sm: 5px;
  --shadow: 0 1px 3px rgba(0,0,0,.4);
  --glow: 0 0 0 1px rgba(96,165,250,.15), 0 4px 16px rgba(0,0,0,.35);
  --font: "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI",
          "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
  --mono: "SF Mono", "Cascadia Code", "JetBrains Mono", Consolas, monospace;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--bg); color: var(--text);
       font-family: var(--font); font-size: 15px; line-height: 1.55;
       letter-spacing: .01em; }
a { color: inherit; text-decoration: none; }
button { font-family: inherit; }
.num { font-variant-numeric: tabular-nums; font-family: var(--mono); }

.topbar { position: sticky; top: 0; z-index: 50; display: flex; align-items: center;
          justify-content: space-between; gap: 12px; padding: 10px 20px;
          background: rgba(11,14,20,.92); backdrop-filter: blur(6px);
          border-bottom: 1px solid var(--border); }
.brand { font-size: 15px; font-weight: 700; letter-spacing: .06em; }
.brand .dot { color: var(--accent); }
.topbar .meta { color: var(--muted); font-size: 13px; }
.container { max-width: 980px; margin: 0 auto; padding: 14px; }

/* KPI（压缩统计条） */
.kpis { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px;
        margin-bottom: 10px; }
.kpi { background: var(--surface); border: 1px solid var(--border);
       border-radius: var(--radius-sm); padding: 6px 10px; display: flex;
       align-items: baseline; gap: 6px; }
.kpi .label { color: var(--muted); font-size: 11px; white-space: nowrap; }
.kpi .value { font-size: 17px; font-weight: 700; line-height: 1.1; }
.kpi .sub { color: var(--muted); font-size: 10px; margin-left: auto; }
.kpi.main .value { color: var(--positive); }
.kpi.warn .value { color: var(--warning); }
.kpi.danger .value { color: var(--negative); }
.kpi.ev .value { color: var(--positive); }

/* ═══ 精选下注面板（Bet Slip，2026-08-16 重构：一眼看出如何下注）═══ */
.betslip { margin: 10px 0; background: var(--surface);
           border: 1px solid rgba(52,211,153,.4); border-radius: var(--radius);
           overflow: hidden; }
.betslip-head { display: flex; align-items: baseline; gap: 10px;
                padding: 9px 14px; background: rgba(52,211,153,.07);
                border-bottom: 1px solid rgba(52,211,153,.25); }
.betslip-head h2 { font-size: 15px; margin: 0; color: var(--positive);
                   letter-spacing: .04em; }
.betslip-head .sub { color: var(--muted); font-size: 12px; }
.betslip-head .act { margin-left: auto; font-size: 12px; color: var(--text2);
                     font-weight: 600; }
.bet-row { display: grid; grid-template-columns: 44px 88px minmax(170px,1fr)
           minmax(140px,auto) 84px minmax(190px,1.3fr) 34px;
           align-items: center; gap: 10px 12px; padding: 8px 14px;
           border-bottom: 1px solid var(--border); color: var(--text);
           transition: background .12s; }
.bet-row:last-child { border-bottom: none; }
.bet-row:hover { background: var(--elevated); }
.bet-row.s3 { border-left: 3px solid rgba(52,211,153,.85);
              background: rgba(52,211,153,.05); }
.bet-row.s2 { border-left: 3px solid rgba(96,165,250,.75); }
.bet-row.s1 { border-left: 3px solid rgba(251,191,36,.7); }
.bet-stars { font-size: 13px; letter-spacing: 1px; white-space: nowrap; }
.bet-row.s3 .bet-stars { color: var(--positive); }
.bet-row.s2 .bet-stars { color: var(--accent); }
.bet-row.s1 .bet-stars { color: var(--warning); }
.bet-league { font-size: 11px; color: var(--text2); white-space: nowrap;
              overflow: hidden; text-overflow: ellipsis; }
.bet-league .bet-ko { font-style: normal; color: var(--muted);
                     font-size: 10px; margin-left: 3px; }
.bet-teams { font-size: 14px; font-weight: 700; white-space: nowrap;
             overflow: hidden; text-overflow: ellipsis; }
.bet-teams .vs { color: var(--muted); font-weight: 400; font-size: 12px; }
.bet-action { display: flex; align-items: baseline; gap: 6px;
              font-size: 13px; font-weight: 700; white-space: nowrap; }
.bet-action .dir { padding: 1px 7px; border-radius: 4px; font-size: 12px; }
.bet-action .dir.d-home { color: #4ade80; background: rgba(52,211,153,.14); }
.bet-action .dir.d-away { color: #fbbf24; background: rgba(251,191,36,.14); }
.bet-action .dir.d-draw { color: #c4b5fd; background: rgba(167,139,250,.14); }
.bet-action .dir.d-ah { color: #7dd3fc; background: rgba(96,165,250,.14); }
.bet-action .dir.d-ou { color: #f0abfc; background: rgba(232,121,249,.14); }
.bet-action .odds { font-family: var(--mono); font-size: 17px;
                    font-weight: 800; color: var(--text); }
.bet-ev { font-size: 13px; font-weight: 700; color: var(--positive);
          white-space: nowrap; }
.bet-detail { display: grid; grid-template-columns: repeat(4, auto);
             gap: 4px 14px; align-items: center; font-size: 11px;
             color: var(--muted); white-space: nowrap; }
.det-cell { display: flex; flex-direction: column; line-height: 1.25; }
.det-cell i { font-style: normal; font-size: 10px; color: var(--muted); }
.det-cell b { font-size: 12px; font-weight: 600; color: var(--text); }
.det-status { flex-direction: row; align-items: center; gap: 8px;
              grid-column: 1 / -1; justify-content: flex-start;
              margin-top: 2px; }
.st-exec { font-size: 11px; font-weight: 700; padding: 1px 7px;
           border-radius: 4px; white-space: nowrap; }
.st-exec.ok { color: var(--positive); background: rgba(52,211,153,.12); }
.st-exec.warn { color: var(--warning); background: rgba(251,191,36,.12); }
.st-research { font-size: 11px; color: var(--muted); white-space: nowrap; }
.bet-go { font-size: 15px; color: var(--muted); text-align: right; }
.bet-row:hover .bet-go { color: var(--accent); }
@media (max-width: 860px) {
  .bet-row { grid-template-columns: 40px 1fr auto auto; grid-auto-rows: auto;
             row-gap: 2px; }
  .bet-league { grid-column: 2; }
  .bet-teams { grid-column: 2 / 5; grid-row: 1; }
  .bet-action { grid-column: 2; }
  .bet-ev { grid-column: 3; }
  .bet-meta { grid-column: 2 / 5; }
  .bet-go { display: none; }
}

/* Filter */
.filterbar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
             margin-bottom: 12px; }
.search { flex: 1 1 160px; max-width: 240px; background: var(--surface);
          border: 1px solid var(--border); border-radius: var(--radius-sm);
          padding: 6px 10px; color: var(--text); font-size: 13px; outline: none; }
.search:focus { border-color: var(--accent); box-shadow: var(--glow); }
.chip { border: 1px solid var(--border); background: var(--surface); color: var(--text2);
        border-radius: 999px; padding: 4px 12px; font-size: 12px; cursor: pointer;
        transition: border-color .15s, color .15s, background .15s; }
.chip:hover { border-color: var(--border-strong); color: var(--text); }
.chip.active { border-color: var(--accent); color: var(--accent);
               background: rgba(96,165,250,.08); }
.chip .cnt { color: var(--muted); margin-left: 4px; font-size: 11px; }
.chip.btn { border-radius: var(--radius-sm); }

/* Match Cards（单列，紧凑） */
.mcard { background: var(--surface); border: 1px solid var(--border);
         border-radius: var(--radius-sm); margin-bottom: 6px; overflow: hidden;
         transition: border-color .15s; }
.mcard:hover { border-color: var(--border-strong); }
.mcard.hl-candidate { border-color: rgba(52,211,153,.45); }
.mcard-main { padding: 8px 12px; }
.mcard-cols { display: flex; gap: 14px; flex-wrap: wrap; align-items: flex-start; }
.mcard-info { flex: 1 1 300px; min-width: 0; }
.mcard-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
              margin-bottom: 2px; }
.mcard-teams { font-size: 15px; font-weight: 700; }
.mcard-meta { color: var(--muted); font-size: 12px; margin-bottom: 6px; }
.mcard-foot { display: flex; align-items: center; justify-content: space-between;
              gap: 8px; padding: 5px 12px; border-top: 1px solid var(--border); }
.mcard-body { display: none; border-top: 1px solid var(--border);
              background: rgba(11,14,20,.4); padding: 10px 12px; }
.mcard.open .mcard-body { display: block; }
.mcard-body .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.mcard-research { padding: 5px 12px; border-top: 1px solid var(--border); }

/* 卡片右侧信息面板（无框纯文字行，与左侧一致） */
.mcard-panel { flex: 0 0 420px; min-width: 0; display: flex;
               flex-direction: column; gap: 4px; }
.p-row { display: flex; align-items: baseline; gap: 8px; font-size: 13px; }
.p-k { color: var(--muted); flex: 0 0 64px; font-size: 12px; white-space: nowrap; }
.p-v { color: var(--text); display: flex; align-items: center; flex-wrap: wrap; gap: 4px; }
.p-v .fact-line { flex: 1 1 100%; min-width: 0; }
.p-v .hot { color: var(--accent); font-weight: 700; }
.p-v .dim { color: var(--muted); font-size: 11px; }
.fact-line { font-size: 13px; color: var(--text2); white-space: normal;
             overflow: visible; text-overflow: clip; word-break: break-word;
             margin: 1px 0; }
.fact-line .src { font-size: 10px; }

/* 情报利好方向标识（2026-08-16）：利好主队 / 利好客队 */
.fav { display: inline-block; font-size: 10px; line-height: 14px;
       padding: 0 6px; margin-right: 6px; border-radius: 8px;
       vertical-align: 1px; white-space: nowrap; }
.fav-home { color: #4ade80; background: rgba(52,211,153,.12);
            border: 1px solid rgba(52,211,153,.35); }
.fav-away { color: #7dd3fc; background: rgba(96,165,250,.12);
            border: 1px solid rgba(96,165,250,.35); }

/* 卡片左侧紧凑市场信息（1X2 / 让球 / 大小球 / BTTS） */
.mc { display: flex; flex-direction: column; gap: 4px; }
.mc-row { display: flex; align-items: baseline; gap: 8px; font-size: 13px; }
.mc-k { color: var(--muted); flex: 0 0 56px; font-size: 12px; }
.mc-v { color: var(--text); }
.mc-v .muted { font-size: 12px; }

/* Decision */
.decision { display: inline-flex; align-items: center; gap: 5px;
            border-radius: 999px; padding: 2px 10px; font-size: 11px;
            font-weight: 700; letter-spacing: .05em; white-space: nowrap; }
.decision.CANDIDATE { color: var(--positive); border: 1px solid rgba(52,211,153,.4);
                      background: rgba(52,211,153,.1); }
.decision.WAIT { color: var(--warning); border: 1px solid rgba(251,191,36,.35);
                 background: rgba(251,191,36,.08); }
.decision.SKIP { color: var(--negative); border: 1px solid rgba(248,113,113,.35);
                 background: rgba(248,113,113,.08); }
.decision.NONE { color: var(--muted); border: 1px solid var(--border); }
.decision .hint { font-weight: 400; opacity: .7; }

/* Model vs Market */
.mm { display: grid; grid-template-columns: 74px 1fr 58px; gap: 6px 10px;
      align-items: center; }
.mm-label { font-size: 12px; color: var(--text2); }
.mm-label b { display: block; color: var(--text); font-size: 13px; }
.mm-track { position: relative; height: 24px; background: var(--bg);
            border: 1px solid var(--border); border-radius: 4px; overflow: hidden; }
.mm-track .seg { position: absolute; top: 0; height: 100%; }
.mm-track .seg.model { background: rgba(96,165,250,.55); }
.mm-track .seg.market { background: rgba(148,163,184,.35); }
.mm-track .cap { position: absolute; top: 50%; transform: translateY(-50%);
                 font-size: 10px; font-weight: 600; padding: 0 4px;
                 color: rgba(255,255,255,.9); }
.mm-track .cap.m { left: 4px; } .mm-track .cap.k { right: 4px; }
.mm-edge { text-align: right; font-size: 12px; font-weight: 700; white-space: nowrap; }
.mm-edge.pos { color: var(--positive); } .mm-edge.neg { color: var(--negative); }
.mm-edge .dim { color: var(--muted); font-size: 10px; display: block; }

/* 推荐 */
.recs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
        margin-bottom: 12px; }
.rec { background: var(--bg); border: 1px solid var(--border);
       border-radius: var(--radius-sm); padding: 8px 10px; }
.rec .k { color: var(--muted); font-size: 11px; margin-bottom: 2px; }
.rec .v { font-size: 13px; font-weight: 700; }
.rec .p { color: var(--accent); font-size: 12px; font-weight: 600; }
.rec .e { font-size: 11px; }
.rec .e.pos { color: var(--positive); } .rec .e.neg { color: var(--negative); }
.rec .e.warn { color: var(--warning); }

/* EV / Risk / 比分 */
.ev-tag { font-size: 12px; font-weight: 700; color: var(--positive); }
.ev-none { color: var(--muted); font-size: 12px; }
.risk-chip { display: inline-block; border-radius: 4px; padding: 1px 8px;
             font-size: 12px; margin-right: 4px; border: 1px solid; }
.risk-chip.danger { color: var(--negative); border-color: rgba(248,113,113,.4);
                    background: rgba(248,113,113,.08); }
.risk-chip.info { color: var(--muted); border-color: var(--border); background: rgba(148,163,184,.08); }
.risk-chip.warning { color: var(--warning); border-color: rgba(251,191,36,.35);
                     background: rgba(251,191,36,.06); }
.score-chips { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }
.score-chip { background: var(--elevated); border: 1px solid var(--border);
              border-radius: 4px; padding: 3px 10px; font-size: 13px; }
.score-chip b { color: var(--accent); }
.score-chip.hot { border-color: rgba(96,165,250,.45); }

/* 详情页 hero / drawer */
.bet-hero { display: flex; align-items: center; gap: 16px; flex-wrap: wrap;
            margin-bottom: 10px; padding: 12px 16px;
            background: linear-gradient(135deg, rgba(52,211,153,.12), rgba(96,165,250,.06));
            border: 1px solid rgba(52,211,153,.45); border-radius: var(--radius); }
.bet-hero-label { font-size: 13px; font-weight: 700; color: var(--positive);
                  display: flex; align-items: center; gap: 8px; }
.bet-hero-stars { color: var(--positive); font-size: 14px; letter-spacing: 1px; }
.bet-hero-main { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.bet-hero-main .dir { padding: 3px 12px; border-radius: 5px; font-size: 15px;
                      font-weight: 800; }
.bet-hero-main .odds { font-family: var(--mono); font-size: 24px; font-weight: 800; }
.bet-hero-main .ev { font-size: 15px; font-weight: 800; color: var(--positive); }
.bet-hero-reason { font-size: 12px; color: var(--text2); margin-left: auto; }
@media (max-width: 760px) { .bet-hero-reason { margin-left: 0; flex-basis: 100%; } }

.dhero { display: grid; grid-template-columns: 1fr 340px; gap: 10px;
         margin-bottom: 10px; }
.dhero-left { background: var(--surface); border: 1px solid var(--border);
              border-radius: var(--radius); padding: 14px 16px; }
.dhero .teams { font-size: 20px; font-weight: 700; display: flex;
                align-items: center; gap: 10px; flex-wrap: wrap; }
.dhero .vs { color: var(--muted); font-weight: 400; font-size: 14px; }
.dhero .meta { color: var(--muted); font-size: 12px; margin: 6px 0 12px; }
.dhero .narrative { margin-top: 10px; padding-top: 10px;
                    border-top: 1px solid var(--border); color: var(--text2); }
.dhero-right { display: flex; flex-direction: column; gap: 8px; }
.spot { background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius); padding: 12px 14px; }
.spot h3 { margin: 0 0 8px; font-size: 11px; letter-spacing: .1em;
           color: var(--muted); }
.spot .big { font-size: 20px; font-weight: 700; }
.spot .rows { display: grid; grid-template-columns: 1fr 1fr; gap: 3px 12px;
              margin-top: 6px; }
.spot .rows .k { color: var(--muted); font-size: 12px; }
.spot .rows .v { font-size: 13px; text-align: right; }
.spot.empty { border-style: dashed; }
.spot.empty .big { color: var(--muted); font-size: 14px; font-weight: 500; }
.drawer { background: var(--surface); border: 1px solid var(--border);
          border-radius: var(--radius); margin-bottom: 8px; overflow: hidden; }
.drawer > summary { list-style: none; cursor: pointer; display: flex;
                    align-items: center; gap: 10px; padding: 11px 14px;
                    user-select: none; }
.drawer > summary::-webkit-details-marker { display: none; }
.drawer > summary:hover { background: var(--elevated); }
.drawer > summary .arrow { margin-left: auto; color: var(--muted);
                           transition: transform .15s; font-size: 11px; }
.drawer[open] > summary .arrow { transform: rotate(90deg); }
.drawer .dt { font-size: 13px; font-weight: 700; }
.drawer .ds { color: var(--text2); font-size: 12px; }
.drawer-body { padding: 4px 14px 14px; border-top: 1px solid var(--border); }
.drawer.open { border-color: var(--border-strong); }

table.dt { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
table.dt th { background: var(--elevated); color: var(--text2); font-weight: 600;
              text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border-strong);
              font-size: 12px; }
table.dt td { padding: 5px 8px; border-bottom: 1px solid var(--border); }
table.dt tbody tr:hover { background: rgba(96,165,250,.05); }
table.dt td.num, table.dt th.num { text-align: right; font-variant-numeric: tabular-nums;
                                   font-family: var(--mono); }
.table-wrap { overflow-x: auto; }

.src { display: inline-block; border-radius: 4px; padding: 0 6px; font-size: 11px;
       margin-right: 4px; border: 1px solid; }
.src.official { color: var(--positive); border-color: rgba(52,211,153,.35); }
.src.media { color: var(--accent); border-color: rgba(96,165,250,.35); }
.src.social { color: var(--warning); border-color: rgba(251,191,36,.35); }
.src.unknown { color: var(--muted); border-color: var(--border); }
ul.facts { margin: 6px 0; padding-left: 18px; }
.muted { color: var(--muted); font-size: 12px; }
.empty-state { color: var(--muted); padding: 12px; border: 1px dashed var(--border);
               border-radius: var(--radius-sm); text-align: center; }
.to-top { position: fixed; right: 18px; bottom: 18px; background: var(--elevated);
          border: 1px solid var(--border-strong); color: var(--text2);
          border-radius: 50%; width: 38px; height: 38px; cursor: pointer;
          font-size: 16px; display: none; z-index: 60; }
.to-top.show { display: block; }
.actions { display: flex; gap: 8px; margin-bottom: 8px; }
@media (max-width: 760px) {
  .kpis { grid-template-columns: repeat(4, 1fr); }
  .kpi.main, .kpi.norm { grid-column: span 2; }
  .dhero { grid-template-columns: 1fr; }
  .mcard-panel { flex: 1 1 100%; }
  .mm { grid-template-columns: 64px 1fr 48px; }
  .recs { grid-template-columns: 1fr; }
  .mcard-body .grid2 { grid-template-columns: 1fr; }
}
"""
_JS = """

(function(){
  var search = document.getElementById('q');
  var chips = document.querySelectorAll('.chip[data-filter]');
  var cards = document.querySelectorAll('.mcard');
  function apply(){
    var kw = (search ? search.value.trim().toLowerCase() : '');
    var active = document.querySelector('.chip[data-filter].active');
    var f = active ? active.dataset.filter : 'all';
    var shown = 0;
    cards.forEach(function(c){
      var d = c.dataset;
      var text = (d.teams + ' ' + d.league).toLowerCase();
      var hit = !kw || text.indexOf(kw) >= 0;
      var ok = true;
      if (f === 'candidate') ok = d.decision === 'CANDIDATE';
      else if (f === 'wait') ok = d.decision === 'WAIT';
      else if (f === 'skip') ok = d.decision === 'SKIP';
      else if (f === 'ev') ok = d.ev === '1';
      else if (f === 'edge') ok = parseFloat(d.edge || 0) >= 5;
      else if (f === 'risk') ok = d.risk === '1';
      c.hidden = !(hit && ok);
      if (!c.hidden) shown++;
    });
    var out = document.getElementById('result-count');
    if (out) out.textContent = shown + ' / ' + cards.length + ' 场比赛';
  }
  if (search) search.addEventListener('input', apply);
  chips.forEach(function(ch){ ch.addEventListener('click', function(){
    chips.forEach(function(x){ x.classList.remove('active'); });
    ch.classList.add('active'); apply();
  }); });
  // 卡片内嵌抽屉：点击「展开详情」展开/收起
  document.querySelectorAll('.mcard .btn-detail').forEach(function(btn){
    btn.addEventListener('click', function(){
      var card = btn.closest('.mcard');
      card.classList.toggle('open');
      btn.textContent = card.classList.contains('open') ? '收起' : '展开详情';
    });
  });
  // 详情页 Card Drawer
  document.querySelectorAll('.drawer').forEach(function(dr){
    dr.addEventListener('toggle', function(){
      if (dr.open) dr.classList.add('open'); else dr.classList.remove('open');
    });
  });
  var expandAll = document.getElementById('expand-all');
  var collapseAll = document.getElementById('collapse-all');
  if (expandAll) expandAll.addEventListener('click', function(){
    document.querySelectorAll('.drawer').forEach(function(d){ d.open = true; });
  });
  if (collapseAll) collapseAll.addEventListener('click', function(){
    document.querySelectorAll('.drawer').forEach(function(d){ d.open = false; });
  });
  var topBtn = document.getElementById('to-top');
  if (topBtn) {
    window.addEventListener('scroll', function(){
      topBtn.classList.toggle('show', window.scrollY > 400);
    });
    topBtn.addEventListener('click', function(){ window.scrollTo({top:0}); });
  }
})();
"""


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _pct(x: Optional[float], digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%" if x is not None else "—"


def _fnum(x: Optional[float], digits: int = 2) -> str:
    return f"{x:.{digits}f}" if x is not None else "—"


_FAV_CHIP = {
    "home": '<span class="fav fav-home">利好主队</span>',
    "away": '<span class="fav fav-away">利好客队</span>',
    "neutral": "",
}


def fav_chip(fact: dict) -> str:
    """情报利好方向标识：利好主队/利好客队/中性（无则空）。"""
    return _FAV_CHIP.get((fact or {}).get("favorable_to") or "neutral", "")


def _now() -> str:
    from datetime import datetime
    return datetime.now().astimezone().isoformat(timespec="minutes")


def _page(title: str, content: str, index: bool = False) -> str:
    top = ('<header class="topbar"><div class="brand">足球量化 '
           '<span class="dot">◆</span> 决策终端</div><div class="meta">'
           + esc(_now()) + '</div></header>')
    if index:
        top += '<button id="to-top" class="to-top" aria-label="回到顶部">↑</button>'
    else:
        top += ('<div class="container" style="padding-bottom:0">'
                '<a class="chip" href="index.html">← 返回雷达</a></div>'
                '<button id="to-top" class="to-top" aria-label="回到顶部">↑</button>')
    return (f"<!DOCTYPE html>\n<html lang='zh-CN'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{esc(title)}</title><style>{_CSS}</style></head>"
            f"<body>{top}<main class='container'>{content}</main>"
            f"<script>{_JS}</script></body></html>")


# ═══════════════════════════════════════════════════════════
# 组件
# ═══════════════════════════════════════════════════════════

_DECISION_HINT = {"CANDIDATE": "值得关注", "WAIT": "等待信息",
                  "SKIP": "无参与价值", "NONE": "暂无决策"}

_RISK_LABELS = {
    "ev_insufficient": ("EV 证据不足", "warning"),
    "model_market_conflict": ("模型 / 市场冲突", "danger"),
    "no_history": ("历史样本不足", "danger"),
    "cup_distortion": ("杯赛扰动", "warning"),
    "stale_quote": ("报价过旧", "warning"),
    "kickoff_passed": ("已开赛", "danger"),
    "lineup_imminent": ("阵容待确认", "warning"),
    "research_missing": ("情报缺失", "warning"),
    "quote_changed": ("市场波动异常", "danger"),
    "quote_gone": ("报价消失", "danger"),
    "data_error": ("数据异常", "danger"),
    "divergent_long_shot": ("冷门背离裕度不足", "warning"),
    "cold_ev_cap": ("冷门背离 EV 超上限", "danger"),
    "league_excluded": ("排除赛事（友谊赛等）", "danger"),
    # 2026-08-17 P0 阶段4：conflict/exposure blockers（可审计展示）
    "CONFLICT_UNRESOLVED": ("同场冲突无法可靠决定（等待）", "warning"),
    "CONTRADICTORY_LOWER_RISK_ADJUSTED_EV": ("同场互斥方向落选", "warning"),
    "ARBITRAGE_NOT_EXECUTABLE": ("套利诊断（暂不支持自动执行）", "info"),
    "CORRELATED_DUPLICATE_EXPRESSION": ("相关合同重复表达（已去重）", "warning"),
    "EXPOSURE_LIMIT_REACHED": ("同场执行合同数上限", "warning"),
    "MISSING_QUOTE_DATA": ("缺报价数据（fail-closed）", "danger"),
    "MISSING_QUOTE_QUALITY": ("缺报价质量数据（fail-closed）", "danger"),
}

_SIDES_CN = ["主胜", "平局", "客胜"]


def decision_badge(decision: Optional[str]) -> str:
    d = decision or "NONE"
    hint = _DECISION_HINT.get(d, "")
    return (f'<span class="decision {esc(d)}" title="{esc(d)}">{esc(d)}'
            f'<span class="hint">{esc(hint)}</span></span>')


def risk_chips(reasons: list[str]) -> str:
    if not reasons:
        return ""
    chips = []
    for code in reasons:
        label, severity = _RISK_LABELS.get(code, (code, "warning"))
        chips.append(f'<span class="risk-chip {severity}" title="{esc(code)}">'
                     f"{esc(label)}</span>")
    return '<div>' + "".join(chips) + "</div>"


def mm_component(p_model: list[float], p_market: Optional[list[float]]) -> str:
    """模型 vs 市场 三向双条（主胜/平局/客胜）。"""
    rows = []
    for k in range(3):
        mp = p_model[k]
        kp = p_market[k] if p_market else None
        if mp is None:
            rows.append(f'<span class="mm-label"><b>{_SIDES_CN[k]}</b></span>'
                        f'<span class="muted">无数据</span><span></span>')
            continue
        mw, kw = mp * 100, (kp * 100 if kp is not None else 0)
        edge = (mp - kp) * 100 if kp is not None else None
        edge_html = "<span></span>"
        if edge is not None:
            cls = "pos" if edge >= 0 else "neg"
            sign = "+" if edge >= 0 else ""
            edge_html = (f'<div class="mm-edge {cls} num">{sign}{edge:.1f}'
                         f'<span class="dim">差距</span></div>')
        seg_m = f'<div class="seg model" style="width:{max(mw, .5):.1f}%"></div>'
        seg_k = (f'<div class="seg market" style="width:{max(kw, .5):.1f}%"></div>'
                 if kp is not None else "")
        caps = f'<span class="cap m num">{mw:.0f}%</span>'
        if kp is not None:
            caps += f'<span class="cap k num">{kw:.0f}%</span>'
        rows.append(f'<span class="mm-label"><b>{_SIDES_CN[k]}</b></span>'
                    f'<div class="mm-track">{seg_m}{seg_k}{caps}</div>'
                    f'{edge_html}')
    return f'<div class="mm">{"".join(rows)}</div>'


def recommendations(ana: dict, view: Optional[dict] = None,
                  executable_contracts: Optional[list] = None) -> list[dict]:
    """模型盘口倾向 + Stage 7 批准 contract 的执行标记（2026-08-16 修复）。

    语义分离（禁止用 match 级 verdict 给所有方向打 executable）：
      model_preference：模型最高概率方向（仅分析信息）
      executable：当前条目的 (market_type, selection, line) 是否对应
                  Stage 7 decision == CANDIDATE 的具体 contract
    若某市场存在 CANDIDATE contract 但模型倾向方向不是它，额外显示
    该 contract 条目（标 executable）——Stage 8 只渲染已批准 contract，
    绝不替换 selection。
    """
    model = ana.get("model") or {}
    market = ana.get("market") or {}
    ml = (view or {}).get("market_lines") or {}
    # 2026-08-16（问题2）：contract 附冷门/背离诊断（来自 Stage 7 ledger），
    # 渲染层解释"模型偏主胜为何执行客胜"
    contracts = {(str(c.get("market_type")), str(c.get("selection")), c.get("line")): c
                 for c in (executable_contracts or [])}

    def is_exec(mt: str, sel: str, line) -> bool:
        return (mt, sel, line) in contracts

    out = []
    _SEL_EN = ("home", "draw", "away")

    # 1X2：模型最高方向（model_preference）+ CANDIDATE contract 补充
    p = model.get("p_1x2")
    if p:
        kmax = max(range(3), key=lambda i: p[i])
        pm = (market.get("current_market") or {}).get("p_market")
        edge = (p[kmax] - pm[kmax]) * 100 if pm else None
        out.append({"type": "1X2", "value": _SIDES_CN[kmax],
                    "selection": _SEL_EN[kmax], "line": None,
                    "prob": p[kmax] * 100, "edge": edge,
                    "executable": is_exec("1x2", _SEL_EN[kmax], None),
                    "diag": contracts.get(("1x2", _SEL_EN[kmax], None))})
        # 模型最高方向非 CANDIDATE 时，补充显示已批准的 contract
        for k, sel in enumerate(_SEL_EN):
            if k != kmax and is_exec("1x2", sel, None):
                out.append({"type": "1X2", "value": _SIDES_CN[k],
                            "selection": sel, "line": None,
                            "prob": p[k] * 100, "edge": None,
                            "executable": True,
                            "diag": contracts.get(("1x2", sel, None))})

    # 让球：当前线模型侧 + CANDIDATE contract 补充
    ah_cur = ml.get("ah")
    if ah_cur and ah_cur.get("line") is not None:
        line = ah_cur["line"]
        if ah_cur["p_win"] >= ah_cur["p_lose"]:
            side, sel = (("主让" if line >= 0 else "主受"), "home_cover")
            prob = ah_cur["p_win"]
        else:
            side, sel = (("客受" if line >= 0 else "客让"), "away_cover")
            prob = ah_cur["p_lose"]
        out.append({"type": "让球", "value": f"{side} {abs(line):g}",
                    "selection": sel, "line": line,
                    "prob": prob * 100, "edge": None,
                    "executable": is_exec("ah", sel, line),
                    "diag": contracts.get(("ah", sel, line))})
        other = "away_cover" if sel == "home_cover" else "home_cover"
        if is_exec("ah", other, line):
            oprob = ah_cur["p_lose"] if sel == "home_cover" else ah_cur["p_win"]
            side_o = ("客受" if line >= 0 else "客让") if sel == "home_cover"                 else ("主让" if line >= 0 else "主受")
            out.append({"type": "让球", "value": f"{side_o} {abs(line):g}",
                        "selection": other, "line": line,
                        "prob": oprob * 100, "edge": None, "executable": True,
                        "diag": contracts.get(("ah", other, line))})

    # 大小球：当前线模型侧 + CANDIDATE contract 补充
    ou_cur = ml.get("ou")
    if ou_cur and ou_cur.get("line") is not None:
        line = ou_cur["line"]
        if ou_cur["p_over"] >= ou_cur["p_under"]:
            val, sel, prob = f"大球 {line:g}", "over", ou_cur["p_over"]
        else:
            val, sel, prob = f"小球 {line:g}", "under", ou_cur["p_under"]
        out.append({"type": "大小球", "value": val, "selection": sel,
                    "line": line, "prob": prob * 100, "edge": None,
                    "executable": is_exec("ou", sel, line),
                    "diag": contracts.get(("ou", sel, line))})
        other = "under" if sel == "over" else "over"
        if is_exec("ou", other, line):
            oprob = ou_cur["p_under"] if sel == "over" else ou_cur["p_over"]
            oval = f"小球 {line:g}" if sel == "over" else f"大球 {line:g}"
            out.append({"type": "大小球", "value": oval, "selection": other,
                        "line": line, "prob": oprob * 100, "edge": None,
                        "executable": True,
                        "diag": contracts.get(("ou", other, line))})
    return out


_DIR_CN = {"home": "主胜", "draw": "平局", "away": "客胜"}


def _divergence_note(diag: dict) -> str:
    """冷门/背离执行解释（2026-08-16 问题2）：为什么执行方向 ≠ 模型最高方向。

    模型与市场在尾部概率上的分歧被高赔率放大 → EV 为正但敏感性极高
    （prob_margin_pp 只有几个 pp 时，模型估计误差即可抹掉 edge）。
    """
    if not diag:
        return ""
    div = bool(diag.get("direction_divergence"))
    long_shot = bool(diag.get("long_shot"))
    if not div and not long_shot:
        return ""
    parts = []
    top = diag.get("model_top_direction")
    if div and top:
        top_pct = (_pct(diag["model_top_prob"])
                   if diag.get("model_top_prob") is not None else "—")
        parts.append(f"模型主方向为{_DIR_CN.get(top, top)}（{top_pct}）")
    be, mg = diag.get("breakeven_prob"), diag.get("prob_margin_pp")
    if be is not None:
        parts.append(f"盈亏平衡需 {_pct(be)}")
    if mg is not None:
        parts.append(f"模型裕度 {mg:+.1f}pp")
    tag = "冷门背离" if (long_shot and div) else ("高赔冷门" if long_shot
                                                  else "方向背离")
    return (f'<div class="e warn">⚠ {tag}执行：{"；".join(parts)}——'
            f'模型与市场尾部分歧被高赔率放大，敏感性高，波动风险大</div>')


def recs_html(ana: dict, view: Optional[dict] = None,
             executable_contracts: Optional[list] = None) -> str:
    recs = recommendations(ana, view, executable_contracts=executable_contracts)
    if not recs:
        return '<div class="empty-state">无可用推荐（模型/盘口数据不足）</div>'
    cells = []
    for r in recs:
        e = ''
        if r.get('edge') is not None:
            cls = 'pos' if r['edge'] >= 0 else 'neg'
            sign = '+' if r['edge'] >= 0 else ''
            e = f'<div class="e {cls}">vs 市场 {sign}{r["edge"]:.1f}pp</div>'
        if r.get('executable'):
            e += ('<div class="e pos">执行候选 ✓（Stage 7 判定通过）</div>')
            e += _divergence_note(r.get("diag") or {})
        else:
            e += ('<div class="e muted">模型倾向（非执行信号）</div>')
        cells.append(f'<div class="rec"><div class="k">{esc(r["type"])}</div>'
                     f'<div class="v">{esc(r["value"])}</div>'
                     f'<div class="p num">{_pct(r["prob"] / 100)}</div>{e}</div>')
    return f'<div class="recs">{"".join(cells)}</div>'


def recs_spot_html(ana: dict, view: Optional[dict],
                   decision_summary: Optional[dict]) -> str:
    """盘口倾向区块（2026-08-16 修复）：执行候选标记只来自 Stage 7 的
    CANDIDATE contract（candidate_contracts），绝不因 match 级 verdict
    给所有模型方向打 executable。"""
    contracts = (decision_summary or {}).get('candidate_contracts') or []
    has_exec = bool(contracts)
    title = ('执行候选（Stage 7 判定通过）' if has_exec
             else '模型盘口倾向（非执行信号）')
    note = '' if has_exec else ('<p class="muted" style="margin-top:6px">'
                                '非执行信号：仅供参考模型对当前盘口的方向偏好，'
                                '未经 Stage 7 决策放行。</p>')
    return (f'<div class="spot"><h3>{title}</h3>'
            f'{recs_html(ana, view, executable_contracts=contracts)}'
            f'{note}</div>')


def top_scores(model: dict) -> list[tuple[str, float]]:

    matrix = model.get("score_matrix")

    if not matrix:

        return []

    scores = []

    for i, row in enumerate(matrix):

        for j, p in enumerate(row):

            if p and p > 0.01:

                scores.append((f"{i}-{j}", p))

    scores.sort(key=lambda x: -x[1])

    return scores[:6]







def score_chips_html(model: dict) -> str:

    scores = top_scores(model)

    if not scores:

        return '<span class="muted">无比分矩阵数据</span>'

    chips = []

    for idx, (score, p) in enumerate(scores):

        hot = ' hot' if idx == 0 else ""

        chips.append(f'<span class="score-chip{hot}">{esc(score)} '

                     f'<b class="num">{_pct(p)}</b></span>')

    return f'<div class="score-chips">{"".join(chips)}</div>'







def divergence_html(d: Optional[dict]) -> str:

    """公司分歧可读化（修复 dict 文本乱码）。"""

    if not d or d.get("unavailable"):

        return "—"

    parts = []

    if "1x2_home_prob" in d:

        parts.append(f"1X2 主胜 {_fnum(d['1x2_home_prob'], 4)}")

    if "asian_line" in d:

        parts.append(f"亚盘盘口 {_fnum(d['asian_line'], 3)}")

    if "overdown_total" in d:

        parts.append(f"大小球盘口 {_fnum(d['overdown_total'], 3)}")

    return " · ".join(parts) if parts else "—"







def ev_spotlight(view: dict, ana: Optional[dict] = None) -> str:

    best = (view or {}).get("best_ev")

    if not best:

        return ('<div class="spot empty"><h3>EV 聚焦</h3>'

                '<div class="big">暂无正 EV 候选</div>'

                '<div class="muted" style="margin-top:4px">No actionable positive EV</div></div>')

    q = best.get("quote") or {}

    odds = q.get("odds") if best.get("market_type") == "1x2" else q.get("water")

    ev = best.get("ev") or 0

    ev_pct = f"+{ev * 100:.1f}%"

    fair = best.get("fair")   # aggregate 已按 1/P_model（1X2）或 P_lose/P_win（盘口水位）计算

    fair_label = "公平赔率" if best.get("market_type") == "1x2" else "公平水位"

    sel_cn = {"home": "主胜", "draw": "平局", "away": "客胜",

              "home_cover": "主队赢盘", "away_cover": "客队赢盘",

              "over": "大球", "under": "小球"}.get(

                  best.get("selection") or "", best.get("selection") or "")

    src = {"CANDIDATE": "候选信号", "WAIT": "等待确认"}.get(

        (view or {}).get("best_ev_source"), "")



    # EV 来源说明：模型 vs 市场概率 + 差距（让用户看到 EV 是"小差距 × 高赔率"的放大）

    prob_note = ""

    if ana and best.get("selection") in ("home", "draw", "away"):

        p = (ana.get("model") or {}).get("p_1x2")

        pm = ((ana.get("market") or {}).get("current_market") or {}).get("p_market")

        k = {"home": 0, "draw": 1, "away": 2}[best["selection"]]

        if p and pm and pm[k] is not None:

            edge = (p[k] - pm[k]) * 100

            cls = "pos" if edge >= 0 else "neg"

            sign = "+" if edge >= 0 else ""

            prob_note = (f'<div class="muted" style="margin-top:6px">'

                         f'模型 {_pct(p[k])} vs 市场 {_pct(pm[k])} · '

                         f'差距 <span class="{cls}">{sign}{edge:.1f}pp</span></div>')



    st = (view or {}).get("best_ev_stability")

    st_note = ""

    if st:

        st_cls = {"高": "pos", "中": "warning", "低": "neg"}.get(st["level"], "muted")

        st_note = (f'<div class="muted">信号稳定度 '

                   f'<b class="{st_cls}">{esc(st["level"])}</b>'

                   f'（{st["score"]} 分 · 队伍近况 {esc(st.get("min_games"))} 场 · '

                   f'联赛 {esc(st.get("league_n") or "—")} 场 · '

                   f'方向一致 {"✓" if st.get("direction_agree") else "✗"}）</div>')



    rows = (f'<div class="rows">'

            f'<span class="k">方向</span><span class="v">{esc(sel_cn)}</span>'

            f'<span class="k">市场价</span><span class="v num">{esc(_fnum(odds))}</span>'

            f'<span class="k">{fair_label}</span>'

            f'<span class="v num">{esc(_fnum(fair))}</span>'

            f'<span class="k">EV</span>'

            f'<span class="v num" style="color:var(--positive)">{ev_pct}</span>'

            f'</div>')

    return (f'<div class="spot"><h3>EV 聚焦</h3>'

            f'<div class="big" style="color:var(--positive)">{ev_pct}</div>'

            f'<div class="muted">{esc(best.get("market_type"))} · {esc(sel_cn)}'

            + (f' · {esc(src)}' if src else '') + '</div>'

            f'{rows}{prob_note}{st_note}</div>')







def drawer(title: str, summary: str, body: str, open_default: bool = False) -> str:

    return (f'<details class="drawer{" open" if open_default else ""}">'

            f'<summary><span class="dt">{esc(title)}</span>'

            f'<span class="ds">{summary}</span>'

            f'<span class="arrow">▶</span></summary>'

            f'<div class="drawer-body">{body}</div></details>')







def research_summary(rs: Optional[dict], n: Optional[int] = None) -> str:

    """情报调研摘要：显示全部事实（自动换行）+ 来源级别；无情报显示明确状态。"""

    if not rs:

        return '<span class="muted">未搜索（无情报数据）</span>'

    if not rs.get("has_intel"):

        return ('<span class="muted" style="color:var(--warning)">'

                '情报不足（搜索未返回可靠信息）</span>')

    facts = rs.get("facts") or []

    lines = []

    shown = facts if n is None else facts[:n]

    for f in shown:

        src = f.get("source_level") or "unknown"

        verified = "" if f.get("verified") else " <span class='muted'>(来源待核)</span>"

        lines.append(f'<div class="fact-line">'
                     f'<span class="src {esc(src)}">{esc(src)}</span>'
                     f'{fav_chip(f)}'
                     f'{esc(f.get("claim"))}{verified}</div>')

    if not lines:

        return '<span class="muted">无事实情报</span>'

    extra = f'<div class="muted">共 {len(facts)} 条事实</div>' if n is not None else ""

    return "".join(lines) + extra








def _sort_key(m: dict):
    """排序：已联网搜索（有 research）优先 → Candidate 优先 → 信心（EV → 差距）降序。"""
    research_rank = 0 if m.get("research") else 1
    verdict = m["decision_summary"]["verdict"]
    vw = {"CANDIDATE": 0, "WAIT": 1, "SKIP": 2, "NONE": 3}.get(verdict, 3)
    view = m.get("view", {})
    ev = (view.get("best_ev") or {}).get("ev") or 0
    edge = view.get("max_edge_pp") or 0
    return (research_rank, vw, -ev, -edge)


def market_compact(ana: dict, view: Optional[dict] = None) -> str:
    """卡片左侧紧凑市场信息：1X2 文字 + 让球 + 大小球（精确结算，禁止 nearest 冒充）。"""
    model = ana.get("model") or {}
    market = ana.get("market") or {}
    lines = []
    ml = (view or {}).get("market_lines") or {}

    # 1X2（模型/市场各一行，同样式）
    p = model.get("p_1x2")
    cm = market.get("current_market") or {}
    pm = cm.get("p_market")
    if p:
        lines.append(("模型", " / ".join(f"{_SIDES_CN[k]} {p[k] * 100:.0f}%"
                                         for k in range(3))))
        if pm:
            lines.append(("市场", " / ".join(f"{_SIDES_CN[k]} {pm[k] * 100:.0f}%"
                                             for k in range(3))))

    # 让球（市场当前线的模型精确结算——aggregate 已按真实盘口线计算）
    ah_cur = ml.get("ah")
    if ah_cur and ah_cur.get("line") is not None:
        line = ah_cur["line"]
        if ah_cur["p_win"] >= ah_cur["p_lose"]:
            side = "主让" if line >= 0 else "主受"
            prob = ah_cur["p_win"]
        else:
            side = "客受" if line >= 0 else "客让"
            prob = ah_cur["p_lose"]
        lines.append(("让球", f"{side} {abs(line):g} · 赢盘 {prob * 100:.0f}%"))
    else:
        lines.append(("让球", '<span class="muted">—</span>'))

    # 大小球（市场当前线精确结算）
    ou_cur = ml.get("ou")
    if ou_cur and ou_cur.get("line") is not None:
        line = ou_cur["line"]
        if ou_cur["p_over"] >= ou_cur["p_under"]:
            lines.append(("大小球", f"大球 {line:g} · {ou_cur['p_over'] * 100:.0f}%"))
        else:
            lines.append(("大小球", f"小球 {line:g} · {ou_cur['p_under'] * 100:.0f}%"))
    else:
        lines.append(("大小球", '<span class="muted">—</span>'))

    if not lines:
        return '<span class="muted">无市场数据</span>'
    cells = "".join(
        f'<div class="mc-row"><span class="mc-k">{esc(k)}</span>'
        f'<span class="mc-v">{v}</span></div>' for k, v in lines)
    return f'<div class="mc">{cells}</div>'


# ═══════════════════════════════════════════════════════════
# 首页 — Daily Match Intelligence Radar
# ═══════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════
# 首页 — 决策控制台（暗色高密度，2026-08-17 重构）
# ═══════════════════════════════════════════════════════════

def render_index(matches: list[dict], cfg: dict) -> str:
    n = len(matches)
    vc = Counter(m["decision_summary"]["verdict"] for m in matches)
    n_cand, n_wait, n_skip = vc["CANDIDATE"], vc["WAIT"], vc["SKIP"]
    n_ev = sum(1 for m in matches if m["view"]["has_positive_ev"])
    n_risk = sum(1 for m in matches if m["view"]["high_risk"])

    kpis = (
        f'<div class="kpi main"><div class="label">候选</div>'
        f'<div class="value num">{n_cand}</div><div class="sub">值得关注</div></div>'
        f'<div class="kpi norm warn"><div class="label">等待</div>'
        f'<div class="value num">{n_wait}</div><div class="sub">等待信息</div></div>'
        f'<div class="kpi norm danger"><div class="label">跳过</div>'
        f'<div class="value num">{n_skip}</div><div class="sub">无参与价值</div></div>'
        f'<div class="kpi norm ev"><div class="label">正 EV</div>'
        f'<div class="value num">{n_ev}</div><div class="sub">有正 EV 场次</div></div>'
        f'<div class="kpi norm danger"><div class="label">高风险</div>'
        f'<div class="value num">{n_risk}</div><div class="sub">关键风险</div></div>'
        f'<div class="kpi norm"><div class="label">比赛</div>'
        f'<div class="value num">{n}</div><div class="sub">今日场次</div></div>')

    # ── 精选下注面板（Bet Slip，2026-08-16 重构：一眼看出如何下注）──
    # 质量线制：score ≥ shortlist_min_score（★★ 级）全部入选——
    # 数量随当天质量动态浮动；max_size 仅防极端爆炸；无达标时空态。
    min_score = float(cfg.get("shortlist_min_score", 60))
    max_size = int(cfg.get("shortlist_max_size", 20))
    sl_list = [m for m in matches if (m.get("shortlist") or {}).get("score", -1) >= min_score]
    # 2026-08-18：排序 = base_stars DESC → base_score DESC → market_quality DESC
    # （不根据 research 正负重排——量化结果唯一真相源）
    def _sl_key(m):
        sl = m.get("shortlist") or {}
        mq = (sl.get("score_components") or {}).get("market_quality", 0.0)
        return (-(int(sl.get("base_stars") or 0)), -(sl.get("base_score") or 0.0), -mq)
    sl_list.sort(key=_sl_key)
    sl_list = sl_list[:max_size]
    shortlist_html = ""
    _MT_CN = {"1x2": "1X2", "ah": "让球", "ou": "大小球"}
    _DIR_CN = {"home": "主胜", "draw": "平局", "away": "客胜",
               "home_cover": "主让", "away_cover": "客让",
               "over": "大球", "under": "小球"}
    _DIR_CLS = {"home": "d-home", "away": "d-away", "draw": "d-draw",
                "home_cover": "d-ah", "away_cover": "d-ah",
                "over": "d-ou", "under": "d-ou"}
    if sl_list:
        rows = []
        for m in sl_list:
            sl = m["shortlist"]
            ana = m["analysis"]
            price = sl.get("price")
            price_txt = f"@{price:g}" if price is not None else "—"
            mt = _MT_CN.get(sl.get("market_type"), sl.get("market_type") or "")
            sel = sl.get("selection") or ""
            dir_cn = _DIR_CN.get(sel, sel)
            line = sl.get("line")
            line_txt = f" {line:g}" if line is not None else ""
            dcls = _DIR_CLS.get(sel, "d-home")
            ev_txt = f"EV +{sl['ev'] * 100:.1f}%" if sl.get("ev") is not None else "EV —"
            stars = sl.get("stars") or "★"
            rank_cls = "s3" if stars.startswith("★★★") else ("s2" if stars.startswith("★★") else "s1")
            # 2026-08-18：卡片字段 = 量化唯一真相源（base_score/base_stars/
            # score_components）+ 三状态独立展示（Quant Rating / Execution /
            # Research）。联网内容只作 annotation 展示，不参与评级措辞。
            comps = sl.get("score_components") or {}
            diag = sl.get("diagnostics") or {}
            # 2026-08-18 优化：卡片信息全中文化、分列对齐、去除冗余
            comps = sl.get("score_components") or {}
            diag = sl.get("diagnostics") or {}
            mq_txt = f"{comps.get('market_quality', 0.0):.0f}/20"
            cr_txt = f"{comps.get('competition_reliability', 0.0):.0f}/10"
            ev_lb = diag.get("ev_lower_bound")
            ev_lb_txt = (f"{ev_lb * 100:.1f}%" if ev_lb is not None else "—")
            p_model = sl.get("p_model")
            pm_txt = f"{p_model * 100:.0f}%" if p_model is not None else "—"
            edge = diag.get("edge_pp")
            edge_txt = f"{edge:+.1f}pp" if edge is not None else "—"
            odds_v = sl.get("price")
            imp_txt = "—"
            if odds_v and odds_v > 0:
                # AH/OU 报价是 water（亚洲水钱）：隐含 = 1/(1+water)；1x2 直接 1/odds
                if sl.get("market_type") == "1x2" and odds_v > 1:
                    imp_txt = f"{100.0 / odds_v:.0f}%"
                elif sl.get("market_type") != "1x2":
                    imp_txt = f"{100.0 / (1.0 + odds_v):.0f}%"
            # 执行状态（中文）：量化产物 + decision 判定
            executable = (sl.get("base_stars") is not None
                          and m.get("decision_summary", {}).get("verdict") == "CANDIDATE")
            exe_txt = "✅ 可执行" if executable else "⏸ 等待"
            exe_cls = "ok" if executable else "warn"
            # 联网状态（annotation，独立展示，不参与评级）
            rstat = "待联网"
            for d in m.get("decisions") or []:
                if d.get("is_executable"):
                    rstat = {"COMPLETE": "已完成", "FAILED": "搜索失败",
                             "NOT_REQUIRED": "无需联网",
                             "PENDING": "待联网"}.get(
                        d.get("research_status") or "PENDING", "待联网")
                    break
            ko_raw = ana.get("kickoff")
            ko_txt = ""
            if ko_raw and len(str(ko_raw)) >= 16:
                try:
                    ko_txt = f"· {str(ko_raw)[5:16]}"
                except (TypeError, IndexError):
                    ko_txt = ""
            rows.append(
                f'<a class="bet-row {rank_cls}" href="detail_{esc(m["match_id"])}.html">'
                f'<span class="bet-stars">{esc(stars)}</span>'
                f'<span class="bet-league" title="{esc(ana.get("league_name"))}">'
                f'{esc(ana.get("league_name"))} <em class="bet-ko">{esc(ko_txt)}</em></span>'
                f'<span class="bet-teams">{esc(ana.get("home_team"))} '
                f'<span class="vs">vs</span> {esc(ana.get("away_team"))}</span>'
                f'<span class="bet-action"><span class="dir {dcls}">'
                f'{esc(mt)} {esc(dir_cn)}{esc(line_txt)}</span>'
                f'<span class="odds">{price_txt}</span></span>'
                f'<span class="bet-ev">{ev_txt}</span>'
                f'<span class="bet-detail">'
                f'<span class="det-cell"><i>模型</i><b>{esc(pm_txt)}</b></span>'
                f'<span class="det-cell"><i>隐含</i><b>{esc(imp_txt)}</b></span>'
                f'<span class="det-cell"><i>胜率差</i><b>{esc(edge_txt)}</b></span>'
                f'<span class="det-cell"><i>EV下界</i><b>{esc(ev_lb_txt)}</b></span>'
                f'<span class="det-cell"><i>评分</i><b>{sl.get("base_score", 0.0):.1f}</b></span>'
                f'<span class="det-cell"><i>市场</i><b>{esc(mq_txt)}</b></span>'
                f'<span class="det-cell"><i>赛事</i><b>{esc(cr_txt)}</b></span>'
                f'<span class="det-cell det-status"><span class="st-exec {exe_cls}">'
                f'{exe_txt}</span><span class="st-research">联网：{esc(rstat)}</span>'
                f'</span></span>'
                f'<span class="bet-go">→</span></a>')
        shortlist_html = (
            f'<section class="betslip"><div class="betslip-head">'
            f'<h2>🎯 精选下注面板</h2>'
            f'<span class="sub">今日达标 {len(sl_list)} 场 · 质量线 {min_score:.0f} 分 ★★ 起'
            f' · 数量随质量浮动</span>'
            f'<span class="act">点击任意行查看完整报告</span></div>'
            f'{"".join(rows)}</section>')
    else:
        shortlist_html = (
            f'<section class="betslip"><div class="betslip-head">'
            f'<h2 style="color:var(--muted)">🎯 精选下注面板</h2>'
            f'<span class="sub">今日无达标精选（质量线 {min_score:.0f} 分）——'
            f'宁缺毋滥，建议等待更有把握的比赛</span></div></section>')

    filters = (
        f'<div class="filterbar">'
        f'<input id="q" class="search" type="search" placeholder="搜索球队 / 联赛…">'
        f'<button class="chip active" data-filter="all">全部</button>'
        f'<button class="chip" data-filter="candidate">候选<span class="cnt">{n_cand}'
        f'</span></button>'
        f'<button class="chip" data-filter="wait">等待<span class="cnt">{n_wait}'
        f'</span></button>'
        f'<button class="chip" data-filter="skip">跳过<span class="cnt">{n_skip}'
        f'</span></button>'
        f'<button class="chip" data-filter="ev">正 EV<span class="cnt">{n_ev}'
        f'</span></button>'
        f'<button class="chip" data-filter="edge">高差距</button>'
        f'<button class="chip" data-filter="risk">高风险<span class="cnt">{n_risk}'
        f'</span></button>'
        f'<span id="result-count" class="muted" style="margin-left:auto"></span>'
        f'</div>')

    cards = []
    for m in sorted(matches, key=_sort_key):
        ana = m["analysis"]
        model = ana.get("model") or {}
        market = ana.get("market") or {}
        view = m.get("view", {})
        verdict = m["decision_summary"]["verdict"]
        reasons = m["decision_summary"]["reasons"]
        best_ev = view.get("best_ev")
        hl = ' hl-candidate' if verdict == "CANDIDATE" else ""
        # 情报状态轻量标记（首页卡片头）：情报缺失 / 已调研 / 关键伤情风险
        info_chips_home = ""
        if m["decision_summary"].get("research_gap"):
            info_chips_home += ('<span class="risk-chip warning" '
                                'title="未搜索到可靠情报">情报缺失</span>')
        elif m.get("research"):
            info_chips_home += ('<span class="risk-chip info" '
                                'title="已完成联网情报调研">已调研</span>')
        if m["decision_summary"].get("key_risks"):
            info_chips_home += ('<span class="risk-chip danger" '
                                'title="存在伤情/停赛/缺席等关键风险">关键风险</span>')

        ev_html = ""
        if best_ev:
            ev_pct = f"+{best_ev['ev'] * 100:.1f}%"
            sel_cn = {"home": "主胜", "draw": "平局", "away": "客胜"}.get(
                best_ev.get("selection") or "", best_ev.get("selection") or "")
            ev_html = f'<span class="ev-tag">EV {ev_pct} · {esc(sel_cn)}</span>'
        else:
            ev_html = '<span class="ev-none">暂无正 EV</span>'

        # 右侧高密度信息：1X2 文字 + 让球 + 大小球 + BTTS
        compact = market_compact(ana, view)

        # 内嵌抽屉（简版详情：推荐 + Top 比分 + EV + 完整链接；风险已在面板）
        body_inner = (
            f'<div class="grid2">'
            f'{recs_spot_html(ana, view, m.get('decision_summary'))}'
            f'<div class="spot"><h3>最可能比分</h3>{score_chips_html(model)}</div>'
            f'</div>'
            f'<div style="margin-top:10px">{ev_spotlight(view, ana)}</div>'
            f'<p style="margin:10px 0 0"><a class="chip btn" '
            f'href="detail_{esc(m["match_id"])}.html">查看完整报告 →</a></p>')

        # 右侧信息面板：最可能比分 Top6 + 双方进球 + 稳定度
        top6 = top_scores(model)[:6]
        if top6:
            score_html = '<div class="score-chips">' + "".join(
                f'<span class="score-chip{(" hot" if i == 0 else "")}">{esc(s)} '
                f'<b class="num">{_pct(p)}</b></span>'
                for i, (s, p) in enumerate(top6)) + '</div>'
        else:
            score_html = '<span class="dim">无比分数据</span>'
        btts_html = ""
        if model.get("btts") is not None:
            btts_html = (f'<div class="p-row"><span class="p-k">双方进球</span>'
                         f'<span class="p-v">BTTS {model["btts"] * 100:.0f}%</span>'
                         f'</div>')
        # 信号稳定度（best_ev 的可靠性评分）
        st_html = ""
        st = view.get("best_ev_stability")
        if st:
            st_cls = {"高": "pos", "中": "warning", "低": "neg"}.get(st["level"], "muted")
            st_html = (f'<div class="p-row"><span class="p-k">稳定度</span>'
                       f'<span class="p-v"><b class="{st_cls}">{esc(st["level"])}</b>'
                       f'（{st["score"]} 分 · 队伍近况 {esc(st.get("min_games"))} 场 · '
                       f'联赛 {esc(st.get("league_n") or "—")} 场 · '
                       f'方向一致 {"✓" if st.get("direction_agree") else "✗"}）</span>'
                       f'</div>')
        panel = (
            f'<div class="mcard-panel">'
            f'<div class="p-row"><span class="p-k">最可能比分</span>'
            f'<span class="p-v">{score_html}</span></div>'
            f'{btts_html}'
            f'{st_html}'
            f'</div>')

        # 情报调研全宽置底
        research_row = (
            f'<div class="mcard-research"><div class="p-row">'
            f'<span class="p-k">情报调研</span>'
            f'<span class="p-v">{research_summary(m.get("research"))}</span>'
            f'</div></div>')

        cards.append(
            f'<div class="mcard{hl}" data-decision="{esc(verdict)}" '
            f'data-ev="{"1" if view.get("has_positive_ev") else "0"}" '
            f'data-edge="{esc(view.get("max_edge_pp") or 0)}" '
            f'data-risk="{"1" if view.get("high_risk") else "0"}" '
            f'data-teams="{esc(f"{ana.get("home_team")} {ana.get("away_team")}")}" '
            f'data-league="{esc(ana.get("league_name") or "")}">'
            f'<div class="mcard-main">'
            f'<div class="mcard-head"><span class="mcard-teams">'
            f'{esc(ana.get("home_team"))} <span class="vs">vs</span> '
            f'{esc(ana.get("away_team"))}</span>{decision_badge(verdict)}'
            f'{info_chips_home}</div>'
            f'<div class="mcard-meta">{esc(ana.get("league_name"))} · '
            f'开赛 {esc(ana.get("kickoff"))} · 比赛ID {esc(m["match_id"])}</div>'
            f'<div class="mcard-cols">'
            f'<div class="mcard-info">{compact}</div>'
            f'{panel}'
            f'</div>'
            f'</div>'
            f'{research_row}'
            f'<div class="mcard-foot">'
            f'<div>{ev_html}{risk_chips(reasons[:2])}</div>'
            f'<button class="chip btn btn-detail">展开详情</button>'
            f'</div>'
            f'<div class="mcard-body">{body_inner}</div>'
            f'</div>')

    content = (f'<section class="kpis">{kpis}</section>{shortlist_html}{filters}'
               + ("".join(cards) if cards
                  else '<div class="empty-state">没有可渲染的比赛</div>'))
    return _page("足球量化决策终端 — 今日雷达", content, index=True)


def _kv_table(pairs: list[tuple[str, Any]]) -> str:
    cells = "".join(
        f"<tr><th>{esc(k)}</th><td>{esc(v) if v is not None else '—'}</td></tr>"
        for k, v in pairs)
    return f'<div class="table-wrap"><table class="dt">{cells}</table></div>'


# 2026-08-18：硬门槛中文名（渲染层显示翻译；量化产物字段不变）
_GATE_CN = {"decision_executable": "决策可执行",
            "competition_validated": "赛事已验证",
            "model_validated": "模型样本充足",
            "quote_fresh": "报价新鲜",
            "quote_not_isolated": "报价非孤立",
            "quote_not_outlier": "报价非离群",
            "bookmaker_support": "书商支持",
            "ev_lower_bound_positive": "EV下界>0",
            "stability_ok": "稳定性达标",
            "divergence_safe": "分歧安全",
            "data_fresh": "数据新鲜"}


def _translate_reason(text: str) -> str:
    """渲染层翻译 decision_reason 中的硬门槛英文名（只改显示，不改产物）。"""
    out = text
    for en, cn in _GATE_CN.items():
        out = out.replace(en, cn)
    return out


def _quant_diag_html(m: dict) -> str:
    """量化诊断（2026-08-18）：score_components / hard_gates / diagnostics。

    只展示 Stage 7B 已生成的量化结果（读取 base_score/base_stars/
    score_components/hard_gates/diagnostics）——不重算任何值。
    回答"为什么不是三星"：失败硬门槛显式列出。
    """
    sl = m.get("shortlist") or {}
    if not sl:
        return ""
    comps = sl.get("score_components") or {}
    gates = sl.get("hard_gates") or {}
    diag = sl.get("diagnostics") or {}
    _CN = {"calibrated_probability_reliability": "校准概率",
           "ev_robustness": "EV稳健",
           "market_quality": "市场质量",
           "model_stability": "稳定性",
           "competition_reliability": "赛事可靠",
           "edge_plausibility": "胜率差可信"}

    rows = "".join(
        f'<div class="qdiag-row"><span>{_CN.get(k, k)}</span>'
        f'<span class="qdiag-val">{v:.1f}</span></div>'
        for k, v in comps.items() if isinstance(v, (int, float)))
    total = sl.get("base_score", 0.0)
    rows += (f'<div class="qdiag-row total"><span>合计</span>'
             f'<span class="qdiag-val">{total:.1f}</span></div>')
    gate_rows = []
    for g, info in gates.items():
        ok = bool(info.get("passed"))
        mark = "通过" if ok else "未过"
        cls = "pass" if ok else "fail"
        gate_rows.append(
            f'<div class="qdiag-gate {cls}"><span>{esc(_GATE_CN.get(g, g))}</span>'
            f'<span>{mark}</span></div>')
    fail_gates = [g for g, v in gates.items() if not v.get("passed")]
    why = ""
    if fail_gates:
        why = (f'<div class="qdiag-why">非三星原因（硬门槛未过）：'
               f'{esc(", ".join(_GATE_CN.get(g, g) for g in fail_gates))}</div>')
    elif int(sl.get("base_stars") or 0) == 3:
        why = '<div class="qdiag-why pass">三星硬门槛全部通过</div>'
    return (
        f'<section class="quant-diag"><div class="qdiag-head">量化诊断'
        f'<span class="muted">（Stage 7B 生成，渲染层只读）</span></div>'
        f'<div class="qdiag-cols">'
        f'<div class="qdiag-col"><h4>评分组件</h4>{rows}</div>'
        f'<div class="qdiag-col"><h4>硬门槛</h4>{"".join(gate_rows)}</div>'
        f'</div>{why}</section>')


def render_detail(m: dict) -> str:
    ana = m["analysis"]
    model = ana.get("model") or {}
    market = ana.get("market") or {}
    view = m.get("view", {})
    ds = m["decision_summary"]
    verdict = ds["verdict"]

    p_model = model.get("p_1x2")
    p_market = (market.get("current_market") or {}).get("p_market")
    mm = (mm_component(p_model, p_market) if p_model else
          '<div class="empty-state">无模型数据</div>')

    # Edge 摘要
    edge_note = ""
    if p_model and p_market:
        edges = [(k, (p_model[k] - p_market[k]) * 100) for k in range(3)
                 if p_market[k] is not None]
        if edges:
            k, e = max(edges, key=lambda x: abs(x[1]))
            cls = "pos" if e >= 0 else "neg"
            sign = "+" if e >= 0 else ""
            edge_note = (f'<div class="ds">最大分歧 <b class="{cls}">{sign}{e:.1f}%</b>'
                         f' → {_SIDES_CN[k]}</div>')

    risk_block = ('<div class="spot"><h3>风险</h3>'
                  + (risk_chips(ds["reasons"]) or '<span class="muted">无明显风险</span>')
                  + '</div>')

    narrative = _DECISION_HINT.get(verdict, "")

    # 下注建议大卡（2026-08-16 重构：精选场次最顶部直接给出"买什么"）
    bet_card = ""
    sl = m.get("shortlist")
    if sl:
        _D2 = {"home": "主胜", "away": "客胜", "draw": "平局",
               "home_cover": "主让", "away_cover": "客让",
               "over": "大球", "under": "小球"}
        _M2 = {"1x2": "1X2", "ah": "让球", "ou": "大小球"}
        _C2 = {"home": "d-home", "away": "d-away", "draw": "d-draw",
               "home_cover": "d-ah", "away_cover": "d-ah",
               "over": "d-ou", "under": "d-ou"}
        price = sl.get("price")
        price_txt = f"@{price:g}" if price is not None else "—"
        sel = sl.get("selection") or ""
        line = sl.get("line")
        line_txt = f" {line:g}" if line is not None else ""
        ev_txt = f"+{sl['ev'] * 100:.1f}%" if sl.get("ev") is not None else "—"
        bet_card = (
            f'<section class="bet-hero">'
            f'<div class="bet-hero-label">🎯 下注建议'
            f'<span class="bet-hero-stars">{esc(sl.get("stars") or "★")}</span></div>'
            f'<div class="bet-hero-main">'
            f'<span class="dir {_C2.get(sel, "d-home")}">{esc(_M2.get(sl.get("market_type"), ""))} '
            f'{esc(_D2.get(sel, sel))}{esc(line_txt)}</span>'
            f'<span class="odds">{price_txt}</span>'
            f'<span class="ev">EV {ev_txt}</span></div>'
            f'<div class="bet-hero-reason">{esc(_translate_reason(sl.get("reason") or ""))}</div>'
            f'</section>')

    hero = (
        f'<section class="dhero">'
        f'<div class="dhero-left">'
        f'<div class="teams">{esc(ana.get("home_team"))} <span class="vs">vs</span> '
        f'{esc(ana.get("away_team"))}</div>'
        f'<div class="meta">{esc(ana.get("league_name"))} · '
        f'开赛 {esc(ana.get("kickoff"))}</div>'
        f'<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">'
        f'{decision_badge(verdict)}'
        f'<span class="muted">{"、".join(ds["reasons"]) or "无原因"}</span></div>'
        f'<div class="narrative">本场判定：{esc(narrative or "暂无决策")}。'
        f'下方为信号与证据。</div>'
        f'</div>'
        f'<div class="dhero-right">{ev_spotlight(view, ana)}{risk_block}</div>'
        f'</section>')

    signal = (f'<section class="spot" style="margin-bottom:10px">'
              f'<h3>模型 vs 市场</h3>{mm}{edge_note}</section>')

    # 推荐 + Top 比分
    recs_spot = (f'<section class="spot" style="margin-bottom:10px">'
                 f'{recs_spot_html(ana, view, m.get('decision_summary'))}</section>')
    scores_spot = (f'<section class="spot" style="margin-bottom:10px">'
                   f'<h3>最可能比分</h3>{score_chips_html(model)}</section>')

    # Model 情报（默认展开）
    lam = model.get("lambda") or {}
    model_body = _kv_table([
        ("λ 主队 / 客队", f"{esc(lam.get('lam_home'))} / {esc(lam.get('lam_away'))}"),
        ("1X2（主 / 平 / 客）", " / ".join(_pct(x) for x in p_model) if p_model else "—"),
        ("双方进球 BTTS", _pct(model.get("btts"))),
        ("模型来源", (model.get("sources") or {}).get("model")),
        ("概率来源", (model.get("sources") or {}).get("provenance")),
    ])
    ou = model.get("ou")
    if ou:
        rows = "".join(
            f"<tr><th>{esc(line)}</th><td class='num'>{_pct(v.get('p_over'))}</td>"
            f"<td class='num'>{_pct(v.get('p_under'))}</td></tr>"
            for line, v in ou.items())
        model_body += (f'<div class="table-wrap"><table class="dt">'
                       f"<tr><th>大小球线</th><th class='num'>大球</th>"
                       f"<th class='num'>小球</th></tr>{rows}</table></div>")
    ah = model.get("ah_settlement")
    if ah:
        rows = "".join(
            f"<tr><th>{esc(a.get('line'))}</th><td class='num'>{_pct(a.get('p_win'))}</td>"
            f"<td class='num'>{_pct(a.get('p_push'))}</td>"
            f"<td class='num'>{_pct(a.get('p_lose'))}</td></tr>" for a in ah)
        model_body += (f'<div class="table-wrap"><table class="dt">'
                       f"<tr><th>让球盘</th><th class='num'>赢盘</th>"
                       f"<th class='num'>走水</th><th class='num'>输盘</th></tr>"
                       f"{rows}</table></div>")
    matrix = model.get("score_matrix")
    if matrix:
        header = "<th>主\\客</th>" + "".join(
            f"<th class='num'>{j}</th>" for j in range(len(matrix[0])))
        mrows = "".join(
            f"<tr><th>{i}</th>" + "".join(
                f"<td class='num'>{_pct(matrix[i][j])}</td>"
                for j in range(len(matrix[i]))) + "</tr>"
            for i in range(len(matrix)))
        model_body += (f'<div class="table-wrap"><table class="dt">{header}'
                       f"{mrows}</table></div>")
    ms = model.get("sources") or {}
    model_drawer = drawer("模型情报",
                          f'<span class="muted">{esc(ms.get("model"))}</span>',
                          model_body, open_default=True)

    # 市场情报（默认展开）
    cm = market.get("current_market")
    mkt_body = ""
    if cm and not cm.get("unavailable"):
        mkt_body += _kv_table([
            ("市场概率（主 / 平 / 客）",
             " / ".join(_pct(x) for x in cm.get("p_market", []))),
            ("抽水 Overround", _fnum(cm.get("overround"), 3)),
            ("公司分歧度", _fnum(cm.get("dispersion"), 4)),
            ("公司数", cm.get("n_companies")),
        ])
    mv = market.get("movement_1x2")
    if mv and not mv.get("unavailable"):
        mkt_body += _kv_table([
            ("主胜 / 平局 / 客胜变动(pp)",
             f"{_fnum(mv.get('home_probability_delta_pp'), 2)} / "
             f"{_fnum(mv.get('draw_probability_delta_pp'), 2)} / "
             f"{_fnum(mv.get('away_probability_delta_pp'), 2)}"),
        ])
    ah_m = market.get("asian_handicap")
    if ah_m and not ah_m.get("unavailable"):
        mkt_body += _kv_table([
            ("亚盘初盘 → 即时",
             f"{esc(ah_m.get('open_line'))} → {esc(ah_m.get('current_line'))}"),
            ("盘口变动 / 主水 / 客水",
             f"{_fnum(ah_m.get('line_delta'), 2)} / "
             f"{_fnum(ah_m.get('home_price_delta'), 3)} / "
             f"{_fnum(ah_m.get('away_price_delta'), 3)}"),
        ])
    od = market.get("overdown")
    if od and not od.get("unavailable"):
        mkt_body += _kv_table([
            ("大小球初盘 → 即时",
             f"{esc(od.get('open_total'))} → {esc(od.get('current_total'))}"),
            ("盘口变动 / 大水 / 小水",
             f"{_fnum(od.get('total_delta'), 2)} / "
             f"{_fnum(od.get('over_price_delta'), 3)} / "
             f"{_fnum(od.get('under_price_delta'), 3)}"),
        ])
    ms1 = (market.get("movement_structure") or {}).get("1x2")
    if ms1 and not ms1.get("unavailable"):
        mkt_body += _kv_table([
            ("1X2 轨迹速度(pp/h)", _fnum(ms1.get("velocity_pph"), 2)),
            ("反转次数 / 波动率",
             f"{esc(ms1.get('reversal_count'))} / {_fnum(ms1.get('volatility'), 4)}"),
        ])
    xm = market.get("cross_market")
    if xm and not xm.get("unavailable"):
        mkt_body += _kv_table([
            ("1X2↔亚盘 对齐(pp)", _fnum(xm.get("alignment_1x2_ah_pp"), 2)),
            ("1X2↔大小球 对齐(pp)", _fnum(xm.get("alignment_1x2_ou_pp"), 2)),
            ("亚盘↔大小球 对齐(pp)", _fnum(xm.get("alignment_ah_ou_pp"), 2)),
            ("公司分歧", divergence_html(xm.get("bookmaker_divergence"))),
        ])
    market_drawer = drawer("市场情报",
                           f'<span class="muted">'
                           f'{esc((cm or {}).get("n_companies") or "—")} 家公司</span>',
                           mkt_body or '<div class="empty-state">市场数据不足</div>',
                           open_default=True)

    # EV 计算（默认展开）
    vals = m.get("value", [])
    if vals:
        def _price(v):
            q = v.get("executable_quote") or {}
            return q.get("odds") or q.get("water")

        sel_cn_map = {"home": "主胜", "draw": "平局", "away": "客胜",
                      "home_cover": "主队赢盘", "away_cover": "客队赢盘",
                      "over": "大球", "under": "小球"}
        st_cls_map = {"高": "pos", "中": "warning", "低": "neg", None: "muted"}
        rows = "".join(
            f"<tr><th>{esc(v.get('market_type'))}</th>"
            f"<th>{esc(sel_cn_map.get(v.get('selection') or '', v.get('selection') or ''))}</th>"
            f"<td class='num'>{esc(v.get('line'))}</td>"
            f"<td class='num'>{_pct(v.get('p_model'))}</td>"
            f"<td class='num'>{_fnum(v.get('edge_pp'), 2)}</td>"
            f"<td class='num' style='color:var(--positive)'>{_fnum(v.get('ev'), 4)}</td>"
            f"<td class='num'>{esc(v.get('stability') or '—')}</td>"
            f"<td>{esc((v.get('executable_quote') or {}).get('bookmaker'))}</td>"
            f"<td class='num'>{esc(_fnum(_price(v)))}</td></tr>"
            for v in vals[:100])
        ev_body = (f'<div class="table-wrap"><table class="dt">'
                   f"<tr><th>类型</th><th>方向</th><th class='num'>盘口</th>"
                   f"<th class='num'>模型概率</th><th class='num'>差距(pp)</th>"
                   f"<th class='num'>EV</th><th>稳定度</th><th>公司</th>"
                   f"<th class='num'>价格</th></tr>"
                   f"{rows}</table></div>"
                   f'<p class="muted">共 {len(vals)} 条候选，显示前 100 条 · '
                   f'稳定度=队伍近况场次/联赛基线/方向一致/概率区间综合评分；「队伍近况 N 场」= 主客队截至赛前已完赛近况场次（ContextEngine 窗口统计，与模型 W10 同口径，非模型训练样本量）</p>')
    else:
        ev_body = '<div class="empty-state">暂无正 EV 候选</div>'
    best_ev = view.get("best_ev") or {}
    ev_drawer = drawer("EV 计算",
                       '<span class="ev-tag">' +
                       (f"最佳 {_fnum(best_ev.get('ev'), 4)}" if best_ev else "无正 EV")
                       + '</span>',
                       ev_body, open_default=True)

    # 背景上下文（默认收起）
    ctx = ana.get("context") or {}
    ctx_body = ""
    if ctx.get("league"):
        lg = ctx["league"]
        ctx_body += _kv_table([
            ("场均进球（主 / 客）",
             f"{_fnum(lg.get('avg_home_goals'), 2)} / {_fnum(lg.get('avg_away_goals'), 2)}"),
            ("主胜 / 平 / 客胜率",
             f"{_pct(lg.get('home_win_rate'))} / {_pct(lg.get('draw_rate'))} / "
             f"{_pct(lg.get('away_win_rate'))}"),
            ("大球 2.5 率", _pct(lg.get('over25_rate'))),
            ("主场优势(pp)", _fnum(ctx.get("home_advantage_pp"), 2)),
        ])
    for side in ("home", "away"):
        sv = (ctx.get("teams") or {}).get(side) or {}
        if sv:
            ctx_body += _kv_table([
                (f"{side} 近况场次", sv.get("n_games")),
                ("进攻 / 防守", f"{_fnum(sv.get('attack'), 2)} / "
                                f"{_fnum(sv.get('defence'), 2)}"),
                ("状态(得分率)", _pct(sv.get("form")) if sv.get("form") is not None else "—"),
                ("主场偏好", _fnum(sv.get("home_bias"), 2)),
                ("场均总进球", _fnum(sv.get("goal_volume"), 2)),
                ("平局倾向", _pct(sv.get("draw_tendency"))),
            ])
    ctx_drawer = drawer("背景上下文",
                        '<span class="muted">联赛基线 · 球队风格</span>',
                        ctx_body or '<div class="empty-state">无上下文数据</div>')

    # 情报调研（默认收起）
    rs = m.get("research")
    if rs:
        facts = "".join(
            f"<li>{fav_chip(f)}{esc(f.get('claim'))} "
            f"<span class='src {esc(f.get('source_level'))}'>{esc(f.get('source_level'))}"
            f"</span><span class='muted'>{esc(f.get('source'))}</span>"
            + ("" if f.get("verified") else " <span class='muted'>(来源待核)</span>")
            + "</li>" for f in rs.get("facts", []))
        risks_rs = "".join(
            f"<li><span class='risk-chip warning'>{esc(r.get('type'))}</span> "
            f"{esc(r.get('detail'))}</li>" for r in rs.get("risks", [])) \
            or "<li>无</li>"
        unc = "".join(f"<li>{esc(u)}</li>" for u in rs.get("uncertainties", [])) \
            or "<li>无</li>"
        rs_body = (f"<h3 style='font-size:12px;color:var(--muted);margin:10px 0 4px'>"
                   f"事实清单</h3><ul class='facts'>{facts}</ul>"
                   f"<h3 style='font-size:12px;color:var(--muted);margin:10px 0 4px'>"
                   f"风险</h3><ul class='facts'>{risks_rs}</ul>"
                   f"<h3 style='font-size:12px;color:var(--muted);margin:10px 0 4px'>"
                   f"不确定性</h3><ul class='facts'>{unc}</ul>"
                   f'<p class="muted">备注: {esc(rs.get("notes"))}</p>')
    else:
        rs_body = '<div class="empty-state">无情报数据（调研缺失）</div>'
    rs_drawer = drawer("情报调研",
                       '<span class="muted">' +
                       (f"{len(rs.get('facts', []))} 条事实" if rs else "无情报") + '</span>',
                       rs_body)

    # 决策依据（默认展开）
    # 情报状态徽标：research_gap = 未调研/空情报（提示信息缺口，不阻塞）；
    # key_risks = 伤情/阵容关键风险（有则提示，决策不因此等待）
    info_chips = []
    if ds.get("research_gap"):
        info_chips.append('<span class="risk-chip warning" title="未搜索到可靠情报">'
                          '情报缺失</span>')
    elif rs and rs.get("has_intel"):
        info_chips.append('<span class="risk-chip info" title="已完成联网情报调研">'
                          '已调研</span>')
    for kr in ds.get("key_risks", [])[:3]:
        # 情报提示（不阻塞决策）——info 色与决策原因（danger）区分，
        # title 说明完整风险；confirmed=False = agent 声称、无证据（弱化）
        if not isinstance(kr, dict):
            continue   # 旧产物兼容（字符串）
        label = f"{kr.get('type', 'risk')}·{kr.get('detail', '')[:24]}"
        cls = "danger" if kr.get("confirmed") else "info"
        title = (f"情报提示（{kr.get('type')}: {kr.get('detail')}）——"
                 + ("已有证据" if kr.get("confirmed")
                    else "未证实（agent 声称，无对应证据）")
                 + "，仅标记不因此 WAIT")
        info_chips.append(
            f'<span class="risk-chip {cls}" title="{esc(title)}">'
            f'{"关键" if kr.get("confirmed") else "待证实"}·{esc(label)}</span>')
    dec_body = (
        f'<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;'
        f'margin:10px 0">{decision_badge(verdict)}{risk_chips(ds["reasons"])}'
        f'{"".join(info_chips)}</div>'
        f'<p class="muted">决策 {ds["candidate_count"]} 条 · '
        f'候选 {ds["n_candidate"]} · 等待 {ds["n_wait"]} · '
        f'跳过 {ds["n_skip"]} · 汇总 {esc(ds["verdict"])}</p>'
        + (f'<ul class="facts">'
           + "".join(
               f"<li>{esc(kr.get('type') + ': ' + kr.get('detail', ''))}"
               + (" <span class='muted'>（有证据）</span>" if kr.get("confirmed")
                  else " <span class='muted'>（未证实）</span>") + "</li>"
               for kr in ds.get("key_risks", []) if isinstance(kr, dict))
           + '</ul>'
           if ds.get("key_risks") else ""))
    dec_drawer = drawer("决策依据",
                        f'<span class="muted">{"、".join(ds["reasons"]) or "无原因"}</span>',
                        dec_body, open_default=True)
    # 调试信息：其他 selection 的 SKIP/WAIT 原因（不影响主判定与首页统计）
    other_reasons = [r for r in ds.get("all_reasons", [])
                     if r not in ds.get("reasons", [])]
    if other_reasons:
        dec_body += ('<details class="drawer"><summary>其他方向的判定原因 '
                     f'<span class="muted">（调试 · {len(other_reasons)} 项）'
                     '</span></summary>'
                     + "".join(f'<p class="muted">· {esc(r)}</p>'
                               for r in other_reasons)
                     + "</details>")
        dec_drawer = drawer("决策依据",
                            f'<span class="muted">{"、".join(ds["reasons"]) or "无原因"}</span>',
                            dec_body, open_default=True)

    actions = ('<div class="actions">'
               '<button class="chip" id="expand-all">全部展开</button>'
               '<button class="chip" id="collapse-all">全部收起</button></div>')

    quant_diag = _quant_diag_html(m)
    body = (bet_card + hero + quant_diag + signal + recs_spot + scores_spot + actions
            + model_drawer + market_drawer + ev_drawer + ctx_drawer
            + rs_drawer + dec_drawer)
    title = f"{ana.get('home_team')} vs {ana.get('away_team')} — {verdict}"
    return _page(title, body)
