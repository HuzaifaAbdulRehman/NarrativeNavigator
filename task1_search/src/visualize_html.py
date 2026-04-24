"""
Pure HTML Visualization — A* Story Plot Generator
===================================================
Zero external dependencies — plain HTML + CSS + JS only.
Opens in any browser from file:// without a server.

Two tabs:
  Tab 1 — Story: narrative prose with scene cards, act banners, connectors
  Tab 2 — A* Trace: bar + line charts of g(n)/h(n)/f(n)
"""

import json
import os
from event_graph import NarrativeGraph
from astar import AStarResult


ACT_COLOR = {1: "#5E81AC", 2: "#BF616A", 3: "#A3BE8C"}
ACT_NAME  = {1: "Act I — Departure", 2: "Act II — Initiation", 3: "Act III — Return"}
ACT_DESC  = {
    1: "The hero's ordinary life is disrupted and they are called to adventure.",
    2: "The hero faces trials, meets allies and enemies, and confronts the ordeal.",
    3: "The hero returns transformed, bearing the reward for the world they left behind.",
}


def build_html(graph: NarrativeGraph, result: AStarResult,
               start: str, goal: str, output_path: str) -> None:

    path     = result.path
    explored = result.explored_order
    goal_act = graph.get_act(goal)

    # Build story beats
    beats = []
    for i, nid in enumerate(path):
        beats.append({
            "index":      i,
            "id":         nid,
            "act":        graph.get_act(nid),
            "stage":      graph.get_stage(nid),
            "stage_name": graph.get_stage_name(graph.get_stage(nid)),
            "label":      graph.get_label(nid),
            "narrative":  graph._NARRATIVE.get(nid, graph.get_label(nid)),
            "is_start":   nid == start,
            "is_goal":    nid == goal,
            "act_color":  ACT_COLOR[graph.get_act(nid)],
            "act_name":   ACT_NAME[graph.get_act(nid)],
        })

    # A* trace data
    trace = []
    for nid in explored:
        g = result.g_costs.get(nid, 0)
        h = float(max(0, goal_act - graph.get_act(nid)))
        trace.append({
            "id":      nid,
            "label":   nid.replace("_", " "),
            "g":       g,
            "h":       h,
            "f":       g + h,
            "on_path": nid in set(path),
        })

    stats = {
        "start":    graph.get_label(start),
        "goal":     graph.get_label(goal),
        "beats":    len(path),
        "cost":     result.total_cost,
        "explored": len(explored),
        "total":    len(graph.nodes),
    }

    html = _render(beats, trace, stats)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[✓] HTML saved: {output_path}")


def _render(beats, trace, stats) -> str:
    beats_json = json.dumps(beats)
    trace_json = json.dumps(trace)
    stats_json = json.dumps(stats)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>A* Story Generator — Hero's Journey</title>
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
:root {{
  --bg:       #1E2229;
  --surface:  #2E3440;
  --surface2: #252932;
  --border:   #4C566A;
  --muted:    #7a8599;
  --white:    #ECEFF4;
  --gold:     #EBCB8B;
  --teal:     #88C0D0;
  --red:      #BF616A;
  --green:    #A3BE8C;
  --blue:     #5E81AC;
}}
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg);
  color: var(--white);
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}}

/* Header */
.header {{
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 14px 28px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-shrink: 0;
}}
.header h1 {{ font-size: 16px; font-weight: 700; color: var(--white); }}
.header p  {{ font-size: 11px; color: var(--muted); margin-top: 3px; }}
.hdr-badges {{ display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }}
.badge {{
  background: var(--surface2); border: 1px solid var(--border);
  border-radius: 6px; padding: 5px 12px; font-size: 11px; color: var(--muted);
}}
.badge b {{ color: var(--gold); }}

/* Tabs */
.tabs {{
  display: flex; background: var(--surface2);
  border-bottom: 1px solid var(--border); padding: 0 28px; flex-shrink: 0;
}}
.tab {{
  padding: 10px 22px; font-size: 12px; font-weight: 500;
  color: var(--muted); cursor: pointer; border-bottom: 2px solid transparent;
  transition: all 0.15s; user-select: none;
}}
.tab:hover {{ color: var(--white); }}
.tab.active {{ color: var(--gold); border-bottom-color: var(--gold); }}

/* Panels */
.panel {{ display: none; flex: 1; overflow-y: auto; padding: 28px; }}
.panel.active {{ display: block; }}

/* Stats row */
.stats-row {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 24px; }}
.stat-card {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 10px 16px; min-width: 120px;
}}
.stat-card .lbl {{
  font-size: 9px; color: var(--muted);
  text-transform: uppercase; letter-spacing: 1px;
}}
.stat-card .val {{ font-size: 20px; font-weight: 700; margin-top: 3px; }}

/* Controls */
.controls {{
  display: flex; gap: 10px; align-items: center;
  flex-wrap: wrap; margin-bottom: 28px;
}}
.btn {{
  background: var(--surface); border: 1px solid var(--border);
  color: var(--white); padding: 7px 18px; border-radius: 6px;
  font-size: 12px; cursor: pointer; transition: all 0.15s; font-family: inherit;
}}
.btn:hover {{ background: var(--border); }}
.btn.gold {{ background: #EBCB8B18; border-color: #EBCB8B55; color: var(--gold); }}
.btn.gold:hover {{ background: #EBCB8B28; }}
.speed-lbl {{ font-size: 11px; color: var(--muted); }}
select {{
  background: var(--surface); border: 1px solid var(--border);
  color: var(--white); padding: 6px 10px; border-radius: 6px;
  font-size: 12px; font-family: inherit; cursor: pointer;
}}

/* ── Act section ── */
.act-section {{ margin-bottom: 32px; }}
.act-header {{
  display: flex; align-items: flex-start; gap: 14px;
  padding: 14px 18px; border-radius: 8px 8px 0 0;
  border-left: 4px solid; margin-bottom: 0;
}}
.act-header .act-num {{
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 1.5px; margin-bottom: 3px;
}}
.act-header .act-desc {{ font-size: 11px; color: var(--muted); line-height: 1.5; }}

.beats-container {{
  background: var(--surface2); border: 1px solid var(--border);
  border-top: none; border-radius: 0 0 8px 8px; padding: 20px 22px;
  display: flex; flex-direction: column; gap: 0;
}}

/* ── Beat row (connector + card) ── */
.beat-row {{ display: flex; flex-direction: column; }}

.connector {{
  font-size: 11px; font-style: italic; color: var(--muted);
  padding: 8px 0 8px 20px; border-left: 2px dashed var(--border);
  margin-left: 19px;
}}

.beat-card {{
  display: flex; gap: 14px; align-items: flex-start;
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 14px 16px;
  cursor: pointer; transition: border-color 0.2s, box-shadow 0.2s;
  opacity: 0; transform: translateX(-10px);
  transition: opacity 0.4s ease, transform 0.4s ease, border-color 0.2s, box-shadow 0.2s;
}}
.beat-card.visible {{
  opacity: 1; transform: translateX(0);
}}
.beat-card:hover {{ border-color: var(--gold); box-shadow: 0 4px 16px rgba(0,0,0,0.3); }}
.beat-card.is-start {{ border-left: 3px solid var(--teal); }}
.beat-card.is-goal  {{ border-left: 3px solid var(--gold); box-shadow: 0 0 16px #EBCB8B18; }}

.beat-num-circle {{
  width: 30px; height: 30px; min-width: 30px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 12px; font-weight: 700; color: var(--bg); flex-shrink: 0;
  margin-top: 1px;
}}
.beat-body {{ flex: 1; }}
.beat-meta {{
  display: flex; align-items: center; gap: 8px; margin-bottom: 5px; flex-wrap: wrap;
}}
.beat-stage {{
  font-size: 9px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px;
}}
.beat-badge {{
  font-size: 8px; font-weight: 700; padding: 2px 7px;
  border-radius: 3px; border: 1px solid; text-transform: uppercase; letter-spacing: 0.5px;
}}
.beat-label {{
  font-size: 14px; color: var(--white); line-height: 1.5; font-weight: 500;
}}
.beat-card.is-goal .beat-label {{ color: var(--gold); }}

/* Arrow between beats */
.beat-arrow {{
  width: 2px; height: 16px; background: var(--border);
  margin-left: 33px; flex-shrink: 0;
}}

/* ── A* Trace tab ── */
.formula-box {{
  display: flex; gap: 32px; flex-wrap: wrap; align-items: flex-start;
  background: var(--surface2); border: 1px solid var(--border);
  border-radius: 8px; padding: 16px 22px; margin-bottom: 24px;
}}
.f-item .f-formula {{
  font-size: 20px; font-family: monospace; font-weight: 700; margin-bottom: 3px;
}}
.f-item .f-desc {{ font-size: 11px; color: var(--muted); }}

.chart-box {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 18px 20px; margin-bottom: 20px;
}}
.chart-box h3 {{ font-size: 13px; font-weight: 600; margin-bottom: 4px; }}
.chart-box p  {{ font-size: 11px; color: var(--muted); margin-bottom: 14px; line-height: 1.6; }}
.legend {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 14px; }}
.leg-item {{ display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); }}
.leg-dot {{ width: 12px; height: 12px; border-radius: 2px; flex-shrink: 0; }}
.chart-scroll {{ overflow-x: auto; }}
canvas {{ display: block; border-radius: 6px; }}
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>A* Story Plot Generator — Hero's Journey</h1>
    <p>FAST NUCES Karachi &nbsp;·&nbsp; AI/ML Course Spring 2026 &nbsp;·&nbsp; Campbell's Monomyth (1949)</p>
  </div>
  <div class="hdr-badges">
    <div class="badge">Start: <b id="hdr-start"></b></div>
    <div class="badge">Goal: <b id="hdr-goal"></b></div>
  </div>
</div>

<div class="tabs">
  <div class="tab active" onclick="switchTab('story')">📖 Generated Story</div>
  <div class="tab" onclick="switchTab('trace')">📊 A* Algorithm Trace</div>
</div>

<!-- ══ STORY TAB ══ -->
<div class="panel active" id="panel-story">

  <div class="stats-row" id="stats-row"></div>

  <div class="controls">
    <button class="btn gold" onclick="playStory()">▶ Play Story</button>
    <button class="btn" onclick="showAll()">Show All at Once</button>
    <button class="btn" onclick="resetStory()">↺ Reset</button>
    <span class="speed-lbl">Speed:</span>
    <select id="speed-sel">
      <option value="600">Fast</option>
      <option value="1200" selected>Normal</option>
      <option value="2000">Slow</option>
    </select>
  </div>

  <div id="story-container"></div>

</div>

<!-- ══ A* TRACE TAB ══ -->
<div class="panel" id="panel-trace">

  <div class="formula-box">
    <div class="f-item">
      <div class="f-formula" style="color:var(--gold)">f(n) = g(n) + h(n)</div>
      <div class="f-desc">A* selects the node with lowest f(n) at each step</div>
    </div>
    <div class="f-item">
      <div class="f-formula" style="color:var(--blue)">g(n)</div>
      <div class="f-desc">Actual cost from start node to n along current path</div>
    </div>
    <div class="f-item">
      <div class="f-formula" style="color:var(--red)">h(n)</div>
      <div class="f-desc">Heuristic: act-distance to goal (admissible — never overestimates)</div>
    </div>
    <div class="f-item">
      <div class="f-formula" style="color:var(--green)">Optimal</div>
      <div class="f-desc">Admissible heuristic guarantees A* finds the lowest-cost story path</div>
    </div>
  </div>

  <div class="chart-box">
    <h3>Node Exploration — g(n) + h(n) per node, in exploration order</h3>
    <p>Each bar represents one node explored by A*. Blue = g(n) cost so far, Red = h(n) heuristic estimate.
       Nodes with a <span style="color:var(--gold);font-weight:600">gold border</span> are on the final story path.</p>
    <div class="legend">
      <div class="leg-item"><div class="leg-dot" style="background:var(--blue)"></div> g(n) — path cost so far</div>
      <div class="leg-item"><div class="leg-dot" style="background:var(--red)"></div> h(n) — heuristic estimate</div>
      <div class="leg-item"><div class="leg-dot" style="background:transparent;border:2px solid var(--gold);"></div> On final story path</div>
    </div>
    <div class="chart-scroll"><canvas id="bar-chart"></canvas></div>
  </div>

  <div class="chart-box">
    <h3>f(n) Convergence — how A* narrows toward the optimal path</h3>
    <p>The line shows the f(n) value of each explored node over time.
       <span style="color:var(--gold);font-weight:600">Gold dots</span> mark nodes that ended up on the optimal story path.</p>
    <div class="chart-scroll"><canvas id="line-chart"></canvas></div>
  </div>

</div>

<script>
const BEATS = {beats_json};
const TRACE = {trace_json};
const STATS = {stats_json};
const ACT_COLOR = {{1:"#5E81AC", 2:"#BF616A", 3:"#A3BE8C"}};
const ACT_NAME  = {{1:"Act I — Departure", 2:"Act II — Initiation", 3:"Act III — Return"}};
const ACT_DESC  = {{
  1: "The hero's ordinary life is disrupted and they are called to adventure.",
  2: "The hero faces trials, meets allies and enemies, and confronts the ordeal.",
  3: "The hero returns transformed, bearing the reward for the world they left behind."
}};

// Header
document.getElementById('hdr-start').textContent = STATS.start.slice(0,40);
document.getElementById('hdr-goal').textContent  = STATS.goal.slice(0,40);

// Stats
const statDefs = [
  ["Story Beats",    STATS.beats,                        "#EBCB8B"],
  ["Total Cost",     STATS.cost.toFixed(1),              "#EBCB8B"],
  ["Nodes Explored", STATS.explored + " / " + STATS.total, "#88C0D0"],
  ["Heuristic",      "Act-Distance",                     "#88C0D0"],
  ["Admissible",     "Yes",                              "#A3BE8C"],
  ["Algorithm",      "A* Search",                        "#ECEFF4"],
];
const sr = document.getElementById('stats-row');
statDefs.forEach(([l, v, c]) => {{
  const d = document.createElement('div');
  d.className = 'stat-card';
  d.innerHTML = `<div class="lbl">${{l}}</div><div class="val" style="color:${{c}}">${{v}}</div>`;
  sr.appendChild(d);
}});

// Build story DOM
const container = document.getElementById('story-container');
let lastAct = null;
let beatsContainer = null;

BEATS.forEach((beat, i) => {{
  if (beat.act !== lastAct) {{
    lastAct = beat.act;
    const sec = document.createElement('div');
    sec.className = 'act-section';

    const hdr = document.createElement('div');
    hdr.className = 'act-header';
    hdr.style.borderColor = ACT_COLOR[beat.act];
    hdr.style.background  = ACT_COLOR[beat.act] + '14';
    hdr.innerHTML = `
      <div>
        <div class="act-num" style="color:${{ACT_COLOR[beat.act]}}">${{ACT_NAME[beat.act]}}</div>
        <div class="act-desc">${{ACT_DESC[beat.act]}}</div>
      </div>`;
    sec.appendChild(hdr);

    beatsContainer = document.createElement('div');
    beatsContainer.className = 'beats-container';
    sec.appendChild(beatsContainer);
    container.appendChild(sec);
  }}

  const row = document.createElement('div');
  row.className = 'beat-row';

  // Card
  let badgeHTML = '';
  if (beat.is_start) {{
    badgeHTML = `<span class="beat-badge" style="color:var(--teal);border-color:var(--teal)">Start</span>`;
  }} else if (beat.is_goal) {{
    badgeHTML = `<span class="beat-badge" style="color:var(--gold);border-color:var(--gold)">Goal</span>`;
  }}

  const card = document.createElement('div');
  card.className = 'beat-card' + (beat.is_start ? ' is-start' : '') + (beat.is_goal ? ' is-goal' : '');
  card.id = 'card-' + i;
  card.innerHTML = `
    <div class="beat-num-circle" style="background:${{ACT_COLOR[beat.act]}}">${{i + 1}}</div>
    <div class="beat-body">
      <div class="beat-meta">
        <span class="beat-stage">${{beat.stage_name}}</span>
        ${{badgeHTML}}
      </div>
      <div class="beat-label">${{beat.narrative}}</div>
    </div>`;
  row.appendChild(card);

  // Arrow between beats (not after last)
  if (i < BEATS.length - 1) {{
    const arrow = document.createElement('div');
    arrow.className = 'beat-arrow';
    arrow.id = 'arrow-' + i;
    arrow.style.opacity = 0;
    row.appendChild(arrow);
  }}

  beatsContainer.appendChild(row);
}});

// ── Animation ─────────────────────────────────────────────────────────────
let playTimer = null;

function playStory() {{
  resetStory();
  let i = 0;
  const speed = parseInt(document.getElementById('speed-sel').value);

  function showNext() {{
    if (i >= BEATS.length) return;

    const card  = document.getElementById('card-' + i);
    const arrow = document.getElementById('arrow-' + (i - 1));

    if (card)  card.classList.add('visible');
    if (arrow) arrow.style.opacity = 1;

    card && card.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
    i++;
    if (i < BEATS.length) playTimer = setTimeout(showNext, speed);
  }}
  showNext();
}}

function showAll() {{
  if (playTimer) clearTimeout(playTimer);
  BEATS.forEach((_, i) => {{
    const card  = document.getElementById('card-' + i);
    const arrow = document.getElementById('arrow-' + (i - 1));
    if (card)  card.classList.add('visible');
    if (arrow) arrow.style.opacity = 1;
  }});
}}

function resetStory() {{
  if (playTimer) clearTimeout(playTimer);
  BEATS.forEach((_, i) => {{
    const card  = document.getElementById('card-' + i);
    const arrow = document.getElementById('arrow-' + (i - 1));
    if (card)  card.classList.remove('visible');
    if (arrow) arrow.style.opacity = 0;
  }});
}}

// ── Tabs ──────────────────────────────────────────────────────────────────
function switchTab(name) {{
  document.querySelectorAll('.tab').forEach((t, i) => {{
    t.classList.toggle('active', ['story','trace'][i] === name);
  }});
  ['story','trace'].forEach(n => {{
    document.getElementById('panel-' + n).classList.toggle('active', n === name);
  }});
  if (name === 'trace') drawCharts();
}}

// ── Charts ────────────────────────────────────────────────────────────────
let chartsDrawn = false;

function drawCharts() {{
  if (chartsDrawn) return;
  chartsDrawn = true;

  const BAR = 26, GAP = 5, n = TRACE.length;
  const W = Math.max(860, n * (BAR + GAP) + 80);
  const maxF = Math.max(...TRACE.map(d => d.f), 1);

  // ── Bar chart ────────────────────────────────────────────────────────
  const bc = document.getElementById('bar-chart');
  bc.width = W; bc.height = 280;
  const bx = bc.getContext('2d');
  const LP = 44, TP = 16, CH = 190;

  bx.fillStyle = '#252932'; bx.fillRect(0, 0, W, 280);

  // Grid + Y axis
  for (let v = 0; v <= Math.ceil(maxF); v++) {{
    const y = TP + CH - (v / maxF) * CH;
    bx.strokeStyle = '#4C566A44'; bx.lineWidth = 1;
    bx.beginPath(); bx.moveTo(LP, y); bx.lineTo(W - 10, y); bx.stroke();
    bx.fillStyle = '#7a8599'; bx.font = '9px monospace'; bx.textAlign = 'right';
    bx.fillText(v, LP - 5, y + 3);
  }}
  bx.strokeStyle = '#4C566A'; bx.lineWidth = 1;
  bx.beginPath(); bx.moveTo(LP, TP); bx.lineTo(LP, TP + CH + 1); bx.stroke();
  bx.beginPath(); bx.moveTo(LP, TP + CH); bx.lineTo(W - 10, TP + CH); bx.stroke();

  TRACE.forEach((d, i) => {{
    const x  = LP + 4 + i * (BAR + GAP);
    const gH = (d.g / maxF) * CH;
    const hH = (d.h / maxF) * CH;
    const base = TP + CH;

    bx.fillStyle = '#5E81AC';
    bx.fillRect(x, base - gH, BAR, gH || 1);
    bx.fillStyle = '#BF616A';
    bx.fillRect(x, base - gH - hH, BAR, hH);

    if (d.on_path) {{
      bx.strokeStyle = '#EBCB8B'; bx.lineWidth = 2;
      bx.strokeRect(x - 1, base - gH - hH - 1, BAR + 2, gH + hH + 2);
    }}

    bx.save();
    bx.translate(x + BAR / 2, base + 5);
    bx.rotate(-Math.PI / 3);
    bx.fillStyle = d.on_path ? '#EBCB8B' : '#7a8599';
    bx.font = (d.on_path ? 'bold ' : '') + '8px sans-serif';
    bx.textAlign = 'right';
    bx.fillText(d.label.split(' ').pop(), 0, 0);
    bx.restore();
  }});

  // ── Line chart ───────────────────────────────────────────────────────
  const lc = document.getElementById('line-chart');
  lc.width = W; lc.height = 220;
  const lx = lc.getContext('2d');
  const LH = 150, LT = 16;

  lx.fillStyle = '#252932'; lx.fillRect(0, 0, W, 220);

  for (let v = 0; v <= Math.ceil(maxF); v++) {{
    const y = LT + LH - (v / maxF) * LH;
    lx.strokeStyle = '#4C566A44'; lx.lineWidth = 1;
    lx.beginPath(); lx.moveTo(LP, y); lx.lineTo(W - 10, y); lx.stroke();
    lx.fillStyle = '#7a8599'; lx.font = '9px monospace'; lx.textAlign = 'right';
    lx.fillText(v, LP - 5, y + 3);
  }}
  lx.strokeStyle = '#4C566A'; lx.lineWidth = 1;
  lx.beginPath(); lx.moveTo(LP, LT); lx.lineTo(LP, LT + LH + 1); lx.stroke();
  lx.beginPath(); lx.moveTo(LP, LT + LH); lx.lineTo(W - 10, LT + LH); lx.stroke();

  // Fill + line
  lx.beginPath();
  TRACE.forEach((d, i) => {{
    const x = LP + 4 + i * (BAR + GAP) + BAR / 2;
    const y = LT + LH - (d.f / maxF) * LH;
    i === 0 ? lx.moveTo(x, y) : lx.lineTo(x, y);
  }});
  lx.strokeStyle = '#88C0D0'; lx.lineWidth = 2; lx.stroke();

  lx.lineTo(LP + 4 + (n-1)*(BAR+GAP) + BAR/2, LT + LH);
  lx.lineTo(LP + 4, LT + LH);
  lx.closePath();
  lx.fillStyle = '#88C0D014'; lx.fill();

  // Dots + labels
  TRACE.forEach((d, i) => {{
    const x = LP + 4 + i * (BAR + GAP) + BAR / 2;
    const y = LT + LH - (d.f / maxF) * LH;
    if (d.on_path) {{
      lx.fillStyle = '#EBCB8B';
      lx.beginPath(); lx.arc(x, y, 5, 0, Math.PI * 2); lx.fill();
    }}
    lx.save();
    lx.translate(x, LT + LH + 5);
    lx.rotate(-Math.PI / 3);
    lx.fillStyle = d.on_path ? '#EBCB8B' : '#7a8599';
    lx.font = (d.on_path ? 'bold ' : '') + '8px sans-serif';
    lx.textAlign = 'right';
    lx.fillText(d.label.split(' ').pop(), 0, 0);
    lx.restore();
  }});
}}

// Show all on load
setTimeout(showAll, 200);
</script>
</body>
</html>"""
