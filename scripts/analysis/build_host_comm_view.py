#!/usr/bin/env python3
"""Build a single HTML page from docs/data/host_comm/*.json."""

import glob
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DATA = os.path.join(ROOT, "docs", "data", "host_comm")
OUT = os.path.join(ROOT, "docs", "figures", "host_comm.html")

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rank traffic</title>
<style>
  :root {
    --bg: #10151c;
    --bg2: #171e27;
    --ink: #e8eef5;
    --muted: #8b9aab;
    --line: #2c3a4a;
    --teal: #2dd4bf;
    --teal-dim: #115e59;
    --amber: #f5b942;
    --amber-dim: #7c4a03;
    --danger: #fb7185;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--bg); color: var(--ink); }
  body {
    font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    min-height: 100vh;
  }
  header {
    display: flex; justify-content: space-between; gap: 24px; align-items: flex-end;
    padding: 28px 32px 18px; border-bottom: 1px solid var(--line);
  }
  .kicker { color: var(--amber); letter-spacing: 0.14em; font-size: 12px; text-transform: uppercase; }
  h1 { margin: 6px 0 0; font-size: 28px; font-weight: 620; letter-spacing: -0.03em; }
  header p { margin: 8px 0 0; max-width: 640px; color: var(--muted); line-height: 1.45; }
  .runs { display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
  button.run {
    background: var(--bg2); color: var(--ink); border: 1px solid var(--line);
    border-radius: 999px; padding: 8px 14px; cursor: pointer; font: inherit;
  }
  button.run[aria-pressed="true"] { border-color: var(--teal); color: var(--teal); }
  main { display: grid; grid-template-columns: 280px 1fr 300px; gap: 22px; padding: 22px 32px 40px; }
  .panel { background: var(--bg2); border: 1px solid var(--line); border-radius: 16px; padding: 16px; }
  .stat { margin-bottom: 14px; }
  .stat b { display: block; font-size: 26px; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
  .stat span { color: var(--muted); font-size: 12px; letter-spacing: 0.04em; text-transform: uppercase; }
  .bar { height: 10px; border-radius: 99px; display: flex; overflow: hidden; background: #0c1116; }
  .bar i { display: block; height: 100%; }
  .legend { display: flex; gap: 14px; color: var(--muted); font-size: 12px; margin-top: 8px; }
  .sw { width: 9px; height: 9px; border-radius: 2px; display: inline-block; margin-right: 6px; }
  .heat-wrap { overflow: auto; }
  .heat { display: grid; gap: 2px; width: max-content; }
  .heat button {
    width: 22px; height: 22px; padding: 0; border: 0; border-radius: 3px; cursor: pointer;
  }
  .heat button.gap { width: 8px; height: 22px; background: transparent !important; cursor: default; }
  .heat button.gap-row { width: 22px; height: 8px; }
  .axis { display: grid; gap: 2px; color: var(--muted); font-size: 10px; font-variant-numeric: tabular-nums; }
  .corner { display: grid; grid-template-columns: 28px 1fr; gap: 6px; align-items: start; }
  h2 { margin: 0 0 12px; font-size: 14px; font-weight: 600; }
  .detail { min-height: 120px; }
  .detail .big { font-size: 22px; margin: 0 0 4px; }
  .muted { color: var(--muted); }
  svg.chord { width: 100%; height: auto; display: block; }
  .note { color: var(--muted); font-size: 12px; line-height: 1.45; margin-top: 12px; }
  @media (max-width: 1100px) {
    main { grid-template-columns: 1fr; }
    header { flex-direction: column; align-items: flex-start; }
  }
</style>
</head>
<body>
<header>
  <div>
    <div class="kicker">dist-patoh · host memory</div>
    <h1>Who talks to whom</h1>
    <p id="lede">Each square is the bytes one rank sent to another. Teal would stay on NVLink inside a virtual node. Amber would cross InfiniBand to another node. The bytes actually moved through host RAM on one machine.</p>
  </div>
  <div>
    <div class="runs" id="graphs"></div>
    <div class="runs" id="runs" style="margin-top:8px"></div>
  </div>
</header>
<main>
  <section class="panel" id="stats"></section>
  <section class="panel">
    <h2>Send matrix</h2>
    <div class="corner">
      <div></div>
      <div class="axis" id="col-axis"></div>
      <div class="axis" id="row-axis"></div>
      <div class="heat-wrap"><div class="heat" id="heat"></div></div>
    </div>
    <div class="legend"><span><i class="sw" style="background:var(--teal)"></i>On-node</span><span><i class="sw" style="background:var(--amber)"></i>Cross-node</span><span>Darker means fewer bytes. Click a cell to pin that sender.</span></div>
  </section>
  <section class="panel">
    <h2 id="focus-title">Sender</h2>
    <div class="detail" id="detail"></div>
    <svg class="chord" id="chord" viewBox="0 0 320 320"></svg>
    <p class="note">The arc shows the strongest links for the selected layout. A full accounting of every pair is in the matrix. Times from these runs are host-copy times, not NVLink or InfiniBand times.</p>
  </section>
</main>
<script>
const RUNS = __RUNS__;

const fmt = (b) => {
  if (b >= 1024 ** 3) return (b / 1024 ** 3).toFixed(2) + " GiB";
  if (b >= 1024 ** 2) return (b / 1024 ** 2).toFixed(1) + " MB";
  if (b >= 1024) return (b / 1024).toFixed(1) + " KB";
  return b + " B";
};

let current = 0;
let pinned = 0;
let graph = RUNS.length ? RUNS[0].graph : "";

function nodeOf(run, rank) {
  const span = run.node_size || run.ranks;
  return Math.floor(rank / span);
}

function cell(run, s, d) {
  return run.peer_bytes[s * run.ranks + d] || 0;
}
function msgs(run, s, d) {
  return run.peer_msgs[s * run.ranks + d] || 0;
}

function renderRuns() {
  const graphs = [...new Set(RUNS.map(r => r.graph))];
  const gbox = document.getElementById("graphs");
  gbox.innerHTML = "";
  graphs.forEach(name => {
    const b = document.createElement("button");
    b.className = "run";
    b.type = "button";
    b.setAttribute("aria-pressed", name === graph ? "true" : "false");
    b.textContent = name;
    b.addEventListener("click", () => {
      graph = name;
      current = RUNS.findIndex(r => r.graph === graph);
      pinned = 0;
      draw();
    });
    gbox.appendChild(b);
  });
  const box = document.getElementById("runs");
  box.innerHTML = "";
  RUNS.forEach((run, i) => {
    if (run.graph !== graph) return;
    const b = document.createElement("button");
    b.className = "run";
    b.type = "button";
    b.setAttribute("aria-pressed", i === current ? "true" : "false");
    b.textContent = run.num_nodes + "×" + run.node_size + "  (" + run.ranks + " ranks)" +
        (run.two_tier ? " two-tier" : " flat");
    b.addEventListener("click", () => { current = i; pinned = 0; draw(); });
    box.appendChild(b);
  });
}

function draw() {
  const run = RUNS[current];
  document.getElementById("lede").textContent =
    "Each square is the bytes one rank sent to another while partitioning " + run.graph +
    ". Teal would stay on NVLink inside a virtual node. Amber would cross InfiniBand to another node. The bytes actually moved through host RAM on one machine.";
  renderRuns();
  const intra = run.intra_bytes;
  const inter = run.inter_bytes;
  const total = intra + inter || 1;
  const pct = Math.round(100 * inter / total);
  let busiest = {s: 0, d: 1, b: 0};
  let maxOut = 0, maxRank = 0;
  for (let s = 0; s < run.ranks; s++) {
    let out = 0;
    for (let d = 0; d < run.ranks; d++) {
      const b = cell(run, s, d);
      out += b;
      if (b > busiest.b) busiest = {s, d, b};
    }
    if (out > maxOut) { maxOut = out; maxRank = s; }
  }
  document.getElementById("stats").innerHTML = `
    <div class="stat"><span>Cross-node share</span><b>${pct}%</b></div>
    <div class="bar" aria-hidden="true"><i style="width:${100-pct}%;background:var(--teal)"></i><i style="width:${pct}%;background:var(--amber)"></i></div>
    <div class="legend"><span>${fmt(intra)} on-node</span><span>${fmt(inter)} cross-node</span></div>
    <div class="stat" style="margin-top:18px"><span>Cut · hash</span><b>${run.cut.toLocaleString()}</b><span style="text-transform:none;letter-spacing:0">${run.part_hash}</span></div>
    <div class="stat"><span>Partition time</span><b>${run.ms_total.toFixed(1)} ms</b></div>
    <div class="stat"><span>Busiest link</span><b>${busiest.s} → ${busiest.d}</b><span style="text-transform:none;letter-spacing:0">${fmt(busiest.b)} · ${nodeOf(run, busiest.s) === nodeOf(run, busiest.d) ? "on-node" : "cross-node"}</span></div>
    <div class="stat"><span>Heaviest sender</span><b>rank ${maxRank}</b><span style="text-transform:none;letter-spacing:0">${fmt(maxOut)}</span></div>`;

  const n = run.ranks;
  const span = run.node_size || n;
  const cols = [];
  const rows = [];
  for (let i = 0; i < n; i++) {
    if (i && i % span === 0) { cols.push("gap"); rows.push("gap"); }
    cols.push(i); rows.push(i);
  }
  const heat = document.getElementById("heat");
  heat.style.gridTemplateColumns = cols.map(c => c === "gap" ? "8px" : "22px").join(" ");
  heat.innerHTML = "";
  let maxB = 1;
  for (const b of run.peer_bytes) if (b > maxB) maxB = b;
  rows.forEach(s => {
    cols.forEach(d => {
      const el = document.createElement("button");
      el.type = "button";
      if (s === "gap" || d === "gap") {
        el.className = "gap" + (s === "gap" ? " gap-row" : "");
        el.tabIndex = -1;
        heat.appendChild(el);
        return;
      }
      const b = cell(run, s, d);
      const same = nodeOf(run, s) === nodeOf(run, d);
      const t = b <= 0 ? 0 : Math.pow(b / maxB, 0.55);
      el.style.background = b <= 0 ? "#0c1218" : (same
        ? `rgba(45,212,191,${0.15 + 0.85 * t})`
        : `rgba(245,185,66,${0.18 + 0.82 * t})`);
      el.title = s + " → " + d + "  " + fmt(b);
      el.addEventListener("click", () => { pinned = s; showFocus(s, d); });
      el.addEventListener("mouseenter", () => showFocus(s, d));
      heat.appendChild(el);
    });
  });
  const colAxis = document.getElementById("col-axis");
  colAxis.style.gridTemplateColumns = heat.style.gridTemplateColumns;
  colAxis.innerHTML = cols.map(c => `<span style="width:${c === "gap" ? 8 : 22}px;text-align:center">${c === "gap" ? "" : c}</span>`).join("");
  document.getElementById("row-axis").innerHTML = rows.map(c => {
    const h = c === "gap" ? 8 : 22;
    return `<span style="height:${h}px;line-height:${h}px;text-align:right">${c === "gap" ? "" : c}</span>`;
  }).join("");
  showFocus(pinned, null);
  drawChord(run);
}

function showFocus(s, d) {
  const run = RUNS[current];
  document.getElementById("focus-title").textContent = "Rank " + s + " sends";
  const peers = [];
  let total = 0;
  for (let j = 0; j < run.ranks; j++) {
    const b = cell(run, s, j);
    if (!b) continue;
    total += b;
    peers.push({j, b, m: msgs(run, s, j), same: nodeOf(run, s) === nodeOf(run, j)});
  }
  peers.sort((a, b) => b.b - a.b);
  const topScale = peers.length ? peers[0].b : 1;
  const top = peers.slice(0, 8).map(p => {
    const mark = d === p.j ? "outline:1px solid white" : "";
    return `<div style="display:grid;grid-template-columns:52px 1fr 72px;gap:8px;align-items:center;margin:6px 0;${mark}">
      <span>→ ${p.j}</span>
      <span class="bar"><i style="width:${topScale ? (100 * p.b / topScale) : 0}%;background:${p.same ? "var(--teal)" : "var(--amber)"}"></i></span>
      <span style="text-align:right;font-variant-numeric:tabular-nums">${fmt(p.b)}</span>
    </div>`;
  }).join("");
  const link = (d == null) ? "" : `<p class="big">${s} → ${d}</p><p class="muted">${fmt(cell(run, s, d))} · ${msgs(run, s, d).toLocaleString()} sends · ${nodeOf(run, s) === nodeOf(run, d) ? "on-node" : "cross-node"}</p>`;
  document.getElementById("detail").innerHTML = link + top;
}

function drawChord(run) {
  const svg = document.getElementById("chord");
  const n = run.ranks;
  const cx = 160, cy = 160, r = 118;
  const links = [];
  for (let s = 0; s < n; s++) for (let d = 0; d < n; d++) {
    const b = cell(run, s, d);
    if (b > 0 && s !== d) links.push({s, d, b, same: nodeOf(run, s) === nodeOf(run, d)});
  }
  links.sort((a, b) => b.b - a.b);
  const keep = links.slice(0, Math.min(36, links.length));
  const maxB = keep.length ? keep[0].b : 1;
  const pos = (i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  };
  let arcs = "";
  const span = run.node_size || n;
  for (let node = 0; node < run.num_nodes; node++) {
    const a0 = -Math.PI / 2 + (2 * Math.PI * (node * span)) / n;
    const a1 = -Math.PI / 2 + (2 * Math.PI * ((node + 1) * span)) / n - 0.03;
    const large = (a1 - a0) > Math.PI ? 1 : 0;
    const p0 = [cx + (r + 10) * Math.cos(a0), cy + (r + 10) * Math.sin(a0)];
    const p1 = [cx + (r + 10) * Math.cos(a1), cy + (r + 10) * Math.sin(a1)];
    arcs += `<path d="M ${p0[0]} ${p0[1]} A ${r + 10} ${r + 10} 0 ${large} 1 ${p1[0]} ${p1[1]}" fill="none" stroke="${node % 2 ? "#f5b942" : "#2dd4bf"}" stroke-width="4" opacity="0.85"/>`;
  }
  const curves = keep.map(L => {
    const [x1, y1] = pos(L.s);
    const [x2, y2] = pos(L.d);
    const w = 0.6 + 3.4 * Math.pow(L.b / maxB, 0.5);
    return `<path d="M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}" fill="none" stroke="${L.same ? "#2dd4bf" : "#f5b942"}" stroke-width="${w}" opacity="0.55"/>`;
  }).join("");
  const dots = Array.from({length: n}, (_, i) => {
    const [x, y] = pos(i);
    return `<circle cx="${x}" cy="${y}" r="3.2" fill="#e8eef5"><title>rank ${i}</title></circle>`;
  }).join("");
  svg.innerHTML = arcs + curves + dots;
}

draw();
</script>
</body>
</html>
"""


def main():
    paths = sorted(glob.glob(os.path.join(DATA, "*.json")))
    runs = []
    for path in paths:
        with open(path) as f:
            runs.append(json.load(f))
    runs.sort(key=lambda r: (r["ranks"], r["node_size"]))
    if not runs:
        raise SystemExit("no host_comm json in " + DATA)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    page = PAGE.replace("__RUNS__", json.dumps(runs))
    with open(OUT, "w") as f:
        f.write(page)
    print(OUT, "runs", len(runs))


if __name__ == "__main__":
    main()
