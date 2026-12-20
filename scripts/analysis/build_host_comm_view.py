#!/usr/bin/env python3
"""Build a self-contained, viewport-fit HTML viewer from docs/data/host_comm/*.json."""

import argparse
import functools
import glob
import http.server
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DEFAULT_DATA = os.path.join(ROOT, "docs", "data", "host_comm")
DEFAULT_OUT = os.path.join(ROOT, "docs", "figures", "host_comm.html")

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>dist-patoh · Multi-Node Host Comm Viewer</title>
<style>
  :root {
    --bg: #0c1118;
    --surface: #131a24;
    --surface2: #192230;
    --surface3: #1f2b3d;
    --line: #263345;
    --line-hi: #364963;
    --ink: #e8eef6;
    --muted: #90a2b8;
    --faint: #61748b;
    --teal: #2dd4bf;
    --teal-soft: rgba(45, 212, 191, 0.14);
    --sky: #60a5fa;
    --sky-soft: rgba(96, 165, 250, 0.14);
    --amber: #f5b942;
    --amber-soft: rgba(245, 185, 66, 0.14);
    --rose: #fb7185;
    --rose-soft: rgba(251, 113, 133, 0.14);
    --green: #34d399;
    --green-soft: rgba(52, 211, 153, 0.14);
    --radius: 10px;
    --font: "Inter", "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
    --mono: "JetBrains Mono", "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font);
    font-size: 13px;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
  }

  .app {
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }

  /* ---- Compact Header ---- */
  .topbar {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 8px 16px;
    background: var(--surface);
    border-bottom: 1px solid var(--line);
    min-height: 48px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    white-space: nowrap;
  }
  .brand-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: linear-gradient(135deg, var(--teal), var(--sky));
    box-shadow: 0 0 8px rgba(45, 212, 191, 0.5);
  }
  .brand h1 {
    margin: 0;
    font-size: 14px;
    font-weight: 650;
    letter-spacing: -0.02em;
  }
  .brand .sub {
    color: var(--muted);
    font-family: var(--mono);
    font-size: 11px;
    padding: 2px 6px;
    background: var(--surface2);
    border: 1px solid var(--line);
    border-radius: 5px;
  }

  .controls {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    justify-content: flex-end;
    min-width: 0;
  }
  .seg {
    display: inline-flex;
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 2px;
    gap: 2px;
  }
  .seg button {
    border: 0;
    background: transparent;
    color: var(--muted);
    font: inherit;
    font-size: 12px;
    font-weight: 500;
    padding: 4px 9px;
    border-radius: 5px;
    cursor: pointer;
    white-space: nowrap;
    transition: background 0.12s, color 0.12s;
  }
  .seg button:hover { color: var(--ink); background: var(--surface2); }
  .seg button[aria-pressed="true"],
  .seg button[aria-selected="true"] {
    background: var(--surface3);
    color: var(--ink);
    box-shadow: inset 0 0 0 1px var(--line-hi);
  }
  .seg button:disabled { opacity: 0.35; cursor: not-allowed; }

  .run-pick {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  select.ctrl {
    background: var(--bg);
    color: var(--ink);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 5px 8px;
    font: inherit;
    font-size: 12px;
    font-family: var(--mono);
    max-width: 320px;
    cursor: pointer;
  }
  select.ctrl:hover, select.ctrl:focus { border-color: var(--line-hi); outline: none; }

  button.icon-btn, button.pill-btn {
    background: var(--bg);
    color: var(--muted);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 5px 9px;
    font: inherit;
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
  }
  button.icon-btn:hover, button.pill-btn:hover {
    color: var(--ink);
    border-color: var(--line-hi);
    background: var(--surface2);
  }
  button.icon-btn { padding: 5px 7px; font-family: var(--mono); }

  /* ---- Tab + Badge Bar ---- */
  .subbar {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 6px 16px;
    background: #101620;
    border-bottom: 1px solid var(--line);
    min-height: 38px;
  }
  .tabs {
    display: flex;
    gap: 4px;
    overflow-x: auto;
  }
  .tab {
    border: 0;
    background: transparent;
    color: var(--muted);
    font: inherit;
    font-size: 12px;
    font-weight: 550;
    padding: 5px 11px;
    border-radius: 6px;
    cursor: pointer;
    white-space: nowrap;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .tab:hover { color: var(--ink); background: var(--surface2); }
  .tab[aria-selected="true"] {
    color: var(--teal);
    background: var(--teal-soft);
    box-shadow: inset 0 0 0 1px rgba(45, 212, 191, 0.35);
  }
  .tab .kbd {
    font-family: var(--mono);
    font-size: 9.5px;
    color: var(--faint);
    border: 1px solid var(--line);
    border-radius: 3px;
    padding: 0 3px;
    line-height: 1.3;
  }

  .meta-badges {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: nowrap;
    overflow: hidden;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-family: var(--mono);
    white-space: nowrap;
    border: 1px solid var(--line);
    background: var(--surface);
    color: var(--muted);
  }
  .badge.teal { color: var(--teal); border-color: rgba(45,212,191,0.35); background: var(--teal-soft); }
  .badge.sky { color: var(--sky); border-color: rgba(96,165,250,0.35); background: var(--sky-soft); }
  .badge.amber { color: var(--amber); border-color: rgba(245,185,66,0.35); background: var(--amber-soft); }
  .badge.green { color: var(--green); border-color: rgba(52,211,153,0.35); background: var(--green-soft); }
  .badge.rose { color: var(--rose); border-color: rgba(251,113,133,0.35); background: var(--rose-soft); }

  /* ---- Workspace Views ---- */
  .workspace {
    flex: 1 1 auto;
    min-height: 0;
    overflow: hidden;
    padding: 10px 14px;
  }
  .view {
    display: none;
    height: 100%;
    min-height: 0;
  }
  .view.active {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .panel {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 10px 12px;
    min-height: 0;
    min-width: 0;
    display: flex;
    flex-direction: column;
  }
  .panel-head {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }
  .panel-head h2 {
    margin: 0;
    font-size: 12px;
    font-weight: 650;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .panel-head .hint {
    font-size: 11px;
    color: var(--faint);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .scroll-body {
    flex: 1 1 auto;
    min-height: 0;
    overflow: auto;
  }

  /* ---- KPI Strip ---- */
  .kpi-row {
    flex: 0 0 auto;
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 8px;
  }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 8px 11px;
    min-width: 0;
  }
  .kpi .lbl {
    font-size: 10.5px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 4px;
  }
  .kpi .val {
    font-size: 19px;
    font-weight: 680;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    margin: 2px 0 3px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi .sub {
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .bar {
    height: 7px;
    border-radius: 999px;
    display: flex;
    overflow: hidden;
    background: var(--bg);
  }
  .bar.sm { height: 5px; }
  .bar i { display: block; height: 100%; }

  /* ---- Overview 2x2 Grid ---- */
  .ov-grid {
    flex: 1 1 auto;
    min-height: 0;
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    grid-template-rows: 1fr 1fr;
    gap: 10px;
  }
  .ov-note {
    flex: 0 0 auto;
    margin-top: 6px;
    padding-top: 6px;
    border-top: 1px solid var(--line);
    font-size: 11px;
    color: var(--muted);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  /* ---- Tables ---- */
  table.dt {
    width: 100%;
    border-collapse: collapse;
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
  }
  table.dt th {
    position: sticky;
    top: 0;
    z-index: 1;
    background: var(--surface);
    color: var(--muted);
    font-weight: 600;
    text-align: right;
    padding: 5px 7px;
    border-bottom: 1px solid var(--line-hi);
    white-space: nowrap;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  table.dt th:first-child, table.dt td:first-child { text-align: left; }
  table.dt th.sortable { cursor: pointer; user-select: none; }
  table.dt th.sortable:hover { color: var(--ink); }
  table.dt th.sort-asc::after { content: " ▲"; color: var(--teal); font-size: 9px; }
  table.dt th.sort-desc::after { content: " ▼"; color: var(--teal); font-size: 9px; }
  table.dt td {
    padding: 5px 7px;
    border-bottom: 1px solid rgba(38, 51, 69, 0.55);
    text-align: right;
    white-space: nowrap;
  }
  table.dt tr:last-child td { border-bottom: 0; }
  table.dt tbody tr.click { cursor: pointer; }
  table.dt tbody tr.click:hover { background: var(--surface2); }
  table.dt tbody tr.sel { background: var(--teal-soft); }
  table.dt tbody tr.sel td:first-child { color: var(--teal); font-weight: 600; }

  .sw {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 2px;
    margin-right: 5px;
    vertical-align: -1px;
  }
  .mono { font-family: var(--mono); }
  .num { font-variant-numeric: tabular-nums; }
  .good { color: var(--green); }
  .warn { color: var(--amber); }
  .bad { color: var(--rose); }
  .teal { color: var(--teal); }
  .sky { color: var(--sky); }
  .muted { color: var(--muted); }
  .faint { color: var(--faint); }

  /* ---- Delta Cards (Flat vs Two-Tier) ---- */
  .delta-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 6px;
  }
  .dcard {
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 6px 8px;
    min-width: 0;
  }
  .dcard .dl { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
  .dcard .dv { font-size: 15px; font-weight: 660; font-variant-numeric: tabular-nums; margin: 1px 0; }
  .dcard .ds { font-size: 10.5px; color: var(--faint); font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* ---- Hockney Estimator ---- */
  .hock-controls {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 8px;
  }
  .slider-box {
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 5px 8px;
  }
  .slider-box label {
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .slider-box label b { color: var(--ink); font-family: var(--mono); }
  .slider-box input[type="range"] {
    width: 100%;
    margin: 4px 0 0;
    accent-color: var(--teal);
    height: 4px;
  }
  .preset-row {
    display: flex;
    gap: 4px;
    flex-wrap: wrap;
    margin-bottom: 6px;
  }
  .kv-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 5px 10px;
    font-size: 11px;
    margin-top: 6px;
    padding-top: 6px;
    border-top: 1px solid var(--line);
  }
  .kv-grid div span { color: var(--faint); }
  .kv-grid div b { font-family: var(--mono); font-weight: 500; margin-left: 4px; }

  /* ---- Matrix View ---- */
  .mat-toolbar {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 6px 10px;
  }
  .mat-toolbar .grp {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .mat-toolbar .lbl {
    font-size: 10.5px;
    color: var(--faint);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  label.chk {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11.5px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }
  label.chk input { accent-color: var(--teal); margin: 0; }

  .mat-body {
    flex: 1 1 auto;
    min-height: 0;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 330px;
    gap: 10px;
  }
  .mat-stage-panel {
    position: relative;
    padding: 8px 12px;
  }
  .canvas-wrap {
    flex: 1 1 auto;
    min-height: 0;
    min-width: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: auto;
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 7px;
    position: relative;
  }
  .canvas-wrap.zoomed {
    align-items: flex-start;
    justify-content: flex-start;
  }
  canvas#heat {
    display: block;
    cursor: crosshair;
  }
  .mat-legend {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-top: 6px;
    font-size: 11px;
    color: var(--muted);
    flex-wrap: wrap;
  }
  .ramp-wrap {
    display: flex;
    align-items: center;
    gap: 6px;
    font-family: var(--mono);
    font-size: 10.5px;
  }
  .ramp {
    width: 110px;
    height: 8px;
    border-radius: 4px;
    border: 1px solid var(--line);
  }
  .inspector-pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    margin-bottom: 8px;
  }
  .ip-box {
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 6px 8px;
    font-variant-numeric: tabular-nums;
  }
  .ip-box .dir { font-family: var(--mono); font-size: 11px; color: var(--muted); margin-bottom: 2px; }
  .ip-box .big { font-size: 15px; font-weight: 660; }
  .ip-box .tiny { font-size: 10.5px; color: var(--muted); }
  .peer-row {
    display: grid;
    grid-template-columns: 44px 1fr 66px 46px;
    gap: 6px;
    align-items: center;
    padding: 3px 5px;
    border-radius: 4px;
    cursor: pointer;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
  }
  .peer-row:hover { background: var(--surface2); }
  .peer-row.active { background: var(--surface3); box-shadow: inset 0 0 0 1px var(--line-hi); }

  /* ---- Nodes & Rails View ---- */
  .nr-grid {
    flex: 1 1 auto;
    min-height: 0;
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    grid-template-rows: 1.1fr 0.9fr;
    gap: 10px;
  }

  /* ---- Ranks View ---- */
  .dist-row {
    flex: 0 0 auto;
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
  }
  .rank-body {
    flex: 1 1 auto;
    min-height: 0;
    display: grid;
    grid-template-columns: 1fr 1.15fr;
    gap: 10px;
  }
  .rk-chart-row {
    display: grid;
    grid-template-columns: 36px 1fr 72px;
    gap: 6px;
    align-items: center;
    padding: 2px 4px;
    border-radius: 4px;
    cursor: pointer;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
  }
  .rk-chart-row:hover { background: var(--surface2); }

  /* ---- Compare View ---- */
  .cmp-bar {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 6px 10px;
    flex-wrap: wrap;
  }
  .cmp-charts {
    flex: 0 0 225px;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    min-height: 0;
  }
  .cmp-table-panel {
    flex: 1 1 auto;
    min-height: 0;
  }

  svg.chart { width: 100%; height: 100%; display: block; }

  /* ---- Modal Popover ---- */
  .modal-bg {
    position: fixed;
    inset: 0;
    background: rgba(5, 8, 13, 0.72);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 100;
    padding: 20px;
  }
  .modal-bg.open { display: flex; }
  .modal {
    background: var(--surface);
    border: 1px solid var(--line-hi);
    border-radius: 12px;
    padding: 16px 18px;
    max-width: 680px;
    width: 100%;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
  }
  .modal h3 { margin: 0 0 10px; font-size: 14px; display: flex; justify-content: space-between; align-items: center; }
  pre.cmd {
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 12px;
    overflow-x: auto;
    margin: 6px 0 10px;
    color: var(--teal);
  }
  .dl-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }

  .toast {
    position: fixed;
    bottom: 16px;
    right: 16px;
    background: var(--surface3);
    border: 1px solid var(--teal);
    color: var(--ink);
    padding: 7px 12px;
    border-radius: 8px;
    font-size: 12px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.18s;
    z-index: 120;
  }
  .toast.show { opacity: 1; }

  /* ---- Responsive fallback for narrow screens ---- */
  @media (max-width: 1040px) {
    .app { height: auto; min-height: 100vh; overflow: visible; }
    .workspace { overflow: visible; }
    .view.active { height: auto; }
    .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .ov-grid, .mat-body, .nr-grid, .rank-body, .cmp-charts {
      grid-template-columns: 1fr;
      grid-template-rows: auto;
    }
    .dist-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .canvas-wrap { min-height: 360px; }
    .cmp-charts { flex: none; }
    .cmp-charts .panel { height: 220px; }
    .meta-badges { display: none; }
  }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <span class="brand-dot"></span>
      <h1>dist-patoh · Host Comm</h1>
      <span class="sub">eval_gpu --host-comm 1</span>
    </div>
    <div class="controls">
      <div class="seg" id="graph-seg" aria-label="Graph selector"></div>
      <div class="run-pick">
        <button class="icon-btn" id="prev-run" title="Previous run ([)">&lsaquo;</button>
        <select class="ctrl" id="run-select" aria-label="Run selector"></select>
        <button class="icon-btn" id="next-run" title="Next run (])">&rsaquo;</button>
      </div>
    </div>
  </header>

  <nav class="subbar">
    <div class="tabs" role="tablist">
      <button class="tab" role="tab" data-tab="overview" aria-selected="true">Overview <span class="kbd">1</span></button>
      <button class="tab" role="tab" data-tab="matrix" aria-selected="false">Matrix <span class="kbd">2</span></button>
      <button class="tab" role="tab" data-tab="nodes" aria-selected="false">Nodes &amp; Rails <span class="kbd">3</span></button>
      <button class="tab" role="tab" data-tab="ranks" aria-selected="false">Ranks <span class="kbd">4</span></button>
      <button class="tab" role="tab" data-tab="compare" aria-selected="false">Compare <span class="kbd">5</span></button>
    </div>
    <div class="meta-badges" id="badges"></div>
  </nav>

  <main class="workspace">
    <!-- TAB 1: OVERVIEW -->
    <section class="view active" id="view-overview">
      <div class="kpi-row" id="ov-kpis"></div>
      <div class="ov-grid">
        <div class="panel">
          <div class="panel-head">
            <h2>3-Lane Traffic Decomposition</h2>
            <span class="hint">On-node vs Bridge-rail vs Off-rail</span>
          </div>
          <div class="scroll-body" id="ov-lanes"></div>
          <div class="ov-note" id="ov-lanes-note"></div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2 id="ov-pair-title">Flat vs Two-Tier Comparison</h2>
            <span class="hint" id="ov-pair-hint"></span>
          </div>
          <div class="scroll-body" id="ov-pair"></div>
          <div class="ov-note" id="ov-pair-note"></div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2>Message Size Distribution (Pair Averages)</h2>
            <div class="seg" id="hist-metric">
              <button data-v="pairs" aria-pressed="true">Pairs</button>
              <button data-v="msgs" aria-pressed="false">Msgs</button>
              <button data-v="bytes" aria-pressed="false">Bytes</button>
            </div>
          </div>
          <div style="flex:1 1 auto;min-height:0">
            <svg class="chart" id="ov-hist" viewBox="0 0 560 190"></svg>
          </div>
          <div class="ov-note" id="ov-hist-note"></div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2>Analytical Network Model &amp; Run Spec</h2>
            <span class="hint">Hockney lower bound &middot; not measured IB</span>
          </div>
          <div class="scroll-body" id="ov-hock"></div>
        </div>
      </div>
    </section>

    <!-- TAB 2: MATRIX -->
    <section class="view" id="view-matrix">
      <div class="mat-toolbar">
        <div class="grp">
          <span class="lbl">Scope</span>
          <div class="seg" id="mat-scope">
            <button data-v="rank" aria-pressed="true">Rank&times;Rank</button>
            <button data-v="node" aria-pressed="false">Node&times;Node</button>
          </div>
          <span class="lbl">Metric</span>
          <div class="seg" id="mat-metric">
            <button data-v="bytes" aria-pressed="true">Bytes</button>
            <button data-v="msgs" aria-pressed="false">Msgs</button>
            <button data-v="avg" aria-pressed="false">Avg Msg</button>
            <button data-v="asym" aria-pressed="false">Asym</button>
            <button data-v="delta" aria-pressed="false" id="btn-mat-delta">&Delta; vs Paired</button>
          </div>
        </div>
        <div class="grp">
          <span class="lbl">Scale</span>
          <div class="seg" id="mat-scale">
            <button data-v="sqrt" aria-pressed="true">Sqrt</button>
            <button data-v="log" aria-pressed="false">Log</button>
            <button data-v="linear" aria-pressed="false">Lin</button>
          </div>
          <span class="lbl">Lane</span>
          <div class="seg" id="mat-filter">
            <button data-v="all" aria-pressed="true">All</button>
            <button data-v="intra" aria-pressed="false">On-node</button>
            <button data-v="inter" aria-pressed="false">Cross</button>
            <button data-v="rail" aria-pressed="false">Rail</button>
            <button data-v="offrail" aria-pressed="false">Off-rail</button>
          </div>
          <div class="seg" id="mat-zoom">
            <button data-v="fit" aria-pressed="true">Fit</button>
            <button data-v="1" aria-pressed="false">1&times;</button>
            <button data-v="2" aria-pressed="false">2&times;</button>
          </div>
          <label class="chk"><input type="checkbox" id="mat-grid" checked> Nodes</label>
        </div>
      </div>
      <div class="mat-body">
        <div class="panel mat-stage-panel">
          <div class="canvas-wrap" id="canvas-wrap">
            <canvas id="heat"></canvas>
          </div>
          <div class="mat-legend" id="mat-legend"></div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2 id="insp-title">Pair Inspector</h2>
            <span class="hint" id="insp-hint">Click to pin &middot; arrows move</span>
          </div>
          <div class="scroll-body" id="insp-body"></div>
        </div>
      </div>
    </section>

    <!-- TAB 3: NODES & RAILS -->
    <section class="view" id="view-nodes">
      <div class="nr-grid">
        <div class="panel">
          <div class="panel-head">
            <h2>Per-Node Traffic Summary</h2>
            <span class="hint" id="nr-nodes-hint"></span>
          </div>
          <div class="scroll-body" id="nr-nodes-table"></div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2>Local-Rank (GPU Rail) Bridge Balance</h2>
            <span class="hint">Aggregated across nodes by local_rank</span>
          </div>
          <div class="scroll-body" id="nr-rails"></div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2>Node Topology Chord (Top Inter-Node Links)</h2>
            <span class="hint">Hover arcs or lines for detail</span>
          </div>
          <div style="flex:1 1 auto;min-height:0;display:flex;align-items:center;justify-content:center">
            <svg class="chart" id="nr-chord" viewBox="0 0 420 260"></svg>
          </div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2>Hottest &amp; Most Asymmetric Pairs</h2>
            <div class="seg" id="nr-hot-mode">
              <button data-v="hot" aria-pressed="true">Hottest</button>
              <button data-v="asym" aria-pressed="false">Asymmetric</button>
              <button data-v="msgs" aria-pressed="false">Most Msgs</button>
            </div>
          </div>
          <div class="scroll-body" id="nr-hot"></div>
        </div>
      </div>
    </section>

    <!-- TAB 4: RANKS -->
    <section class="view" id="view-ranks">
      <div class="dist-row" id="rk-dist"></div>
      <div class="rank-body">
        <div class="panel">
          <div class="panel-head">
            <h2>Per-Rank Breakdown</h2>
            <div class="seg" id="rk-sort">
              <button data-v="id" aria-pressed="true">ID</button>
              <button data-v="sent" aria-pressed="false">Sent</button>
              <button data-v="inter" aria-pressed="false">Cross</button>
              <button data-v="recv" aria-pressed="false">Recv</button>
              <button data-v="msgs" aria-pressed="false">Msgs</button>
            </div>
          </div>
          <div class="scroll-body" id="rk-bars"></div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2>Rank Metrics Table</h2>
            <span class="hint">Click header to sort &middot; click row to inspect in Matrix</span>
          </div>
          <div class="scroll-body" id="rk-table"></div>
        </div>
      </div>
    </section>

    <!-- TAB 5: COMPARE -->
    <section class="view" id="view-compare">
      <div class="cmp-bar">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <div class="seg" id="cmp-scope">
            <button data-v="graph" aria-pressed="true">Selected Graph</button>
            <button data-v="all" aria-pressed="false">All Graphs</button>
          </div>
          <div class="seg" id="cmp-mode">
            <button data-v="all" aria-pressed="true">All Modes</button>
            <button data-v="flat" aria-pressed="false">Flat Only</button>
            <button data-v="tt1" aria-pressed="false">Two-Tier Only</button>
          </div>
          <div class="seg" id="cmp-norm">
            <button data-v="abs" aria-pressed="true">Absolute</button>
            <button data-v="pct" aria-pressed="false">100% Share</button>
          </div>
        </div>
        <div class="hint muted" id="cmp-summary"></div>
      </div>
      <div class="cmp-charts">
        <div class="panel">
          <div class="panel-head"><h2>3-Lane Traffic by Run</h2></div>
          <div style="flex:1 1 auto;min-height:0"><svg class="chart" id="cmp-vol" viewBox="0 0 420 185"></svg></div>
        </div>
        <div class="panel">
          <div class="panel-head"><h2>Cross-Node Share vs Ranks (P)</h2></div>
          <div style="flex:1 1 auto;min-height:0"><svg class="chart" id="cmp-scale" viewBox="0 0 420 185"></svg></div>
        </div>
        <div class="panel">
          <div class="panel-head"><h2>Total Msgs &amp; Avg Msg Size</h2></div>
          <div style="flex:1 1 auto;min-height:0"><svg class="chart" id="cmp-msg" viewBox="0 0 420 185"></svg></div>
        </div>
      </div>
      <div class="panel cmp-table-panel">
        <div class="panel-head">
          <h2>All Runs Comparison Table</h2>
          <span class="hint">Click a row to load that run &middot; sorted columns clickable</span>
        </div>
        <div class="scroll-body" id="cmp-table"></div>
      </div>
    </section>
  </main>
</div>

<!-- CLI & Export Modal -->
<div class="modal-bg" id="modal-bg">
  <div class="modal" role="dialog" aria-modal="true">
    <h3>
      <span id="modal-title">Reproduce &amp; Export</span>
      <button class="icon-btn" id="modal-close">&times;</button>
    </h3>
    <div id="modal-body"></div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
const RUNS = __RUNS__;

/* ===================== Helpers & Formatting ===================== */
const fmtB = (b) => {
  const neg = b < 0;
  const a = Math.abs(b);
  let s;
  if (a >= 1024 ** 4) s = (a / 1024 ** 4).toFixed(2) + " TiB";
  else if (a >= 1024 ** 3) s = (a / 1024 ** 3).toFixed(2) + " GiB";
  else if (a >= 1024 ** 2) s = (a / 1024 ** 2).toFixed(1) + " MiB";
  else if (a >= 1024) s = (a / 1024).toFixed(1) + " KiB";
  else s = Math.round(a) + " B";
  return neg ? "−" + s : s;
};
const fmtBShort = (b) => {
  const a = Math.abs(b);
  const s = a >= 1024 ** 3 ? (a / 1024 ** 3).toFixed(1) + "G"
    : a >= 1024 ** 2 ? (a / 1024 ** 2).toFixed(0) + "M"
    : a >= 1024 ? (a / 1024).toFixed(0) + "K"
    : Math.round(a) + "B";
  return b < 0 ? "−" + s : s;
};
const fmtN = (v) => {
  if (v >= 1e9) return (v / 1e9).toFixed(2) + "G";
  if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "k";
  return String(Math.round(v));
};
const fmtMs = (ms) => {
  if (ms >= 60000) return (ms / 60000).toFixed(2) + " min";
  if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
  return ms.toFixed(1) + " ms";
};
const fmtPct = (v, d = 1) => (isFinite(v) ? v.toFixed(d) + "%" : "—");
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));

const COLORS = {
  intra: "#2dd4bf",
  rail: "#60a5fa",
  offrail: "#f5b942",
  rose: "#fb7185",
  green: "#34d399",
  bg: "#0c1118",
  line: "#263345",
  muted: "#90a2b8",
  ink: "#e8eef6",
};

const HOCK_PRESETS = [
  { name: "H200 NVLink + NDR IB", intraBW: 450, interBW: 50, latUs: 1.8 },
  { name: "H100 NVLink + HDR IB", intraBW: 300, interBW: 25, latUs: 2.5 },
  { name: "NVLink + 100GbE", intraBW: 300, interBW: 12.5, latUs: 8.0 },
  { name: "PCIe4 + 25GbE", intraBW: 24, interBW: 3.1, latUs: 18.0 },
];

const HIST_BUCKETS = [
  { label: "<1K", lo: 0, hi: 1024 },
  { label: "1–8K", lo: 1024, hi: 8 * 1024 },
  { label: "8–64K", lo: 8 * 1024, hi: 64 * 1024 },
  { label: "64–256K", lo: 64 * 1024, hi: 256 * 1024 },
  { label: "256K–1M", lo: 256 * 1024, hi: 1024 ** 2 },
  { label: "1–4M", lo: 1024 ** 2, hi: 4 * 1024 ** 2 },
  { label: ">4M", lo: 4 * 1024 ** 2, hi: Infinity },
];

/* ===================== Analytics Engine ===================== */
function distStats(arr) {
  const n = arr.length;
  if (!n) return { min:0, p10:0, p50:0, mean:0, p90:0, max:0, std:0, cv:0, maxAvg:1, gini:0, sum:0 };
  const s = arr.slice().sort((a, b) => a - b);
  const sum = s.reduce((a, b) => a + b, 0);
  const mean = sum / n;
  let varSum = 0;
  for (const x of s) varSum += (x - mean) * (x - mean);
  const std = Math.sqrt(varSum / n);
  const q = (p) => {
    const idx = p * (n - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return s[lo] + (s[hi] - s[lo]) * (idx - lo);
  };
  let giniNum = 0;
  for (let i = 0; i < n; i++) giniNum += (2 * (i + 1) - n - 1) * s[i];
  const gini = sum > 0 ? giniNum / (n * sum) : 0;
  return {
    min: s[0], p10: q(0.1), p50: q(0.5), mean, p90: q(0.9), max: s[n - 1],
    std, cv: mean > 0 ? (100 * std / mean) : 0,
    maxAvg: mean > 0 ? s[n - 1] / mean : 1,
    gini, sum
  };
}

function classifyPair(run, s, d) {
  if (s === d) return "self";
  const span = run.node_size || run.ranks;
  if (Math.floor(s / span) === Math.floor(d / span)) return "intra";
  if ((s % span) === (d % span)) return "rail";
  return "offrail";
}

function analyzeRun(run) {
  if (run._stats) return run._stats;
  const P = run.ranks;
  const S = run.node_size || P;
  const M = run.num_nodes || Math.ceil(P / S);
  const pb = run.peer_bytes || [];
  const pm = run.peer_msgs || [];
  const hasFull = pb.length === P * P && pm.length === P * P;

  const lanes = {
    intra:   { bytes: 0, msgs: 0, pairs: 0, possible: 0, vals: [] },
    rail:    { bytes: 0, msgs: 0, pairs: 0, possible: 0, vals: [] },
    offrail: { bytes: 0, msgs: 0, pairs: 0, possible: 0, vals: [] },
  };
  const hist = HIST_BUCKETS.map(() => ({
    pairs: { intra: 0, rail: 0, offrail: 0 },
    msgs:  { intra: 0, rail: 0, offrail: 0 },
    bytes: { intra: 0, rail: 0, offrail: 0 },
  }));

  const rankSent = new Float64Array(P);
  const rankRecv = new Float64Array(P);
  const rankIntraS = new Float64Array(P);
  const rankRailS = new Float64Array(P);
  const rankOffS = new Float64Array(P);
  const rankInterS = new Float64Array(P);
  const rankInterR = new Float64Array(P);
  const rankMsgsS = new Float64Array(P);
  const rankMsgsR = new Float64Array(P);
  const rankIntraM = new Float64Array(P);
  const rankInterM = new Float64Array(P);
  const rankFanout = new Int32Array(P);
  const rankTopPeer = new Int32Array(P).fill(-1);
  const rankTopBytes = new Float64Array(P);

  const nodeBytes = new Float64Array(M * M);
  const nodeMsgs = new Float64Array(M * M);
  const rails = Array.from({ length: S }, (_, lr) => ({
    lr, railBytes: 0, railMsgs: 0, offBytes: 0, offMsgs: 0, intraBytes: 0, intraMsgs: 0
  }));

  let selfBytes = 0, selfMsgs = 0, nzPairs = 0, totalBytes = 0, totalMsgs = 0;
  let chunkPairs = 0, smallMsgPairs = 0;
  const CHUNK = 1024 ** 3; // kHostMpiChunk = 1 GiB
  let busiest = { s: 0, d: 0, b: 0, m: 0, cls: "intra" };
  let maxAsym = { s: 0, d: 0, diff: 0, ab: 0, fwd: 0, rev: 0 };
  let asymSum = 0, asymCount = 0;
  let bidir = 0;
  const allPairBytes = [];
  const allHot = [];
  const allAsym = [];
  const allMsgs = [];

  for (let s = 0; s < P; s++) {
    const ns = Math.floor(s / S), ls = s % S;
    for (let d = 0; d < P; d++) {
      const idx = s * P + d;
      const b = hasFull ? (pb[idx] || 0) : 0;
      const m = hasFull ? (pm[idx] || 0) : 0;
      if (s === d) { selfBytes += b; selfMsgs += m; continue; }
      const cls = classifyPair(run, s, d);
      lanes[cls].possible++;
      const nd = Math.floor(d / S);
      nodeBytes[ns * M + nd] += b;
      nodeMsgs[ns * M + nd] += m;

      totalBytes += b;
      totalMsgs += m;
      rankSent[s] += b;
      rankRecv[d] += b;
      rankMsgsS[s] += m;
      rankMsgsR[d] += m;

      if (cls === "intra") {
        rankIntraS[s] += b; rankIntraM[s] += m;
        rails[ls].intraBytes += b; rails[ls].intraMsgs += m;
      } else {
        rankInterS[s] += b; rankInterR[d] += b; rankInterM[s] += m;
        if (cls === "rail") {
          rankRailS[s] += b;
          rails[ls].railBytes += b; rails[ls].railMsgs += m;
        } else {
          rankOffS[s] += b;
          rails[ls].offBytes += b; rails[ls].offMsgs += m;
        }
      }

      if (b > 0) {
        nzPairs++;
        rankFanout[s]++;
        lanes[cls].bytes += b;
        lanes[cls].msgs += m;
        lanes[cls].pairs++;
        lanes[cls].vals.push(b);
        allPairBytes.push(b);
        if (b >= CHUNK) chunkPairs++;
        const avgM = m > 0 ? b / m : b;
        if (avgM < 64 * 1024) smallMsgPairs++;
        for (let bi = 0; bi < HIST_BUCKETS.length; bi++) {
          if (avgM >= HIST_BUCKETS[bi].lo && avgM < HIST_BUCKETS[bi].hi) {
            hist[bi].pairs[cls]++;
            hist[bi].msgs[cls] += m;
            hist[bi].bytes[cls] += b;
            break;
          }
        }
        if (b > rankTopBytes[s]) { rankTopBytes[s] = b; rankTopPeer[s] = d; }
        if (b > busiest.b) busiest = { s, d, b, m, cls };
        allHot.push({ s, d, b, m, cls });
        allMsgs.push({ s, d, b, m, cls });
      }
      if (d > s && hasFull) {
        const rev = pb[d * P + s] || 0;
        if (b > 0 && rev > 0) bidir++;
        const diff = b - rev;
        const ab = Math.abs(diff);
        asymSum += ab; asymCount++;
        if (ab > maxAsym.ab) maxAsym = { s, d, diff, ab, fwd: b, rev };
        allAsym.push({ s, d, diff, ab, fwd: b, rev, cls });
      }
    }
  }

  for (const k of ["intra", "rail", "offrail"]) {
    lanes[k].avgMsg = lanes[k].msgs > 0 ? lanes[k].bytes / lanes[k].msgs : 0;
    lanes[k].dist = distStats(lanes[k].vals);
    delete lanes[k].vals;
  }
  allHot.sort((a, b) => b.b - a.b);
  allMsgs.sort((a, b) => b.m - a.m);
  allAsym.sort((a, b) => b.ab - a.ab);
  allPairBytes.sort((a, b) => b - a);
  const top10Count = Math.max(1, Math.ceil(allPairBytes.length * 0.1));
  const top10Share = totalBytes > 0
    ? 100 * allPairBytes.slice(0, top10Count).reduce((a, b) => a + b, 0) / totalBytes : 0;

  const intraBytes = run.intra_bytes != null ? run.intra_bytes : lanes.intra.bytes;
  const interBytes = run.inter_bytes != null ? run.inter_bytes : (lanes.rail.bytes + lanes.offrail.bytes);
  const sumBytes = intraBytes + interBytes || totalBytes;
  const interShare = sumBytes > 0 ? (100 * interBytes / sumBytes) : 0;
  const railShareOfInter = interBytes > 0 ? (100 * lanes.rail.bytes / interBytes) : 0;
  const offShareOfInter = interBytes > 0 ? (100 * lanes.offrail.bytes / interBytes) : 0;

  const rankNet = Array.from({ length: P }, (_, r) => Math.abs(rankSent[r] - rankRecv[r]));
  const rankTotal = Array.from({ length: P }, (_, r) => rankSent[r] + rankRecv[r]);

  const nodes = Array.from({ length: M }, (_, ni) => {
    let intra = 0, interOut = 0, interIn = 0, msgsOut = 0, msgsIn = 0, hotPeer = -1, hotB = 0;
    for (let nj = 0; nj < M; nj++) {
      const b = nodeBytes[ni * M + nj];
      const m = nodeMsgs[ni * M + nj];
      if (ni === nj) { intra += b; msgsOut += m; }
      else {
        interOut += b; msgsOut += m;
        interIn += nodeBytes[nj * M + ni];
        msgsIn += nodeMsgs[nj * M + ni];
        if (b > hotB) { hotB = b; hotPeer = nj; }
      }
    }
    return {
      id: ni, r0: ni * S, r1: Math.min(P - 1, (ni + 1) * S - 1),
      intra, interOut, interIn, net: interOut - interIn,
      msgsOut, msgsIn, avgMsg: msgsOut > 0 ? (intra + interOut) / msgsOut : 0,
      hotPeer, hotB
    };
  });

  const stats = {
    P, S, M, hasFull,
    intraBytes, interBytes, totalBytes: sumBytes,
    totalMsgs, avgMsg: totalMsgs > 0 ? sumBytes / totalMsgs : 0,
    interShare, railShareOfInter, offShareOfInter,
    selfBytes, selfMsgs, nzPairs, possiblePairs: P * Math.max(0, P - 1),
    density: P > 1 ? 100 * nzPairs / (P * (P - 1)) : 0,
    bidir, chunkPairs, smallMsgShare: nzPairs > 0 ? 100 * smallMsgPairs / nzPairs : 0,
    lanes, hist, busiest, maxAsym, asymMean: asymCount > 0 ? asymSum / asymCount : 0,
    top1Share: sumBytes > 0 ? 100 * busiest.b / sumBytes : 0,
    top10Share,
    topHot: allHot.slice(0, 12),
    topMsgs: allMsgs.slice(0, 12),
    topAsym: allAsym.slice(0, 12),
    rankSent, rankRecv, rankIntraS, rankRailS, rankOffS, rankInterS, rankInterR,
    rankMsgsS, rankMsgsR, rankIntraM, rankInterM, rankFanout, rankTopPeer, rankTopBytes,
    sentDist: distStats(Array.from(rankSent)),
    recvDist: distStats(Array.from(rankRecv)),
    totalDist: distStats(rankTotal),
    msgDist: distStats(Array.from(rankMsgsS)),
    netDist: distStats(rankNet),
    nodeBytes, nodeMsgs, nodes, rails,
    effGBs: run.ms_total > 0 ? (sumBytes / (1024 ** 3)) / (run.ms_total / 1000) : 0,
    interGBs: run.ms_total > 0 ? (interBytes / (1024 ** 3)) / (run.ms_total / 1000) : 0,
    msgsPerSec: run.ms_total > 0 ? totalMsgs / (run.ms_total / 1000) : 0,
    bytesPerCut: run.cut > 0 ? sumBytes / run.cut : 0,
  };
  run._stats = stats;
  return stats;
}

function parityGroup(run) {
  const key = `${run.graph}|${run.ranks}|${run.k}|${run.seed}|${run.vcycles}`;
  const peers = RUNS.filter(r => `${r.graph}|${r.ranks}|${r.k}|${r.seed}|${r.vcycles}` === key);
  const hashes = new Set(peers.map(r => r.part_hash));
  const cuts = new Set(peers.map(r => r.cut));
  return { peers, count: peers.length, ok: hashes.size === 1 && cuts.size === 1, hashes, cuts };
}

function findPairedRun(run) {
  const wantTT = run.two_tier ? 0 : 1;
  return RUNS.findIndex(r =>
    r.graph === run.graph &&
    r.ranks === run.ranks &&
    r.node_size === run.node_size &&
    r.k === run.k &&
    r.seed === run.seed &&
    r.vcycles === run.vcycles &&
    (r.two_tier ? 1 : 0) === wantTT
  );
}

function hockneyEst(run, params) {
  const st = analyzeRun(run);
  const intraBps = params.intraBW * 1e9;
  const interBps = params.interBW * 1e9;
  const alpha = params.latUs * 1e-6;
  let maxRankS = 0, maxRankIntra = 0, maxRankInter = 0, maxRankLat = 0;
  for (let r = 0; r < st.P; r++) {
    const tIntra = st.rankIntraS[r] / intraBps;
    const tInter = st.rankInterS[r] / interBps;
    const tLat = st.rankMsgsS[r] * alpha;
    const tot = tIntra + tInter + tLat;
    if (tot > maxRankS) {
      maxRankS = tot; maxRankIntra = tIntra; maxRankInter = tInter; maxRankLat = tLat;
    }
  }
  const aggIntra = st.intraBytes / intraBps;
  const aggInter = st.interBytes / interBps;
  const aggLat = st.totalMsgs * alpha;
  return {
    rankMs: maxRankS * 1000,
    rankIntraMs: maxRankIntra * 1000,
    rankInterMs: maxRankInter * 1000,
    rankLatMs: maxRankLat * 1000,
    aggMs: (aggIntra + aggInter + aggLat) * 1000,
  };
}

/* ===================== App State ===================== */
const state = {
  current: 0,
  graph: RUNS.length ? RUNS[0].graph : "",
  tab: "overview",
  histMetric: "pairs",
  hock: { intraBW: 450, interBW: 50, latUs: 1.8 },
  mat: { scope: "rank", metric: "bytes", scale: "sqrt", filter: "all", zoom: "fit", grid: true, pinS: 0, pinD: 1, hovS: null, hovD: null, inspDir: "out" },
  nrHotMode: "hot",
  rkSortBar: "id",
  rkTblCol: "rank",
  rkTblDir: 1,
  cmpScope: "graph",
  cmpMode: "all",
  cmpNorm: "abs",
  cmpCol: "ranks",
  cmpDir: 1,
};

// Default to most interesting multi-node run if present (e.g. sk-2005 32/64 tt1, else first)
if (RUNS.length) {
  const pref = RUNS.findIndex(r => r.graph === "sk-2005" && r.ranks === 64 && r.two_tier);
  state.current = pref >= 0 ? pref : 0;
  state.graph = RUNS[state.current].graph;
  const st0 = analyzeRun(RUNS[state.current]);
  state.mat.pinS = st0.busiest.s;
  state.mat.pinD = st0.busiest.d;
}

/* ===================== Header & Tabs ===================== */
function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove("show"), 1800);
}

function renderTopbar() {
  const graphs = [...new Set(RUNS.map(r => r.graph))];
  const gseg = document.getElementById("graph-seg");
  gseg.innerHTML = graphs.map(g =>
    `<button type="button" data-g="${esc(g)}" aria-pressed="${g === state.graph}">${esc(g)}</button>`
  ).join("");
  gseg.querySelectorAll("button").forEach(b => {
    b.addEventListener("click", () => {
      state.graph = b.dataset.g;
      const idx = RUNS.findIndex(r => r.graph === state.graph);
      if (idx >= 0) selectRun(idx);
    });
  });

  const sel = document.getElementById("run-select");
  const gRuns = RUNS.map((r, i) => ({ r, i })).filter(x => x.r.graph === state.graph);
  sel.innerHTML = gRuns.map(({ r, i }) => {
    const mode = r.two_tier ? "tt1" : "flat";
    return `<option value="${i}" ${i === state.current ? "selected" : ""}>${r.num_nodes}×${r.node_size} (${r.ranks}p) · ${mode} · cut ${r.cut.toLocaleString()}</option>`;
  }).join("");

  const run = RUNS[state.current];
  const pg = parityGroup(run);
  const modeCls = run.two_tier ? "sky" : "amber";
  const modeLbl = run.two_tier ? "two-tier" : "flat";
  const parCls = pg.count > 1 ? (pg.ok ? "green" : "rose") : "";
  const parLbl = pg.count > 1 ? (pg.ok ? `✓ parity ${pg.count}/${pg.count}` : `✗ hash mismatch`) : "solo config";
  document.getElementById("badges").innerHTML = `
    <span class="badge ${modeCls}">${modeLbl}</span>
    <span class="badge ${parCls}" title="FNV-1a part_hash checked across all layouts &amp; modes for (${esc(run.graph)}, P=${run.ranks}, k=${run.k}, seed=${run.seed}, vc=${run.vcycles})">${parLbl}</span>
    <span class="badge">k=${run.k} s=${run.seed} vc=${run.vcycles}</span>
    <button class="pill-btn" id="open-cli" title="Show eval_gpu command &amp; export CSV">CLI / CSV</button>
  `;
  document.getElementById("open-cli").addEventListener("click", openModal);
}

function selectRun(idx) {
  state.current = (idx + RUNS.length) % RUNS.length;
  state.graph = RUNS[state.current].graph;
  const st = analyzeRun(RUNS[state.current]);
  state.mat.pinS = state.mat.scope === "node" ? Math.floor(st.busiest.s / st.S) : st.busiest.s;
  state.mat.pinD = state.mat.scope === "node" ? Math.floor(st.busiest.d / st.S) : st.busiest.d;
  if (state.mat.pinS >= (state.mat.scope === "node" ? st.M : st.P)) state.mat.pinS = 0;
  if (state.mat.pinD >= (state.mat.scope === "node" ? st.M : st.P)) state.mat.pinD = 0;
  if (state.mat.metric === "delta" && findPairedRun(RUNS[state.current]) < 0) state.mat.metric = "bytes";
  render();
}

function setTab(t) {
  state.tab = t;
  document.querySelectorAll(".tab").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === t ? "true" : "false"));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + t));
  renderActiveTab();
}

/* ===================== Tab 1: Overview ===================== */
function renderOverview() {
  const run = RUNS[state.current];
  const st = analyzeRun(run);
  const pg = parityGroup(run);
  const pTot = st.totalBytes || 1;
  const pIntra = 100 * st.intraBytes / pTot;
  const pRail = 100 * st.lanes.rail.bytes / pTot;
  const pOff = 100 * st.lanes.offrail.bytes / pTot;

  document.getElementById("ov-kpis").innerHTML = `
    <div class="kpi">
      <div class="lbl"><span>Cross-node share</span><span class="mono">${run.num_nodes}&times;${run.node_size}</span></div>
      <div class="val" style="color:${st.interBytes > 0 ? COLORS.amber : COLORS.teal}">${fmtPct(st.interShare)}</div>
      <div class="bar sm" title="Teal: on-node · Sky: bridge-rail · Amber: off-rail">
        <i style="width:${pIntra}%;background:${COLORS.intra}"></i>
        <i style="width:${pRail}%;background:${COLORS.rail}"></i>
        <i style="width:${pOff}%;background:${COLORS.offrail}"></i>
      </div>
    </div>
    <div class="kpi">
      <div class="lbl"><span>Total volume</span><span class="mono">${st.effGBs.toFixed(2)} GiB/s</span></div>
      <div class="val">${fmtB(st.totalBytes)}</div>
      <div class="sub">${fmtBShort(st.intraBytes)} intra &middot; ${fmtBShort(st.interBytes)} inter</div>
    </div>
    <div class="kpi">
      <div class="lbl"><span>Messages</span><span class="mono">${fmtN(st.msgsPerSec)}/s</span></div>
      <div class="val">${fmtN(st.totalMsgs)}</div>
      <div class="sub">avg ${fmtB(st.avgMsg)} &middot; ${st.nzPairs}/${st.possiblePairs} pairs</div>
    </div>
    <div class="kpi">
      <div class="lbl"><span>Send skew (max/avg)</span><span class="mono">Gini ${st.sentDist.gini.toFixed(2)}</span></div>
      <div class="val ${st.sentDist.maxAvg > 1.5 ? 'warn' : ''}">${st.sentDist.maxAvg.toFixed(2)}&times;</div>
      <div class="sub">${fmtBShort(st.sentDist.min)}..${fmtBShort(st.sentDist.max)} (avg ${fmtBShort(st.sentDist.mean)})</div>
    </div>
    <div class="kpi">
      <div class="lbl"><span>Cut &amp; hash</span><span class="mono">${pg.count > 1 ? (pg.ok ? '<span class="good">✓</span>' : '<span class="bad">✗</span>') : ''}</span></div>
      <div class="val">${run.cut.toLocaleString()}</div>
      <div class="sub mono">${run.part_hash.slice(0, 12)}&hellip; &middot; ${fmtBShort(st.bytesPerCut)}/cut</div>
    </div>
    <div class="kpi">
      <div class="lbl"><span>Host-emulated time</span><span class="mono">${run.two_tier ? "tt=1" : "flat"}</span></div>
      <div class="val">${fmtMs(run.ms_total)}</div>
      <div class="sub">${run.peak_dev_mb != null ? run.peak_dev_mb.toFixed(0) + " MB HBM · " : ""}${run.coarse_n != null ? "coarse " + run.coarse_n + " · " : ""}host RAM copy</div>
    </div>`;

  // Panel A: 3-lane table
  const laneRows = [
    { key: "intra", name: "On-node", desc: "node_comm / NVLink", col: COLORS.intra, bytes: st.intraBytes, pctInter: "—" },
    { key: "rail", name: "Cross · Bridge rail", desc: "same local_rank", col: COLORS.rail, bytes: st.lanes.rail.bytes, pctInter: st.interBytes > 0 ? fmtPct(st.railShareOfInter) : "—" },
    { key: "offrail", name: "Cross · Off-rail", desc: "diff local_rank", col: COLORS.offrail, bytes: st.lanes.offrail.bytes, pctInter: st.interBytes > 0 ? fmtPct(st.offShareOfInter) : "—" },
  ];
  document.getElementById("ov-lanes").innerHTML = `
    <table class="dt">
      <thead><tr><th>Lane</th><th>Bytes</th><th>% Tot</th><th>% Inter</th><th>Msgs</th><th>Avg Msg</th><th>Pairs</th><th>Max Pair</th></tr></thead>
      <tbody>
        ${laneRows.map(l => {
          const d = st.lanes[l.key];
          return `<tr>
            <td><span class="sw" style="background:${l.col}"></span><b>${l.name}</b> <span class="faint" style="font-size:10px">${l.desc}</span></td>
            <td class="mono">${fmtB(l.bytes)}</td>
            <td>${fmtPct(100 * l.bytes / pTot)}</td>
            <td>${l.pctInter}</td>
            <td class="mono">${fmtN(d.msgs)}</td>
            <td class="mono">${d.msgs > 0 ? fmtB(d.avgMsg) : "—"}</td>
            <td class="mono">${d.pairs}/${d.possible}</td>
            <td class="mono">${d.dist.max > 0 ? fmtB(d.dist.max) : "—"}</td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>
    <div style="margin-top:10px">
      <div class="bar" style="height:10px">
        <i style="width:${pIntra}%;background:${COLORS.intra}" title="On-node ${fmtPct(pIntra)}"></i>
        <i style="width:${pRail}%;background:${COLORS.rail}" title="Bridge-rail ${fmtPct(pRail)}"></i>
        <i style="width:${pOff}%;background:${COLORS.offrail}" title="Off-rail ${fmtPct(pOff)}"></i>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:10.5px;color:var(--muted);margin-top:4px;font-variant-numeric:tabular-nums">
        <span><span class="sw" style="background:${COLORS.intra}"></span>On-node ${fmtPct(pIntra)}</span>
        <span><span class="sw" style="background:${COLORS.rail}"></span>Bridge-rail ${fmtPct(pRail)}</span>
        <span><span class="sw" style="background:${COLORS.offrail}"></span>Off-rail ${fmtPct(pOff)}</span>
      </div>
    </div>`;

  const laneInsight = st.M <= 1
    ? "Single virtual node (num_nodes=1): all traffic is intra-node."
    : run.two_tier
      ? `Two-tier routes ${fmtPct(st.railShareOfInter)} of cross-node bytes via matching local_rank rails; ${fmtPct(st.offShareOfInter)} bypasses rails (${fmtN(st.lanes.offrail.msgs)} msgs).`
      : `Flat all-to-all splits cross-node traffic evenly across rails (${fmtPct(st.railShareOfInter)} same-rail vs ${fmtPct(st.offShareOfInter)} off-rail).`;
  document.getElementById("ov-lanes-note").innerHTML = `<span>${laneInsight}</span><span class="mono">top-10% pairs: ${fmtPct(st.top10Share)}</span>`;

  // Panel B: Flat vs Two-Tier Paired Comparison
  const pIdx = findPairedRun(run);
  const pTitle = document.getElementById("ov-pair-title");
  const pHint = document.getElementById("ov-pair-hint");
  const pBody = document.getElementById("ov-pair");
  const pNote = document.getElementById("ov-pair-note");

  if (pIdx >= 0) {
    const partner = RUNS[pIdx];
    const flatR = run.two_tier ? partner : run;
    const ttR = run.two_tier ? run : partner;
    const fS = analyzeRun(flatR), tS = analyzeRun(ttR);
    pTitle.textContent = `Flat vs Two-Tier (${run.num_nodes}×${run.node_size}, P=${run.ranks})`;
    pHint.textContent = `Viewing ${run.two_tier ? "two-tier" : "flat"}`;
    const ratio = (a, b) => b > 0 ? a / b : 0;
    const interDelta = fS.interBytes > 0 ? 100 * (tS.interBytes - fS.interBytes) / fS.interBytes : 0;
    const offDelta = fS.lanes.offrail.bytes > 0 ? 100 * (tS.lanes.offrail.bytes - fS.lanes.offrail.bytes) / fS.lanes.offrail.bytes : 0;
    const offMsgRed = ratio(fS.lanes.offrail.msgs, tS.lanes.offrail.msgs);
    const msgRed = ratio(fS.totalMsgs, tS.totalMsgs);
    const avgUp = ratio(tS.avgMsg, fS.avgMsg);
    const intraAmp = ratio(tS.intraBytes, fS.intraBytes);
    const msDelta = fS.ms_total > 0 ? 100 * (tS.ms_total - fS.ms_total) / fS.ms_total : 0;
    const hashOk = flatR.part_hash === ttR.part_hash && flatR.cut === ttR.cut;

    pBody.innerHTML = `<div class="delta-grid">
      <div class="dcard"><div class="dl">Inter volume Δ</div><div class="dv ${Math.abs(interDelta) < 0.05 ? 'good' : ''}">${interDelta >= 0 ? "+" : ""}${interDelta.toFixed(2)}%</div><div class="ds">${fmtBShort(fS.interBytes)} → ${fmtBShort(tS.interBytes)}</div></div>
      <div class="dcard"><div class="dl">Total msgs</div><div class="dv good">${msgRed.toFixed(2)}&times; fewer</div><div class="ds">${fmtN(fS.totalMsgs)} → ${fmtN(tS.totalMsgs)}</div></div>
      <div class="dcard"><div class="dl">Avg msg size</div><div class="dv sky">${avgUp.toFixed(2)}&times; larger</div><div class="ds">${fmtBShort(fS.avgMsg)} → ${fmtBShort(tS.avgMsg)}</div></div>
      <div class="dcard"><div class="dl">Intra staging</div><div class="dv warn">${intraAmp.toFixed(2)}&times;</div><div class="ds">${fmtBShort(fS.intraBytes)} → ${fmtBShort(tS.intraBytes)}</div></div>
      <div class="dcard"><div class="dl">Off-rail msgs</div><div class="dv good">${offMsgRed.toFixed(1)}&times; fewer</div><div class="ds">${fmtN(fS.lanes.offrail.msgs)} → ${fmtN(tS.lanes.offrail.msgs)} (${offDelta.toFixed(0)}%)</div></div>
      <div class="dcard"><div class="dl">Host-copy time</div><div class="dv ${msDelta <= 0 ? 'good' : 'warn'}">${msDelta >= 0 ? "+" : ""}${msDelta.toFixed(1)}%</div><div class="ds">${fmtMs(fS.ms_total)} → ${fmtMs(tS.ms_total)}</div></div>
    </div>`;
    pNote.innerHTML = `<span class="${hashOk ? 'good' : 'bad'}">${hashOk ? "✓ Exact cut &amp; part_hash parity" : "✗ Hash mismatch!"}</span>
      <span style="display:flex;gap:6px">
        <button class="pill-btn" id="jump-partner">Switch to ${partner.two_tier ? "tt1" : "flat"}</button>
        <button class="pill-btn" id="jump-delta">Open Δ matrix</button>
      </span>`;
    document.getElementById("jump-partner").addEventListener("click", () => selectRun(pIdx));
    document.getElementById("jump-delta").addEventListener("click", () => { state.mat.metric = "delta"; setTab("matrix"); });
  } else {
    pTitle.textContent = `Same-Graph Peers (${run.graph})`;
    pHint.textContent = "No exact flat/tt1 partner";
    const sibs = RUNS.map((r, i) => ({ r, i })).filter(x => x.r.graph === run.graph && x.r.ranks === run.ranks);
    pBody.innerHTML = `<table class="dt">
      <thead><tr><th>Layout</th><th>Mode</th><th>Inter%</th><th>Msgs</th><th>Avg Msg</th><th>Time</th><th>Hash</th></tr></thead>
      <tbody>${sibs.map(({ r, i }) => {
        const s = analyzeRun(r);
        return `<tr class="click ${i === state.current ? 'sel' : ''}" data-i="${i}">
          <td class="mono">${r.num_nodes}&times;${r.node_size}</td>
          <td>${r.two_tier ? '<span class="sky">tt1</span>' : '<span class="amber">flat</span>'}</td>
          <td>${fmtPct(s.interShare)}</td>
          <td class="mono">${fmtN(s.totalMsgs)}</td>
          <td class="mono">${fmtBShort(s.avgMsg)}</td>
          <td class="mono">${fmtMs(r.ms_total)}</td>
          <td class="mono muted">${r.part_hash.slice(0, 6)}</td>
        </tr>`;
      }).join("")}</tbody></table>`;
    pBody.querySelectorAll("tr.click").forEach(tr => tr.addEventListener("click", () => selectRun(+tr.dataset.i)));
    pNote.innerHTML = `<span>${sibs.length} run(s) at P=${run.ranks} for ${esc(run.graph)}.</span><span class="mono">${pg.ok ? '✓ parity' : 'check'}</span>`;
  }

  // Panel C: Message Size Histogram
  drawHistogram(st);

  // Panel D: Hockney Estimator + Executable Spec
  renderHockneyAndSpec(run, st, pIdx >= 0 ? RUNS[pIdx] : null);
}

function drawHistogram(st) {
  const svg = document.getElementById("ov-hist");
  const m = state.histMetric;
  const W = 560, H = 190, pl = 44, pr = 12, pt = 14, pb = 26;
  const iw = W - pl - pr, ih = H - pt - pb;
  const totals = st.hist.map(b => b[m].intra + b[m].rail + b[m].offrail);
  const maxV = Math.max(1, ...totals);
  const bw = iw / st.hist.length;
  let out = "";
  for (let t = 0; t <= 4; t++) {
    const y = pt + ih - (ih * t) / 4;
    const v = (maxV * t) / 4;
    const lbl = m === "bytes" ? fmtBShort(v) : fmtN(v);
    out += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="${COLORS.line}" stroke-width="1"/>`;
    out += `<text x="${pl - 6}" y="${y + 3}" fill="${COLORS.muted}" font-size="9.5" text-anchor="end" font-family="ui-monospace,monospace">${lbl}</text>`;
  }
  st.hist.forEach((b, i) => {
    const x = pl + i * bw + 7;
    const w = Math.max(10, bw - 14);
    let yCur = pt + ih;
    for (const k of ["intra", "rail", "offrail"]) {
      const val = b[m][k];
      if (val <= 0) continue;
      const h = (val / maxV) * ih;
      yCur -= h;
      const fmtVal = m === "bytes" ? fmtB(val) : fmtN(val);
      out += `<rect x="${x}" y="${yCur}" width="${w}" height="${Math.max(1, h)}" rx="1.5" fill="${COLORS[k]}"><title>${HIST_BUCKETS[i].label} · ${k}: ${fmtVal}</title></rect>`;
    }
    const tot = totals[i];
    if (tot > 0) {
      out += `<text x="${x + w / 2}" y="${Math.max(pt + 8, yCur - 3)}" fill="${COLORS.muted}" font-size="9" text-anchor="middle" font-family="ui-monospace,monospace">${m === "bytes" ? fmtBShort(tot) : fmtN(tot)}</text>`;
    }
    out += `<text x="${x + w / 2}" y="${H - 8}" fill="${COLORS.muted}" font-size="10" text-anchor="middle">${HIST_BUCKETS[i].label}</text>`;
  });
  svg.innerHTML = out;
  document.getElementById("ov-hist-note").innerHTML = `
    <span>Small-msg pairs (&lt;64 KiB avg): <b>${fmtPct(st.smallMsgShare)}</b></span>
    <span>Pair density: <b>${fmtPct(st.density)}</b> &middot; Asym mean: <b>${fmtBShort(st.asymMean)}</b></span>`;
}

function renderHockneyAndSpec(run, st, partner) {
  const h = state.hock;
  const est = hockneyEst(run, h);
  let cmpHtml = "";
  if (partner) {
    const pe = hockneyEst(partner, h);
    const flatE = run.two_tier ? pe : est;
    const ttE = run.two_tier ? est : pe;
    const sp = ttE.rankMs > 0 ? flatE.rankMs / ttE.rankMs : 1;
    cmpHtml = `<span class="${sp >= 1 ? 'good' : 'warn'} mono">Two-tier est. <b>${sp.toFixed(2)}&times;</b> ${sp >= 1 ? "faster" : "slower"} (${fmtMs(flatE.rankMs)} → ${fmtMs(ttE.rankMs)})</span>`;
  }
  const extra = [];
  if (run.n != null) extra.push(`<div><span>n</span><b>${run.n.toLocaleString()}</b></div>`);
  if (run.nnets != null) extra.push(`<div><span>nnets</span><b>${run.nnets.toLocaleString()}</b></div>`);
  if (run.pins != null) extra.push(`<div><span>pins</span><b>${fmtN(run.pins)}</b></div>`);
  if (run.k > 2 || run.km1 !== run.cut) extra.push(`<div><span>km1</span><b>${run.km1.toLocaleString()}</b></div>`);
  if (run.imb != null) extra.push(`<div><span>imb</span><b>${(run.imb * 100).toFixed(2)}%</b></div>`);
  if (run.eps != null) extra.push(`<div><span>eps</span><b>${run.eps}</b></div>`);
  if (run.rma_counts != null) extra.push(`<div><span>rma_counts</span><b>${run.rma_counts}</b></div>`);
  if (run.bridge_mpi != null) extra.push(`<div><span>bridge_mpi</span><b>${run.bridge_mpi}</b></div>`);

  document.getElementById("ov-hock").innerHTML = `
    <div class="preset-row">${HOCK_PRESETS.map((p, i) =>
      `<button class="pill-btn" data-pre="${i}">${p.name}</button>`
    ).join("")}</div>
    <div class="hock-controls">
      <div class="slider-box">
        <label><span>Intra BW</span><b>${h.intraBW} GB/s</b></label>
        <input type="range" id="hk-intra" min="10" max="900" step="10" value="${h.intraBW}">
      </div>
      <div class="slider-box">
        <label><span>Inter BW</span><b>${h.interBW} GB/s</b></label>
        <input type="range" id="hk-inter" min="1" max="200" step="1" value="${h.interBW}">
      </div>
      <div class="slider-box">
        <label><span>Latency &alpha;</span><b>${h.latUs.toFixed(1)} &mu;s</b></label>
        <input type="range" id="hk-lat" min="0.5" max="50" step="0.5" value="${h.latUs}">
      </div>
    </div>
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:11.5px;margin-bottom:4px">
      <span>Bottleneck rank: <b class="mono">${fmtMs(est.rankMs)}</b> <span class="faint">(intra ${fmtMs(est.rankIntraMs)} · inter ${fmtMs(est.rankInterMs)} · lat ${fmtMs(est.rankLatMs)})</span></span>
      ${cmpHtml}
    </div>
    <div class="bar sm">
      <i style="width:${100 * est.rankIntraMs / (est.rankMs || 1)}%;background:${COLORS.intra}"></i>
      <i style="width:${100 * est.rankInterMs / (est.rankMs || 1)}%;background:${COLORS.rail}"></i>
      <i style="width:${100 * est.rankLatMs / (est.rankMs || 1)}%;background:${COLORS.rose}"></i>
    </div>
    <div class="kv-grid">
      <div><span>self_sends</span><b class="${st.selfMsgs === 0 ? 'good' : 'warn'}">${st.selfMsgs}</b></div>
      <div><span>&ge;1GiB pairs</span><b class="${st.chunkPairs > 0 ? 'warn' : ''}">${st.chunkPairs}</b></div>
      <div><span>busiest</span><b>${st.busiest.s}→${st.busiest.d} (${fmtBShort(st.busiest.b)})</b></div>
      <div><span>top-1 share</span><b>${fmtPct(st.top1Share)}</b></div>
      <div><span>bidir pairs</span><b>${st.bidir}/${st.possiblePairs / 2}</b></div>
      <div><span>max |s−d|</span><b>${fmtBShort(st.maxAsym.ab)}</b></div>
      ${extra.join("")}
    </div>`;

  const bind = (id, key) => {
    document.getElementById(id).addEventListener("input", (e) => {
      state.hock[key] = parseFloat(e.target.value);
      renderHockneyAndSpec(run, st, partner);
    });
  };
  bind("hk-intra", "intraBW");
  bind("hk-inter", "interBW");
  bind("hk-lat", "latUs");
  document.querySelectorAll("[data-pre]").forEach(b => {
    b.addEventListener("click", () => {
      const p = HOCK_PRESETS[+b.dataset.pre];
      state.hock = { intraBW: p.intraBW, interBW: p.interBW, latUs: p.latUs };
      renderHockneyAndSpec(run, st, partner);
    });
  });
}

/* ===================== Tab 2: Canvas Matrix ===================== */
function matValue(run, partner, s, d, scope, metric, filter) {
  const st = analyzeRun(run);
  const P = st.P, S = st.S, M = st.M;
  const cls = scope === "node" ? (s === d ? "intra" : "inter") : classifyPair(run, s, d);
  if (scope === "rank" && s !== d) {
    if (filter === "intra" && cls !== "intra") return null;
    if (filter === "inter" && cls === "intra") return null;
    if (filter === "rail" && cls !== "rail") return null;
    if (filter === "offrail" && cls !== "offrail") return null;
  } else if (scope === "node" && s !== d) {
    if (filter === "intra") return null;
  } else if (scope === "node" && s === d) {
    if (filter === "inter" || filter === "rail" || filter === "offrail") return null;
  }

  const getB = (r, a, b) => scope === "node"
    ? analyzeRun(r).nodeBytes[a * M + b]
    : (r.peer_bytes[a * P + b] || 0);
  const getM = (r, a, b) => scope === "node"
    ? analyzeRun(r).nodeMsgs[a * M + b]
    : (r.peer_msgs[a * P + b] || 0);

  if (metric === "bytes") return { v: getB(run, s, d), cls };
  if (metric === "msgs") return { v: getM(run, s, d), cls };
  if (metric === "avg") {
    const m = getM(run, s, d), b = getB(run, s, d);
    return { v: m > 0 ? b / m : 0, cls };
  }
  if (metric === "asym") return { v: getB(run, s, d) - getB(run, d, s), cls };
  if (metric === "delta" && partner) return { v: getB(run, s, d) - getB(partner, s, d), cls };
  return { v: 0, cls };
}

function normVal(v, maxAbs, scale) {
  if (maxAbs <= 0) return 0;
  const x = Math.min(1, Math.abs(v) / maxAbs);
  if (scale === "log") return x <= 0 ? 0 : Math.log10(1 + x * 999) / 3;
  if (scale === "sqrt") return Math.sqrt(x);
  return x;
}

function colorForCell(v, cls, maxAbs, metric, scale) {
  if (v == null) return "#0a0e14";
  if (v === 0) return "#101620";
  const t = normVal(v, maxAbs, scale);
  if (metric === "asym" || metric === "delta") {
    // Positive = teal, Negative = rose
    const a = (0.16 + 0.84 * t).toFixed(3);
    return v > 0 ? `rgba(45,212,191,${a})` : `rgba(251,113,133,${a})`;
  }
  const a = (0.14 + 0.86 * t).toFixed(3);
  if (cls === "intra") return `rgba(45,212,191,${a})`;
  if (cls === "rail") return `rgba(96,165,250,${a})`;
  return `rgba(245,185,66,${a})`;
}

let matLayout = null;
function renderMatrix() {
  const run = RUNS[state.current];
  const st = analyzeRun(run);
  const pIdx = findPairedRun(run);
  const partner = pIdx >= 0 ? RUNS[pIdx] : null;
  document.getElementById("btn-mat-delta").disabled = !partner;
  if (!partner && state.mat.metric === "delta") state.mat.metric = "bytes";

  // Sync segmented buttons
  const syncSeg = (id, val) => document.querySelectorAll(`#${id} button`).forEach(b =>
    b.setAttribute("aria-pressed", b.dataset.v === val ? "true" : "false")
  );
  syncSeg("mat-scope", state.mat.scope);
  syncSeg("mat-metric", state.mat.metric);
  syncSeg("mat-scale", state.mat.scale);
  syncSeg("mat-filter", state.mat.filter);
  syncSeg("mat-zoom", state.mat.zoom);

  const N = state.mat.scope === "node" ? st.M : st.P;
  if (state.mat.pinS >= N) state.mat.pinS = 0;
  if (state.mat.pinD >= N) state.mat.pinD = 0;

  const wrap = document.getElementById("canvas-wrap");
  wrap.classList.toggle("zoomed", state.mat.zoom !== "fit");
  const canvas = document.getElementById("heat");
  const dpr = window.devicePixelRatio || 1;
  const padL = N > 32 ? 32 : 28, padT = 26, padR = 14, padB = 14;
  const availW = Math.max(240, wrap.clientWidth - padL - padR - 4);
  const availH = Math.max(240, wrap.clientHeight - padT - padB - 4);
  const showGap = state.mat.grid && state.mat.scope === "rank" && st.M > 1;
  const gapPx = showGap ? (N >= 64 ? 1.5 : 2.5) : 0;
  const numGaps = showGap ? st.M - 1 : 0;

  let cell;
  if (state.mat.zoom === "fit") {
    cell = Math.min((availW - numGaps * gapPx) / N, (availH - numGaps * gapPx) / N);
    cell = Math.max(3, Math.min(48, cell));
  } else {
    const base = N >= 64 ? 12 : (N >= 32 ? 18 : 26);
    cell = base * parseInt(state.mat.zoom, 10);
  }

  const gridPx = N * cell + numGaps * gapPx;
  const W = Math.ceil(padL + gridPx + padR);
  const H = Math.ceil(padT + gridPx + padB);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  canvas.style.width = W + "px";
  canvas.style.height = H + "px";
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  // Precompute maxAbs for normalization
  let maxAbs = 0;
  const grid = new Array(N * N);
  for (let s = 0; s < N; s++) {
    for (let d = 0; d < N; d++) {
      const obj = matValue(run, partner, s, d, state.mat.scope, state.mat.metric, state.mat.filter);
      grid[s * N + d] = obj;
      if (obj && Math.abs(obj.v) > maxAbs) maxAbs = Math.abs(obj.v);
    }
  }

  const posOf = (i) => showGap ? i * cell + Math.floor(i / st.S) * gapPx : i * cell;
  matLayout = { N, cell, gapPx, showGap, padL, padT, gridPx, S: st.S, M: st.M, maxAbs, grid, posOf };

  // Cells
  for (let s = 0; s < N; s++) {
    const y = padT + posOf(s);
    for (let d = 0; d < N; d++) {
      const x = padL + posOf(d);
      const obj = grid[s * N + d];
      ctx.fillStyle = obj ? colorForCell(obj.v, obj.cls, maxAbs, state.mat.metric, state.mat.scale) : "#0a0e14";
      ctx.fillRect(x, y, Math.max(1, cell - (cell >= 6 ? 0.8 : 0.2)), Math.max(1, cell - (cell >= 6 ? 0.8 : 0.2)));
    }
  }

  // Node dividers
  if (showGap) {
    ctx.strokeStyle = "rgba(232,238,246,0.22)";
    ctx.lineWidth = 1;
    for (let n = 1; n < st.M; n++) {
      const idx = n * st.S;
      const o = posOf(idx) - gapPx / 2;
      ctx.beginPath();
      ctx.moveTo(padL + o, padT); ctx.lineTo(padL + o, padT + gridPx);
      ctx.moveTo(padL, padT + o); ctx.lineTo(padL + gridPx, padT + o);
      ctx.stroke();
    }
  }

  // Axes labels (smart stride so labels never overlap)
  ctx.fillStyle = COLORS.muted;
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  const stride = state.mat.scope === "node" ? 1 : (cell >= 16 ? 1 : (cell >= 9 ? 2 : (cell >= 5 ? st.S : Math.max(st.S, 8))));
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  for (let i = 0; i < N; i += stride) {
    const cx = padL + posOf(i) + cell / 2;
    ctx.fillText(String(i), cx, padT - 6);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i < N; i += stride) {
    const cy = padT + posOf(i) + cell / 2;
    ctx.fillText(String(i), padL - 6, cy);
  }
  ctx.fillStyle = COLORS.muted;
  ctx.font = "9px system-ui,sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText(state.mat.scope === "node" ? "node→" : "s\\d", 4, padT - 6);

  // Pinned & hover crosshair
  const hs = state.mat.hovS, hd = state.mat.hovD;
  if (hs != null && hd != null && hs < N && hd < N) {
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT + posOf(hs), gridPx, cell);
    ctx.strokeRect(padL + posOf(hd), padT, cell, gridPx);
  }
  const ps = state.mat.pinS, pd = state.mat.pinD;
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.6;
  ctx.strokeRect(padL + posOf(pd) - 0.5, padT + posOf(ps) - 0.5, cell + 1, cell + 1);

  // Legend
  const isDiv = state.mat.metric === "asym" || state.mat.metric === "delta";
  const fmtV = (v) => state.mat.metric === "msgs" ? fmtN(v) : fmtBShort(v);
  document.getElementById("mat-legend").innerHTML = isDiv
    ? `<div class="ramp-wrap"><span>${fmtV(-maxAbs)}</span><span class="ramp" style="background:linear-gradient(90deg,var(--rose),#101620,var(--teal))"></span><span>+${fmtV(maxAbs)}</span></div>
       <span>${state.mat.metric === "delta" ? `Showing <b>${run.two_tier ? "tt1 − flat" : "flat − tt1"}</b> (teal = current higher, rose = partner higher)` : "Teal: s→d heavier · Rose: d→s heavier"}</span>`
    : `<div style="display:flex;gap:10px;align-items:center">
         <span><i class="sw" style="background:${COLORS.intra}"></i>On-node</span>
         <span><i class="sw" style="background:${COLORS.rail}"></i>Bridge-rail</span>
         <span><i class="sw" style="background:${COLORS.offrail}"></i>Off-rail</span>
       </div>
       <div class="ramp-wrap"><span>0</span><span class="ramp" style="background:linear-gradient(90deg,#101620,var(--teal))"></span><span>${fmtV(maxAbs)}</span> · <span class="muted">${cell.toFixed(1)}px cells (${N}&times;${N})</span></div>`;

  renderInspector();
}

function renderInspector() {
  const run = RUNS[state.current];
  const st = analyzeRun(run);
  const pIdx = findPairedRun(run);
  const partner = pIdx >= 0 ? RUNS[pIdx] : null;
  const scope = state.mat.scope;
  const s = state.mat.hovS != null ? state.mat.hovS : state.mat.pinS;
  const d = state.mat.hovD != null ? state.mat.hovD : state.mat.pinD;
  const N = scope === "node" ? st.M : st.P;
  if (s >= N || d >= N) return;

  const isNode = scope === "node";
  const label = isNode ? "Node" : "Rank";
  const cls = isNode ? (s === d ? "intra" : "inter") : classifyPair(run, s, d);
  const clsBadge = cls === "intra" ? `<span class="badge teal">on-node</span>`
    : cls === "rail" ? `<span class="badge sky">bridge rail</span>`
    : cls === "offrail" ? `<span class="badge amber">off-rail</span>`
    : cls === "inter" ? `<span class="badge amber">cross-node</span>`
    : `<span class="badge">self</span>`;

  document.getElementById("insp-title").textContent = `${label} ${s} → ${d}`;
  document.getElementById("insp-hint").textContent = state.mat.hovS != null ? "Hovering" : "Pinned · arrows move";

  const getB = (r, a, b) => isNode ? analyzeRun(r).nodeBytes[a * st.M + b] : (r.peer_bytes[a * st.P + b] || 0);
  const getM = (r, a, b) => isNode ? analyzeRun(r).nodeMsgs[a * st.M + b] : (r.peer_msgs[a * st.P + b] || 0);
  const fb = getB(run, s, d), fm = getM(run, s, d);
  const rb = getB(run, d, s), rm = getM(run, d, s);
  const sOutTot = isNode ? (st.nodes[s].intra + st.nodes[s].interOut) : st.rankSent[s];
  const dInTot = isNode ? (st.nodes[d].intra + st.nodes[d].interIn) : st.rankRecv[d];
  const asym = fb - rb;

  let deltaLine = "";
  if (partner) {
    const pb = getB(partner, s, d), pm = getM(partner, s, d);
    deltaLine = `<div style="font-size:11px;color:var(--muted);margin-bottom:8px;padding:5px 7px;background:var(--bg);border:1px solid var(--line);border-radius:6px;font-variant-numeric:tabular-nums">
      vs ${partner.two_tier ? "tt1" : "flat"}: <b class="${fb - pb >= 0 ? 'teal' : 'bad'}">${fb - pb >= 0 ? "+" : ""}${fmtB(fb - pb)}</b> · <b>${fm - pm >= 0 ? "+" : ""}${fmtN(fm - pm)}</b> msgs
    </div>`;
  }

  const topoNote = isNode
    ? `Ranks ${st.nodes[s].r0}–${st.nodes[s].r1} → ${st.nodes[d].r0}–${st.nodes[d].r1}`
    : `n${Math.floor(s / st.S)}:lr${s % st.S} → n${Math.floor(d / st.S)}:lr${d % st.S}`;

  // Peer list (outbound or inbound for s)
  const dir = state.mat.inspDir;
  const peers = [];
  for (let j = 0; j < N; j++) {
    if (j === s && !isNode) continue;
    const b = dir === "out" ? getB(run, s, j) : getB(run, j, s);
    const m = dir === "out" ? getM(run, s, j) : getM(run, j, s);
    if (b <= 0) continue;
    const pc = isNode ? (s === j ? "intra" : "offrail") : classifyPair(run, dir === "out" ? s : j, dir === "out" ? j : s);
    peers.push({ j, b, m, pc });
  }
  peers.sort((a, b) => b.b - a.b);
  const topScale = peers.length ? peers[0].b : 1;

  document.getElementById("insp-body").innerHTML = `
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
      <span class="mono muted" style="font-size:11px">${topoNote}</span>
      ${clsBadge}
    </div>
    <div class="inspector-pair">
      <div class="ip-box">
        <div class="dir">${s} → ${d} (fwd)</div>
        <div class="big">${fmtB(fb)}</div>
        <div class="tiny">${fmtN(fm)} msgs · avg ${fm > 0 ? fmtBShort(fb / fm) : "—"}</div>
        <div class="tiny">${sOutTot > 0 ? fmtPct(100 * fb / sOutTot) : "—"} of ${s} out</div>
      </div>
      <div class="ip-box">
        <div class="dir">${d} → ${s} (rev)</div>
        <div class="big">${fmtB(rb)}</div>
        <div class="tiny">${fmtN(rm)} msgs · avg ${rm > 0 ? fmtBShort(rb / rm) : "—"}</div>
        <div class="tiny">${dInTot > 0 ? fmtPct(100 * rb / dInTot) : "—"} of ${d} in</div>
      </div>
    </div>
    <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-bottom:8px;font-variant-numeric:tabular-nums">
      <span>Net (fwd−rev): <b class="${asym >= 0 ? 'teal' : 'bad'}">${asym >= 0 ? "+" : ""}${fmtBShort(asym)}</b></span>
      <span>Share of run: <b>${fmtPct(100 * fb / (st.totalBytes || 1), 2)}</b></span>
    </div>
    ${deltaLine}
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:5px">
      <span style="font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase">Top peers for ${label} ${s}</span>
      <div class="seg" id="insp-dir">
        <button data-v="out" aria-pressed="${dir === 'out'}">Out</button>
        <button data-v="in" aria-pressed="${dir === 'in'}">In</button>
      </div>
    </div>
    <div>${peers.slice(0, 10).map(p => `
      <div class="peer-row ${p.j === d ? 'active' : ''}" data-j="${p.j}">
        <span class="mono">${dir === "out" ? "→" : "←"} ${p.j}</span>
        <span class="bar sm"><i style="width:${100 * p.b / topScale}%;background:${COLORS[p.pc] || COLORS.offrail}"></i></span>
        <span class="mono" style="text-align:right">${fmtBShort(p.b)}</span>
        <span class="mono muted" style="text-align:right">${fmtN(p.m)}</span>
      </div>`).join("") || `<div class="muted" style="font-size:11px">No traffic</div>`}
    </div>`;

  document.querySelectorAll("#insp-dir button").forEach(b => {
    b.addEventListener("click", () => { state.mat.inspDir = b.dataset.v; renderInspector(); });
  });
  document.querySelectorAll(".peer-row").forEach(row => {
    row.addEventListener("click", () => {
      state.mat.pinS = s;
      state.mat.pinD = +row.dataset.j;
      renderMatrix();
    });
  });
}

function hitTestCanvas(ev) {
  if (!matLayout) return null;
  const rect = document.getElementById("heat").getBoundingClientRect();
  const x = ev.clientX - rect.left - matLayout.padL;
  const y = ev.clientY - rect.top - matLayout.padT;
  if (x < 0 || y < 0 || x >= matLayout.gridPx || y >= matLayout.gridPx) return null;
  const findIdx = (coord) => {
    for (let i = 0; i < matLayout.N; i++) {
      const p0 = matLayout.posOf(i);
      if (coord >= p0 && coord <= p0 + matLayout.cell) return i;
    }
    return null;
  };
  const d = findIdx(x), s = findIdx(y);
  return (s != null && d != null) ? { s, d } : null;
}

/* ===================== Tab 3: Nodes & Rails ===================== */
function renderNodes() {
  const run = RUNS[state.current];
  const st = analyzeRun(run);
  document.getElementById("nr-nodes-hint").textContent = `${st.M} node(s) × ${st.S} ranks/node`;
  document.getElementById("nr-nodes-table").innerHTML = `
    <table class="dt">
      <thead><tr><th>Node</th><th>Ranks</th><th>Intra</th><th>Inter Out</th><th>Inter In</th><th>Net</th><th>Msgs</th><th>Avg Msg</th><th>Top Peer</th></tr></thead>
      <tbody>${st.nodes.map(nd => `
        <tr class="click" data-n="${nd.id}">
          <td class="mono"><b>n${nd.id}</b></td>
          <td class="mono muted">${nd.r0}–${nd.r1}</td>
          <td class="mono teal">${fmtBShort(nd.intra)}</td>
          <td class="mono">${fmtBShort(nd.interOut)}</td>
          <td class="mono">${fmtBShort(nd.interIn)}</td>
          <td class="mono ${nd.net >= 0 ? 'good' : 'bad'}">${nd.net >= 0 ? '+' : ''}${fmtBShort(nd.net)}</td>
          <td class="mono">${fmtN(nd.msgsOut)}</td>
          <td class="mono">${fmtBShort(nd.avgMsg)}</td>
          <td class="mono muted">${nd.hotPeer >= 0 ? `n${nd.hotPeer} (${fmtBShort(nd.hotB)})` : "—"}</td>
        </tr>`).join("")}</tbody>
    </table>`;
  document.querySelectorAll("#nr-nodes-table tr.click").forEach(tr => {
    tr.addEventListener("click", () => {
      state.mat.scope = "node";
      state.mat.pinS = +tr.dataset.n;
      setTab("matrix");
    });
  });

  // Rails
  const maxRail = Math.max(1, ...st.rails.map(r => r.railBytes + r.offBytes));
  const totalInter = st.interBytes || 1;
  document.getElementById("nr-rails").innerHTML = `
    <table class="dt">
      <thead><tr><th>Rail</th><th>Bridge (same lr)</th><th>Off-rail</th><th>Msgs</th><th>Avg Rail</th><th>% Inter</th></tr></thead>
      <tbody>${st.rails.map(rl => `
        <tr>
          <td class="mono"><b>lr${rl.lr}</b></td>
          <td style="min-width:110px">
            <div style="display:flex;align-items:center;gap:6px;justify-content:flex-end">
              <span class="mono sky">${fmtBShort(rl.railBytes)}</span>
              <span class="bar sm" style="width:52px"><i style="width:${100 * rl.railBytes / maxRail}%;background:${COLORS.rail}"></i></span>
            </div>
          </td>
          <td class="mono warn">${fmtBShort(rl.offBytes)}</td>
          <td class="mono">${fmtN(rl.railMsgs + rl.offMsgs)}</td>
          <td class="mono">${rl.railMsgs > 0 ? fmtBShort(rl.railBytes / rl.railMsgs) : "—"}</td>
          <td>${st.M > 1 ? fmtPct(100 * (rl.railBytes + rl.offBytes) / totalInter) : "—"}</td>
        </tr>`).join("")}</tbody>
    </table>
    <div class="ov-note">
      <span>Each GPU rail (local_rank) hosts its own <code>bridge_comm</code> in two-tier mode.</span>
      <span class="mono">${st.M > 1 ? `rail share ${fmtPct(st.railShareOfInter)}` : "single node"}</span>
    </div>`;

  // Node Chord SVG
  drawNodeChord(st);

  // Hot / Asym / Msgs table
  document.querySelectorAll("#nr-hot-mode button").forEach(b =>
    b.setAttribute("aria-pressed", b.dataset.v === state.nrHotMode ? "true" : "false")
  );
  const mode = state.nrHotMode;
  const rows = mode === "hot" ? st.topHot : (mode === "asym" ? st.topAsym : st.topMsgs);
  document.getElementById("nr-hot").innerHTML = mode === "asym"
    ? `<table class="dt"><thead><tr><th>Pair</th><th>Class</th><th>s→d</th><th>d→s</th><th>|Δ|</th></tr></thead>
       <tbody>${rows.map(x => `<tr class="click" data-s="${x.s}" data-d="${x.d}">
         <td class="mono">${x.s} &harr; ${x.d}</td>
         <td><span class="sw" style="background:${COLORS[x.cls]}"></span>${x.cls}</td>
         <td class="mono">${fmtBShort(x.fwd)}</td>
         <td class="mono">${fmtBShort(x.rev)}</td>
         <td class="mono bad">${fmtBShort(x.ab)}</td>
       </tr>`).join("")}</tbody></table>`
    : `<table class="dt"><thead><tr><th>Pair</th><th>Class</th><th>Bytes</th><th>Msgs</th><th>Avg Msg</th></tr></thead>
       <tbody>${rows.map(x => `<tr class="click" data-s="${x.s}" data-d="${x.d}">
         <td class="mono">${x.s} &rarr; ${x.d}</td>
         <td><span class="sw" style="background:${COLORS[x.cls]}"></span>${x.cls}</td>
         <td class="mono">${fmtBShort(x.b)}</td>
         <td class="mono">${fmtN(x.m)}</td>
         <td class="mono">${x.m > 0 ? fmtBShort(x.b / x.m) : "—"}</td>
       </tr>`).join("")}</tbody></table>`;
  document.querySelectorAll("#nr-hot tr.click").forEach(tr => {
    tr.addEventListener("click", () => {
      state.mat.scope = "rank";
      state.mat.pinS = +tr.dataset.s;
      state.mat.pinD = +tr.dataset.d;
      setTab("matrix");
    });
  });
}

function drawNodeChord(st) {
  const svg = document.getElementById("nr-chord");
  const M = st.M;
  const cx = 210, cy = 130, r = 96;
  if (M <= 1) {
    svg.innerHTML = `<circle cx="${cx}" cy="${cy}" r="60" fill="rgba(45,212,191,0.12)" stroke="${COLORS.intra}" stroke-width="2"/>
      <text x="${cx}" y="${cy - 4}" text-anchor="middle" fill="${COLORS.ink}" font-size="13" font-weight="600">Node 0 (Single Node)</text>
      <text x="${cx}" y="${cy + 14}" text-anchor="middle" fill="${COLORS.muted}" font-size="11">${fmtB(st.intraBytes)} intra-node</text>`;
    return;
  }
  const links = [];
  for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) {
    if (i === j) continue;
    const b = st.nodeBytes[i * M + j];
    if (b > 0) links.push({ i, j, b });
  }
  links.sort((a, b) => b.b - a.b);
  const keep = links.slice(0, Math.min(48, links.length));
  const maxB = keep.length ? keep[0].b : 1;
  const pos = (i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / M;
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  };
  let s = "";
  keep.forEach(L => {
    const [x1, y1] = pos(L.i), [x2, y2] = pos(L.j);
    const w = 0.7 + 4.2 * Math.pow(L.b / maxB, 0.7);
    const op = 0.18 + 0.6 * Math.pow(L.b / maxB, 0.7);
    s += `<path d="M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}" fill="none" stroke="${COLORS.amber}" stroke-width="${w.toFixed(2)}" opacity="${op.toFixed(2)}"><title>n${L.i} → n${L.j}: ${fmtB(L.b)}</title></path>`;
  });
  for (let i = 0; i < M; i++) {
    const [x, y] = pos(i);
    const [lx, ly] = [cx + (r + 18) * Math.cos(-Math.PI / 2 + (2 * Math.PI * i) / M), cy + (r + 18) * Math.sin(-Math.PI / 2 + (2 * Math.PI * i) / M)];
    s += `<circle cx="${x}" cy="${y}" r="6" fill="${COLORS.surface}" stroke="${COLORS.teal}" stroke-width="2"><title>n${i}: out ${fmtB(st.nodes[i].interOut)} · in ${fmtB(st.nodes[i].interIn)}</title></circle>`;
    s += `<text x="${lx}" y="${ly + 3}" text-anchor="middle" fill="${COLORS.ink}" font-size="10" font-family="ui-monospace,monospace">n${i}</text>`;
  }
  svg.innerHTML = s;
}

/* ===================== Tab 4: Ranks ===================== */
function renderRanks() {
  const run = RUNS[state.current];
  const st = analyzeRun(run);
  const cards = [
    { lbl: "Sent / rank", d: st.sentDist, fmt: fmtBShort },
    { lbl: "Recv / rank", d: st.recvDist, fmt: fmtBShort },
    { lbl: "Total (S+R)", d: st.totalDist, fmt: fmtBShort },
    { lbl: "Msgs sent", d: st.msgDist, fmt: fmtN },
    { lbl: "Net |S − R|", d: st.netDist, fmt: fmtBShort },
  ];
  document.getElementById("rk-dist").innerHTML = cards.map(c => `
    <div class="kpi">
      <div class="lbl"><span>${c.lbl}</span><span class="mono">CV ${c.d.cv.toFixed(1)}%</span></div>
      <div class="val">${c.d.maxAvg.toFixed(2)}&times; <span class="faint" style="font-size:11px;font-weight:400">max/avg</span></div>
      <div class="sub mono">${c.fmt(c.d.min)} · p50 ${c.fmt(c.d.p50)} · ${c.fmt(c.d.max)} · G ${c.d.gini.toFixed(2)}</div>
    </div>`).join("");

  const rows = Array.from({ length: st.P }, (_, r) => ({
    rank: r, node: Math.floor(r / st.S), lr: r % st.S,
    intra: st.rankIntraS[r], rail: st.rankRailS[r], off: st.rankOffS[r],
    sent: st.rankSent[r], recv: st.rankRecv[r], inter: st.rankInterS[r],
    net: st.rankSent[r] - st.rankRecv[r], msgs: st.rankMsgsS[r],
    avgMsg: st.rankMsgsS[r] > 0 ? st.rankSent[r] / st.rankMsgsS[r] : 0,
    topPeer: st.rankTopPeer[r], topB: st.rankTopBytes[r],
  }));

  // Bar chart
  document.querySelectorAll("#rk-sort button").forEach(b =>
    b.setAttribute("aria-pressed", b.dataset.v === state.rkSortBar ? "true" : "false")
  );
  const barKey = state.rkSortBar;
  const barRows = rows.slice().sort((a, b) => barKey === "id" ? a.rank - b.rank : b[barKey] - a[barKey]);
  const maxVal = Math.max(1, ...barRows.map(r => barKey === "recv" ? r.recv : barKey === "msgs" ? r.msgs : barKey === "inter" ? r.inter : r.sent));
  document.getElementById("rk-bars").innerHTML = barRows.map(r => {
    let bars, valTxt;
    if (barKey === "recv") {
      bars = `<i style="width:${100 * r.recv / maxVal}%;background:${COLORS.sky}"></i>`;
      valTxt = fmtBShort(r.recv);
    } else if (barKey === "msgs") {
      bars = `<i style="width:${100 * r.msgs / maxVal}%;background:${COLORS.amber}"></i>`;
      valTxt = fmtN(r.msgs);
    } else if (barKey === "inter") {
      bars = `<i style="width:${100 * r.rail / maxVal}%;background:${COLORS.rail}"></i><i style="width:${100 * r.off / maxVal}%;background:${COLORS.offrail}"></i>`;
      valTxt = fmtBShort(r.inter);
    } else {
      bars = `<i style="width:${100 * r.intra / maxVal}%;background:${COLORS.intra}"></i><i style="width:${100 * r.rail / maxVal}%;background:${COLORS.rail}"></i><i style="width:${100 * r.off / maxVal}%;background:${COLORS.offrail}"></i>`;
      valTxt = fmtBShort(r.sent);
    }
    return `<div class="rk-chart-row" data-r="${r.rank}" title="r${r.rank} (n${r.node}:lr${r.lr}) · sent ${fmtB(r.sent)} · recv ${fmtB(r.recv)} · ${fmtN(r.msgs)} msgs">
      <span class="mono muted">r${r.rank}</span>
      <span class="bar" style="height:8px">${bars}</span>
      <span class="mono" style="text-align:right">${valTxt}</span>
    </div>`;
  }).join("");
  document.querySelectorAll(".rk-chart-row").forEach(el => {
    el.addEventListener("click", () => {
      state.mat.scope = "rank";
      state.mat.pinS = +el.dataset.r;
      state.mat.pinD = st.rankTopPeer[+el.dataset.r] >= 0 ? st.rankTopPeer[+el.dataset.r] : 0;
      setTab("matrix");
    });
  });

  // Sortable table
  const col = state.rkTblCol, dir = state.rkTblDir;
  rows.sort((a, b) => (a[col] - b[col]) * dir);
  const cols = [
    ["rank", "Rank"], ["node", "Node"], ["lr", "LR"], ["intra", "Intra"],
    ["rail", "Rail"], ["off", "Off-rail"], ["sent", "Sent"], ["recv", "Recv"],
    ["net", "Net"], ["msgs", "Msgs"], ["avgMsg", "Avg Msg"]
  ];
  document.getElementById("rk-table").innerHTML = `<table class="dt">
    <thead><tr>${cols.map(([k, lbl]) =>
      `<th class="sortable ${col === k ? (dir > 0 ? 'sort-asc' : 'sort-desc') : ''}" data-k="${k}">${lbl}</th>`
    ).join("")}</tr></thead>
    <tbody>${rows.map(r => `<tr class="click" data-r="${r.rank}">
      <td class="mono"><b>r${r.rank}</b></td>
      <td class="mono muted">n${r.node}</td>
      <td class="mono muted">${r.lr}</td>
      <td class="mono teal">${fmtBShort(r.intra)}</td>
      <td class="mono sky">${fmtBShort(r.rail)}</td>
      <td class="mono warn">${fmtBShort(r.off)}</td>
      <td class="mono">${fmtBShort(r.sent)}</td>
      <td class="mono">${fmtBShort(r.recv)}</td>
      <td class="mono ${r.net >= 0 ? 'good' : 'bad'}">${r.net >= 0 ? '+' : ''}${fmtBShort(r.net)}</td>
      <td class="mono">${fmtN(r.msgs)}</td>
      <td class="mono">${fmtBShort(r.avgMsg)}</td>
    </tr>`).join("")}</tbody></table>`;
  document.querySelectorAll("#rk-table th.sortable").forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.k;
      if (state.rkTblCol === k) state.rkTblDir *= -1;
      else { state.rkTblCol = k; state.rkTblDir = k === "rank" ? 1 : -1; }
      renderRanks();
    });
  });
  document.querySelectorAll("#rk-table tr.click").forEach(tr => {
    tr.addEventListener("click", () => {
      state.mat.scope = "rank";
      state.mat.pinS = +tr.dataset.r;
      state.mat.pinD = st.rankTopPeer[+tr.dataset.r] >= 0 ? st.rankTopPeer[+tr.dataset.r] : 0;
      setTab("matrix");
    });
  });
}

/* ===================== Tab 5: Compare ===================== */
function renderCompare() {
  const syncSeg = (id, val) => document.querySelectorAll(`#${id} button`).forEach(b =>
    b.setAttribute("aria-pressed", b.dataset.v === val ? "true" : "false")
  );
  syncSeg("cmp-scope", state.cmpScope);
  syncSeg("cmp-mode", state.cmpMode);
  syncSeg("cmp-norm", state.cmpNorm);

  let list = RUNS.map((r, i) => ({ r, i, st: analyzeRun(r), pg: parityGroup(r), he: hockneyEst(r, state.hock) }));
  if (state.cmpScope === "graph") list = list.filter(x => x.r.graph === state.graph);
  if (state.cmpMode === "flat") list = list.filter(x => !x.r.two_tier);
  if (state.cmpMode === "tt1") list = list.filter(x => x.r.two_tier);

  document.getElementById("cmp-summary").textContent = `${list.length} run(s) shown · Hockney model: ${state.hock.intraBW}/${state.hock.interBW} GB/s, ${state.hock.latUs} µs`;

  drawCompareVol(list);
  drawCompareScale(list);
  drawCompareMsgs(list);

  // Table sort
  const col = state.cmpCol, dir = state.cmpDir;
  const valOf = (x, k) => {
    switch (k) {
      case "graph": return x.r.graph;
      case "ranks": return x.r.ranks;
      case "ns": return x.r.node_size;
      case "mode": return x.r.two_tier ? 1 : 0;
      case "interPct": return x.st.interShare;
      case "offPct": return x.st.offShareOfInter;
      case "intra": return x.st.intraBytes;
      case "inter": return x.st.interBytes;
      case "total": return x.st.totalBytes;
      case "msgs": return x.st.totalMsgs;
      case "avgMsg": return x.st.avgMsg;
      case "skew": return x.st.sentDist.maxAvg;
      case "cut": return x.r.cut;
      case "ms": return x.r.ms_total;
      case "gbs": return x.st.effGBs;
      case "hock": return x.he.rankMs;
      default: return x.r.ranks;
    }
  };
  list.sort((a, b) => {
    const va = valOf(a, col), vb = valOf(b, col);
    if (typeof va === "string") return va.localeCompare(vb) * dir;
    return (va - vb) * dir;
  });

  const cols = [
    ["graph", "Graph"], ["ranks", "P"], ["ns", "M×S"], ["mode", "Mode"],
    ["interPct", "Inter%"], ["offPct", "Off%"], ["intra", "Intra"], ["inter", "Inter"],
    ["total", "Total"], ["msgs", "Msgs"], ["avgMsg", "Avg Msg"], ["skew", "Skew"],
    ["cut", "Cut"], ["ms", "Time"], ["gbs", "GiB/s"], ["hock", "Est."]
  ];
  document.getElementById("cmp-table").innerHTML = `<table class="dt">
    <thead><tr>${cols.map(([k, lbl]) =>
      `<th class="sortable ${col === k ? (dir > 0 ? 'sort-asc' : 'sort-desc') : ''}" data-k="${k}">${lbl}</th>`
    ).join("")}<th>Parity</th></tr></thead>
    <tbody>${list.map(x => `<tr class="click ${x.i === state.current ? 'sel' : ''}" data-i="${x.i}">
      <td><b>${esc(x.r.graph)}</b></td>
      <td class="mono">${x.r.ranks}</td>
      <td class="mono">${x.r.num_nodes}&times;${x.r.node_size}</td>
      <td>${x.r.two_tier ? '<span class="sky">tt1</span>' : '<span class="amber">flat</span>'}</td>
      <td class="mono">${fmtPct(x.st.interShare)}</td>
      <td class="mono muted">${x.st.M > 1 ? fmtPct(x.st.offShareOfInter) : "—"}</td>
      <td class="mono teal">${fmtBShort(x.st.intraBytes)}</td>
      <td class="mono">${fmtBShort(x.st.interBytes)}</td>
      <td class="mono">${fmtBShort(x.st.totalBytes)}</td>
      <td class="mono">${fmtN(x.st.totalMsgs)}</td>
      <td class="mono">${fmtBShort(x.st.avgMsg)}</td>
      <td class="mono ${x.st.sentDist.maxAvg > 1.5 ? 'warn' : ''}">${x.st.sentDist.maxAvg.toFixed(2)}&times;</td>
      <td class="mono">${x.r.cut.toLocaleString()}</td>
      <td class="mono">${fmtMs(x.r.ms_total)}</td>
      <td class="mono">${x.st.effGBs.toFixed(2)}</td>
      <td class="mono muted">${fmtMs(x.he.rankMs)}</td>
      <td class="mono ${x.pg.count > 1 ? (x.pg.ok ? 'good' : 'bad') : 'faint'}">${x.pg.count > 1 ? (x.pg.ok ? '✓' : '✗') : '—'}</td>
    </tr>`).join("")}</tbody></table>`;
  document.querySelectorAll("#cmp-table th.sortable").forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.k;
      if (state.cmpCol === k) state.cmpDir *= -1;
      else { state.cmpCol = k; state.cmpDir = k === "graph" ? 1 : -1; }
      renderCompare();
    });
  });
  document.querySelectorAll("#cmp-table tr.click").forEach(tr => {
    tr.addEventListener("click", () => { selectRun(+tr.dataset.i); });
  });
}

function runShortLabel(r) {
  return `${r.ranks}p/${r.node_size}${r.two_tier ? "t" : "f"}`;
}

function drawCompareVol(list) {
  const svg = document.getElementById("cmp-vol");
  const W = 420, H = 185, pl = 42, pr = 8, pt = 12, pb = 34;
  const iw = W - pl - pr, ih = H - pt - pb;
  if (!list.length) { svg.innerHTML = ""; return; }
  const pct = state.cmpNorm === "pct";
  const maxV = pct ? 100 : Math.max(1, ...list.map(x => x.st.totalBytes));
  const bw = iw / list.length;
  let out = "";
  for (let t = 0; t <= 4; t++) {
    const y = pt + ih - (ih * t) / 4;
    const v = (maxV * t) / 4;
    out += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="${COLORS.line}"/>`;
    out += `<text x="${pl - 5}" y="${y + 3}" fill="${COLORS.muted}" font-size="9" text-anchor="end" font-family="ui-monospace,monospace">${pct ? v + "%" : fmtBShort(v)}</text>`;
  }
  list.forEach((x, i) => {
    const w = Math.max(4, Math.min(26, bw - 3));
    const bx = pl + i * bw + (bw - w) / 2;
    const den = pct ? (x.st.totalBytes || 1) / 100 : 1;
    let y = pt + ih;
    const parts = [["intra", x.st.intraBytes / den], ["rail", x.st.lanes.rail.bytes / den], ["offrail", x.st.lanes.offrail.bytes / den]];
    parts.forEach(([k, val]) => {
      if (val <= 0) return;
      const h = (val / maxV) * ih;
      y -= h;
      out += `<rect x="${bx}" y="${y}" width="${w}" height="${Math.max(1, h)}" fill="${COLORS[k]}"><title>${x.r.graph} ${runShortLabel(x.r)} ${k}: ${pct ? val.toFixed(1) + "%" : fmtB(val)}</title></rect>`;
    });
    if (x.i === state.current) out += `<rect x="${bx - 1}" y="${pt}" width="${w + 2}" height="${ih}" fill="none" stroke="#fff" stroke-width="1" opacity="0.6"/>`;
    if (list.length <= 14 || i % 2 === 0) {
      out += `<text x="${bx + w / 2}" y="${H - 18}" fill="${COLORS.muted}" font-size="8" text-anchor="middle" font-family="ui-monospace,monospace" transform="rotate(-30 ${bx + w / 2} ${H - 18})">${runShortLabel(x.r)}</text>`;
    }
  });
  svg.innerHTML = out;
}

function drawCompareScale(list) {
  const svg = document.getElementById("cmp-scale");
  const W = 420, H = 185, pl = 38, pr = 12, pt = 14, pb = 28;
  const iw = W - pl - pr, ih = H - pt - pb;
  if (!list.length) { svg.innerHTML = ""; return; }
  const ps = [...new Set(list.map(x => x.r.ranks))].sort((a, b) => a - b);
  const xOf = (p) => ps.length === 1 ? pl + iw / 2 : pl + (ps.indexOf(p) / (ps.length - 1)) * iw;
  const yOf = (v) => pt + ih - (v / 100) * ih;
  let out = "";
  for (let t = 0; t <= 4; t++) {
    const v = t * 25, y = yOf(v);
    out += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="${COLORS.line}"/>`;
    out += `<text x="${pl - 5}" y="${y + 3}" fill="${COLORS.muted}" font-size="9" text-anchor="end" font-family="ui-monospace,monospace">${v}%</text>`;
  }
  ps.forEach(p => {
    out += `<text x="${xOf(p)}" y="${H - 9}" fill="${COLORS.muted}" font-size="9.5" text-anchor="middle" font-family="ui-monospace,monospace">P=${p}</text>`;
  });
  const series = new Map();
  list.forEach(x => {
    const key = `${x.r.graph}|ns${x.r.node_size}|${x.r.two_tier ? "tt1" : "flat"}`;
    if (!series.has(key)) series.set(key, []);
    series.get(key).push(x);
  });
  const palette = ["#2dd4bf", "#60a5fa", "#f5b942", "#fb7185", "#a78bfa", "#34d399"];
  let ci = 0;
  for (const [key, pts] of series) {
    pts.sort((a, b) => a.r.ranks - b.r.ranks);
    const col = key.endsWith("tt1") ? COLORS.sky : (key.includes("ns8") ? COLORS.teal : palette[ci % palette.length]);
    ci++;
    const dash = key.endsWith("tt1") ? "" : 'stroke-dasharray="4 3"';
    if (pts.length > 1) {
      out += `<path d="${pts.map((p, i) => `${i ? "L" : "M"} ${xOf(p.r.ranks)} ${yOf(p.st.interShare)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="1.8" ${dash}/>`;
    }
    pts.forEach(p => {
      out += `<circle cx="${xOf(p.r.ranks)}" cy="${yOf(p.st.interShare)}" r="${p.i === state.current ? 4.5 : 3}" fill="${col}"><title>${key} P=${p.r.ranks}: ${fmtPct(p.st.interShare)}</title></circle>`;
    });
  }
  svg.innerHTML = out;
}

function drawCompareMsgs(list) {
  const svg = document.getElementById("cmp-msg");
  const W = 420, H = 185, pl = 44, pr = 12, pt = 12, pb = 34;
  const iw = W - pl - pr, ih = H - pt - pb;
  if (!list.length) { svg.innerHTML = ""; return; }
  const maxM = Math.max(1, ...list.map(x => x.st.totalMsgs));
  const bw = iw / list.length;
  let out = "";
  for (let t = 0; t <= 4; t++) {
    const y = pt + ih - (ih * t) / 4;
    out += `<line x1="${pl}" y1="${y}" x2="${W - pr}" y2="${y}" stroke="${COLORS.line}"/>`;
    out += `<text x="${pl - 5}" y="${y + 3}" fill="${COLORS.muted}" font-size="9" text-anchor="end" font-family="ui-monospace,monospace">${fmtN((maxM * t) / 4)}</text>`;
  }
  list.forEach((x, i) => {
    const w = Math.max(4, Math.min(26, bw - 3));
    const bx = pl + i * bw + (bw - w) / 2;
    const h = (x.st.totalMsgs / maxM) * ih;
    const col = x.r.two_tier ? COLORS.sky : COLORS.amber;
    out += `<rect x="${bx}" y="${pt + ih - h}" width="${w}" height="${Math.max(1, h)}" rx="1.5" fill="${col}"><title>${x.r.graph} ${runShortLabel(x.r)}: ${fmtN(x.st.totalMsgs)} msgs · avg ${fmtB(x.st.avgMsg)}</title></rect>`;
    if (x.i === state.current) out += `<rect x="${bx - 1}" y="${pt}" width="${w + 2}" height="${ih}" fill="none" stroke="#fff" stroke-width="1" opacity="0.6"/>`;
    if (list.length <= 14 || i % 2 === 0) {
      out += `<text x="${bx + w / 2}" y="${H - 18}" fill="${COLORS.muted}" font-size="8" text-anchor="middle" font-family="ui-monospace,monospace" transform="rotate(-30 ${bx + w / 2} ${H - 18})">${runShortLabel(x.r)}</text>`;
    }
  });
  svg.innerHTML = out;
}

/* ===================== CLI / CSV Modal ===================== */
function evalCmd(run) {
  const isRmat = /^rmat(\d+)$/.test(run.graph);
  const src = isRmat ? `--rmat ${run.graph.slice(4)}` : `--mtx <path/to/${run.graph}.mtx>`;
  return `mpirun -np ${run.ranks} ./build/eval_gpu ${src} --k ${run.k} --seed ${run.seed} --vcycles ${run.vcycles} --node-size ${run.node_size} --two-tier ${run.two_tier ? 1 : 0} --host-comm 1`;
}

function downloadFile(name, content, mime = "text/csv") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
  toast(`Downloaded ${name}`);
}

function openModal() {
  const run = RUNS[state.current];
  const cmd = evalCmd(run);
  document.getElementById("modal-body").innerHTML = `
    <div class="muted" style="font-size:12px">Source file: <span class="mono">${esc(run.file || "(embedded)")}</span></div>
    <pre class="cmd" id="cli-cmd">${esc(cmd)}</pre>
    <div class="dl-row">
      <button class="pill-btn" id="copy-cmd">Copy command</button>
      <button class="pill-btn" id="dl-summary">Export all runs CSV</button>
      <button class="pill-btn" id="dl-ranks">Export rank stats CSV</button>
      <button class="pill-btn" id="dl-matrix">Export peer matrix CSV</button>
    </div>
    <div class="muted" style="font-size:11px;margin-top:12px;line-height:1.5">
      Optional extended fields automatically shown if emitted by <code>eval_gpu</code>:
      <code>n</code>, <code>nnets</code>, <code>pins</code>, <code>eps</code>, <code>imb</code>,
      <code>coarse_n</code>, <code>peak_dev_mb</code>, <code>rma_counts</code>, <code>bridge_mpi</code>.<br>
      Host-copy runs emulate multi-node traffic in host RAM; use the Hockney estimator in Overview for NVLink/IB trade-offs.
    </div>`;
  document.getElementById("modal-bg").classList.add("open");
  document.getElementById("copy-cmd").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(cmd); toast("Command copied"); }
    catch { toast("Select and copy manually"); }
  });
  document.getElementById("dl-summary").addEventListener("click", () => {
    const hdr = ["graph","ranks","num_nodes","node_size","two_tier","k","seed","vcycles","cut","km1","part_hash","ms_total","intra_bytes","inter_bytes","rail_bytes","offrail_bytes","total_msgs","avg_msg_bytes","send_max_avg","gini"];
    const lines = [hdr.join(",")];
    RUNS.forEach(r => {
      const s = analyzeRun(r);
      lines.push([r.graph, r.ranks, r.num_nodes, r.node_size, r.two_tier ? 1 : 0, r.k, r.seed, r.vcycles, r.cut, r.km1, r.part_hash, r.ms_total, s.intraBytes, s.interBytes, s.lanes.rail.bytes, s.lanes.offrail.bytes, s.totalMsgs, s.avgMsg.toFixed(1), s.sentDist.maxAvg.toFixed(4), s.sentDist.gini.toFixed(4)].join(","));
    });
    downloadFile("host_comm_summary.csv", lines.join("\n"));
  });
  document.getElementById("dl-ranks").addEventListener("click", () => {
    const s = analyzeRun(run);
    const lines = ["rank,node,local_rank,intra_sent,rail_sent,offrail_sent,total_sent,total_recv,net_flow,msgs_sent,fanout"];
    for (let i = 0; i < s.P; i++) {
      lines.push([i, Math.floor(i / s.S), i % s.S, s.rankIntraS[i], s.rankRailS[i], s.rankOffS[i], s.rankSent[i], s.rankRecv[i], s.rankSent[i] - s.rankRecv[i], s.rankMsgsS[i], s.rankFanout[i]].join(","));
    }
    downloadFile(`${run.graph}_p${run.ranks}_ns${run.node_size}_${run.two_tier ? "tt1" : "flat"}_ranks.csv`, lines.join("\n"));
  });
  document.getElementById("dl-matrix").addEventListener("click", () => {
    const s = analyzeRun(run);
    const lines = ["src,dst,class,bytes,msgs"];
    for (let i = 0; i < s.P; i++) for (let j = 0; j < s.P; j++) {
      if (i === j) continue;
      lines.push([i, j, classifyPair(run, i, j), run.peer_bytes[i * s.P + j] || 0, run.peer_msgs[i * s.P + j] || 0].join(","));
    }
    downloadFile(`${run.graph}_p${run.ranks}_ns${run.node_size}_${run.two_tier ? "tt1" : "flat"}_peers.csv`, lines.join("\n"));
  });
}

/* ===================== Render Dispatch & Events ===================== */
function renderActiveTab() {
  if (!RUNS.length) return;
  if (state.tab === "overview") renderOverview();
  else if (state.tab === "matrix") renderMatrix();
  else if (state.tab === "nodes") renderNodes();
  else if (state.tab === "ranks") renderRanks();
  else if (state.tab === "compare") renderCompare();
}

function render() {
  if (!RUNS.length) return;
  renderTopbar();
  renderActiveTab();
}

// Wire controls
document.getElementById("run-select").addEventListener("change", (e) => selectRun(+e.target.value));
document.getElementById("prev-run").addEventListener("click", () => selectRun(state.current - 1));
document.getElementById("next-run").addEventListener("click", () => selectRun(state.current + 1));
document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => setTab(b.dataset.tab)));

const bindSeg = (id, cb) => document.querySelectorAll(`#${id} button`).forEach(b =>
  b.addEventListener("click", () => cb(b.dataset.v))
);
bindSeg("hist-metric", (v) => {
  state.histMetric = v;
  document.querySelectorAll("#hist-metric button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === v));
  drawHistogram(analyzeRun(RUNS[state.current]));
});
bindSeg("mat-scope", (v) => {
  state.mat.scope = v;
  const st = analyzeRun(RUNS[state.current]);
  state.mat.pinS = v === "node" ? Math.floor(state.mat.pinS / st.S) : state.mat.pinS;
  state.mat.pinD = v === "node" ? Math.floor(state.mat.pinD / st.S) : state.mat.pinD;
  state.mat.hovS = state.mat.hovD = null;
  renderMatrix();
});
bindSeg("mat-metric", (v) => { state.mat.metric = v; renderMatrix(); });
bindSeg("mat-scale", (v) => { state.mat.scale = v; renderMatrix(); });
bindSeg("mat-filter", (v) => { state.mat.filter = v; renderMatrix(); });
bindSeg("mat-zoom", (v) => { state.mat.zoom = v; renderMatrix(); });
document.getElementById("mat-grid").addEventListener("change", (e) => { state.mat.grid = e.target.checked; renderMatrix(); });

bindSeg("nr-hot-mode", (v) => { state.nrHotMode = v; renderNodes(); });
bindSeg("rk-sort", (v) => { state.rkSortBar = v; renderRanks(); });
bindSeg("cmp-scope", (v) => { state.cmpScope = v; renderCompare(); });
bindSeg("cmp-mode", (v) => { state.cmpMode = v; renderCompare(); });
bindSeg("cmp-norm", (v) => { state.cmpNorm = v; renderCompare(); });

const heatCanvas = document.getElementById("heat");
heatCanvas.addEventListener("mousemove", (ev) => {
  const hit = hitTestCanvas(ev);
  if (!hit) {
    if (state.mat.hovS != null) { state.mat.hovS = state.mat.hovD = null; renderMatrix(); }
    return;
  }
  if (hit.s !== state.mat.hovS || hit.d !== state.mat.hovD) {
    state.mat.hovS = hit.s; state.mat.hovD = hit.d;
    renderMatrix();
  }
});
heatCanvas.addEventListener("mouseleave", () => {
  state.mat.hovS = state.mat.hovD = null;
  renderMatrix();
});
heatCanvas.addEventListener("click", (ev) => {
  const hit = hitTestCanvas(ev);
  if (hit) { state.mat.pinS = hit.s; state.mat.pinD = hit.d; renderMatrix(); }
});

document.getElementById("modal-close").addEventListener("click", () => document.getElementById("modal-bg").classList.remove("open"));
document.getElementById("modal-bg").addEventListener("click", (ev) => {
  if (ev.target.id === "modal-bg") document.getElementById("modal-bg").classList.remove("open");
});

document.addEventListener("keydown", (ev) => {
  if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT") return;
  if (ev.key === "Escape") document.getElementById("modal-bg").classList.remove("open");
  else if (ev.key === "1") setTab("overview");
  else if (ev.key === "2") setTab("matrix");
  else if (ev.key === "3") setTab("nodes");
  else if (ev.key === "4") setTab("ranks");
  else if (ev.key === "5") setTab("compare");
  else if (ev.key === "[") selectRun(state.current - 1);
  else if (ev.key === "]") selectRun(state.current + 1);
  else if (state.tab === "matrix" && matLayout && ["ArrowUp","ArrowDown","ArrowLeft","ArrowRight"].includes(ev.key)) {
    ev.preventDefault();
    const N = matLayout.N;
    if (ev.key === "ArrowUp") state.mat.pinS = (state.mat.pinS - 1 + N) % N;
    if (ev.key === "ArrowDown") state.mat.pinS = (state.mat.pinS + 1) % N;
    if (ev.key === "ArrowLeft") state.mat.pinD = (state.mat.pinD - 1 + N) % N;
    if (ev.key === "ArrowRight") state.mat.pinD = (state.mat.pinD + 1) % N;
    renderMatrix();
  }
});

if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => {
    if (state.tab === "matrix") renderMatrix();
  }).observe(document.getElementById("canvas-wrap"));
}
window.addEventListener("resize", () => { if (state.tab === "matrix") renderMatrix(); });

render();
</script>
</body>
</html>
"""


def load_runs(data_dir):
    paths = sorted(glob.glob(os.path.join(data_dir, "*.json")))
    runs = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        r.setdefault("two_tier", 0)
        r.setdefault("file", os.path.basename(path))
        runs.append(r)
    runs.sort(key=lambda r: (
        r.get("graph", ""),
        r.get("ranks", 0),
        r.get("node_size", 0),
        r.get("two_tier", 0),
        r.get("k", 0),
        r.get("seed", 0),
        r.get("vcycles", 0),
    ))
    return runs


def main():
    parser = argparse.ArgumentParser(description="Build dist-patoh host_comm HTML viewer.")
    parser.add_argument("--data", default=DEFAULT_DATA, help="Directory with host_comm *.json files")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output HTML path")
    parser.add_argument("--serve", nargs="?", const=8080, type=int, default=None,
                        help="Optionally serve the output directory on HTTP port (default 8080)")
    args = parser.parse_args()

    runs = load_runs(args.data)
    if not runs:
        raise SystemExit(f"no host_comm json in {args.data}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = json.dumps(runs, separators=(",", ":"))
    page = PAGE.replace("__RUNS__", payload)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    size_kb = os.path.getsize(args.out) / 1024.0
    print(f"{args.out} runs={len(runs)} size={size_kb:.1f} KiB")

    if args.serve is not None:
        serve_dir = os.path.dirname(os.path.abspath(args.out))
        fname = os.path.basename(args.out)
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=serve_dir)
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.serve), handler) as httpd:
            print(f"Serving http://127.0.0.1:{args.serve}/{fname} (Ctrl+C to stop)", flush=True)
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                print("\nStopped.", file=sys.stderr)


if __name__ == "__main__":
    main()
