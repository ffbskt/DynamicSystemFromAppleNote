from __future__ import annotations

import argparse
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Steppy Run_8 Memory Graph</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f7f4;
      --ink: #242424;
      --muted: #6b6b63;
      --line: #c9c8bd;
      --panel: #ffffff;
      --accent: #0f766e;
      --function: #2563eb;
      --data: #9333ea;
      --memory: #ca8a04;
      --eval: #dc2626;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      height: 56px;
      display: flex;
      align-items: center;
      gap: 16px;
      padding: 0 18px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.82);
      position: sticky;
      top: 0;
      z-index: 2;
    }
    header strong { font-size: 15px; }
    header span { color: var(--muted); font-size: 13px; }
    main {
      display: grid;
      grid-template-columns: minmax(520px, 1fr) 420px;
      height: calc(100vh - 56px);
      min-height: 0;
    }
    #graphWrap {
      position: relative;
      overflow: auto;
      border-right: 1px solid var(--line);
      min-width: 0;
      min-height: 0;
    }
    svg {
      width: 100%;
      min-width: 1200px;
      min-height: 760px;
      display: block;
      background:
        linear-gradient(var(--line) 1px, transparent 1px),
        linear-gradient(90deg, var(--line) 1px, transparent 1px);
      background-size: 48px 48px;
      background-color: var(--bg);
    }
    .edge { stroke: #8b8b82; stroke-width: 1.3; marker-end: url(#arrow); opacity: 0.78; }
    .edge-label { font-size: 10px; fill: #55554d; pointer-events: none; }
    .node circle { stroke: #ffffff; stroke-width: 2; filter: drop-shadow(0 2px 2px rgba(0,0,0,0.18)); }
    .node text { font-size: 11px; fill: #111; paint-order: stroke; stroke: #fff; stroke-width: 3px; stroke-linejoin: round; pointer-events: none; }
    .node:hover circle { stroke: #111; stroke-width: 3; }
    .node.selected circle { stroke: #111; stroke-width: 4; }
    .controls {
      position: sticky;
      left: 12px;
      top: 12px;
      z-index: 3;
      display: inline-flex;
      gap: 6px;
      padding: 6px;
      background: rgba(255,255,255,0.86);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    }
    button {
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      border-radius: 6px;
      padding: 5px 9px;
      font: inherit;
      font-size: 12px;
      cursor: pointer;
    }
    button:hover { border-color: #777; }
    aside {
      background: var(--panel);
      overflow: auto;
      padding: 16px;
    }
    .hint { color: var(--muted); font-size: 13px; line-height: 1.4; }
    .kv {
      display: grid;
      grid-template-columns: 88px 1fr;
      gap: 6px 10px;
      font-size: 13px;
      margin: 12px 0;
    }
    .kv div:nth-child(odd) { color: var(--muted); }
    pre {
      white-space: pre-wrap;
      word-break: break-word;
      background: #f2f2ed;
      border: 1px solid var(--line);
      padding: 12px;
      border-radius: 8px;
      font-size: 12px;
      line-height: 1.45;
    }
    .pill {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      background: #ecece4;
      font-size: 12px;
      color: #34342f;
    }
  </style>
</head>
<body>
  <header>
    <strong>Steppy Run_8 Memory Graph</strong>
    <span id="stats"></span>
    <span class="pill">hover or click a node</span>
  </header>
  <main>
    <section id="graphWrap">
      <div class="controls">
        <button id="zoomOut" type="button">-</button>
        <button id="zoomReset" type="button">100%</button>
        <button id="zoomIn" type="button">+</button>
        <button id="fitWidth" type="button">Fit width</button>
      </div>
      <svg id="graph" role="img" aria-label="Memory graph"></svg>
    </section>
    <aside>
      <h3 id="title">Node context</h3>
      <p class="hint">Move the mouse over a node to preview it. Click a node to pin full context here.</p>
      <div id="summary"></div>
      <pre id="details">No node selected.</pre>
    </aside>
  </main>
  <script>
    const graph = __GRAPH_JSON__;
    const nodes = Object.entries(graph.nodes_collection || {}).map(([id, data]) => ({ id, ...data }));
    const edges = Object.entries(graph.edges_collection || {}).map(([id, data]) => ({ id, ...data }));
    const graphWrap = document.getElementById("graphWrap");
    const svg = document.getElementById("graph");
    const details = document.getElementById("details");
    const summary = document.getElementById("summary");
    const title = document.getElementById("title");
    document.getElementById("stats").textContent = `${nodes.length} nodes, ${edges.length} edges`;

    const typeColor = (type) => {
      if (type === "function" || type === "start") return getComputedStyle(document.documentElement).getPropertyValue("--function").trim();
      if (String(type).includes("memory")) return getComputedStyle(document.documentElement).getPropertyValue("--memory").trim();
      if (String(type).includes("evaluation") || type === "verification") return getComputedStyle(document.documentElement).getPropertyValue("--eval").trim();
      if (["context", "prompt", "llm_output", "agent_action", "env_observation", "energy", "step"].includes(type)) return getComputedStyle(document.documentElement).getPropertyValue("--data").trim();
      return getComputedStyle(document.documentElement).getPropertyValue("--accent").trim();
    };

    const levelCountEstimate = Math.max(12, Math.ceil(nodes.length / 10));
    const width = Math.max(1800, 180 + levelCountEstimate * 170);
    const levelGap = 150;
    const rowGap = 92;
    const incoming = new Map(nodes.map(n => [n.id, []]));
    const outgoing = new Map(nodes.map(n => [n.id, []]));
    for (const e of edges) {
      if (incoming.has(String(e.target))) incoming.get(String(e.target)).push(e);
      if (outgoing.has(String(e.source))) outgoing.get(String(e.source)).push(e);
    }

    const level = new Map();
    function computeLevel(id, seen = new Set()) {
      if (level.has(id)) return level.get(id);
      if (seen.has(id)) return 0;
      seen.add(id);
      const parents = incoming.get(id) || [];
      const controlParents = parents.filter(e => e.type === "control_next" && e.source !== id);
      const otherParents = parents.filter(e => e.type !== "control_next" && e.source !== id);
      const chosen = controlParents.length ? controlParents : otherParents;
      const value = chosen.length ? 1 + Math.max(...chosen.map(e => computeLevel(String(e.source), seen))) : 0;
      level.set(id, value);
      return value;
    }
    nodes.forEach(n => computeLevel(n.id));
    const groups = new Map();
    nodes.forEach(n => {
      const l = computeLevel(n.id);
      if (!groups.has(l)) groups.set(l, []);
      groups.get(l).push(n);
    });
    const pos = new Map();
    let maxRows = 1;
    for (const [l, group] of groups.entries()) {
      group.sort((a, b) => Number(a.id) - Number(b.id));
      maxRows = Math.max(maxRows, group.length);
      group.forEach((n, i) => pos.set(n.id, { x: 80 + l * levelGap, y: 70 + i * rowGap }));
    }
    const height = Math.max(760, 130 + maxRows * rowGap);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.style.width = `${width}px`;
    svg.style.height = `${height}px`;

    let zoom = 1;
    function applyZoom() {
      svg.style.width = `${Math.max(800, width * zoom)}px`;
      svg.style.height = `${Math.max(600, height * zoom)}px`;
      document.getElementById("zoomReset").textContent = `${Math.round(zoom * 100)}%`;
    }
    document.getElementById("zoomOut").addEventListener("click", () => { zoom = Math.max(0.35, zoom - 0.15); applyZoom(); });
    document.getElementById("zoomIn").addEventListener("click", () => { zoom = Math.min(2.5, zoom + 0.15); applyZoom(); });
    document.getElementById("zoomReset").addEventListener("click", () => { zoom = 1; applyZoom(); });
    document.getElementById("fitWidth").addEventListener("click", () => {
      zoom = Math.max(0.35, Math.min(1.5, (graphWrap.clientWidth - 24) / width));
      applyZoom();
      graphWrap.scrollLeft = 0;
    });
    applyZoom();

    const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
    defs.innerHTML = '<marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L9,3 z" fill="#8b8b82" /></marker>';
    svg.appendChild(defs);

    function addSvg(tag, attrs, parent = svg) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
      parent.appendChild(el);
      return el;
    }

    for (const e of edges) {
      const a = pos.get(String(e.source));
      const b = pos.get(String(e.target));
      if (!a || !b) continue;
      const curve = `M${a.x},${a.y} C${a.x + 55},${a.y} ${b.x - 55},${b.y} ${b.x},${b.y}`;
      addSvg("path", { d: curve, class: "edge" });
      addSvg("text", { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 4, class: "edge-label" }).textContent = e.type || "";
    }

    let pinned = null;
    const showNode = (node, pin = false) => {
      if (pin) pinned = node.id;
      title.textContent = `${node.id}: ${node.label || ""}`;
      summary.innerHTML = `
        <div class="kv">
          <div>type</div><div>${escapeHtml(node.type || "")}</div>
          <div>label</div><div>${escapeHtml(node.label || "")}</div>
          <div>in</div><div>${(incoming.get(node.id) || []).length}</div>
          <div>out</div><div>${(outgoing.get(node.id) || []).length}</div>
        </div>
      `;
      details.textContent = JSON.stringify(node, null, 2);
    };
    const escapeHtml = (s) => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

    for (const n of nodes) {
      const p = pos.get(n.id);
      const g = addSvg("g", { class: "node", transform: `translate(${p.x},${p.y})`, tabindex: "0" });
      addSvg("circle", { r: n.type === "function" ? 25 : 20, fill: typeColor(n.type) }, g);
      const label = String(n.label || n.type || n.id);
      const shortLabel = label.length > 18 ? label.slice(0, 16) + "…" : label;
      addSvg("text", { x: 0, y: 40, "text-anchor": "middle" }, g).textContent = `${n.id} ${shortLabel}`;
      g.addEventListener("mouseenter", () => { if (pinned === null) showNode(n); });
      g.addEventListener("click", () => {
        document.querySelectorAll(".node").forEach(el => el.classList.remove("selected"));
        g.classList.add("selected");
        showNode(n, true);
      });
    }
  </script>
</body>
</html>
"""


def build_html(graph_path: Path, output_path: Path) -> None:
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    html_text = HTML_TEMPLATE.replace("__GRAPH_JSON__", json.dumps(graph))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an interactive HTML graph viewer for Run_8 graph JSON.")
    parser.add_argument("--graph", type=Path, default=BASE_DIR / "runs" / "demo_graph.json")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "runs" / "graph_viewer.html")
    args = parser.parse_args()
    build_html(args.graph, args.output)
    print(f"Saved graph viewer: {args.output}")


if __name__ == "__main__":
    main()
