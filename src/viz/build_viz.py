"""Build a self-contained interactive HTML page that SHOWS the graph in the vector database and how
single-pass multi-hop retrieval walks it (no internet needed when presenting).

    python -m src.viz.build_viz                    # whole graph + the benchmark questions
    python -m src.viz.build_viz --no-queries       # whole graph only (needs no embedding calls)
    then open data/benchmark/graph_viz.html in a browser

What you see:
  * every case/rule stored in Milvus as a node, every relation as an edge
    (grey = cites, red = overturns, green = establishes ...)
  * pick a benchmark question and a system (S1..S5), then drag the HOP slider 0 -> 1 -> 2: the
    nodes and edges the retrieval has gathered at that hop light up, ringed by the hop they arrived in
  * the gold evidence the question needs is drawn in orange: dashed while it is still missing,
    solid once retrieved, so you can show WHY 1-hop fails and 2-hop succeeds.
Retrieval is computed here with the real system (Milvus + cached embeddings) and baked into the page.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

BENCH = Path("data/benchmark")


def collect_graph(entity_coll, relation_coll):
    """Read everything stored in the two Milvus collections."""
    ents = entity_coll.query(expr='entity_id != ""', output_fields=["entity_id", "name", "type", "source_doc"], limit=16384)
    rels = relation_coll.query(expr='source_id != ""', output_fields=["source_id", "target_id", "rel_type", "source_doc"], limit=16384)
    deg = Counter()
    for r in rels:
        deg[r["source_id"]] += 1
        deg[r["target_id"]] += 1
    nodes = [{"id": e["entity_id"], "name": e["name"], "type": e["type"], "docs": e["source_doc"],
              "deg": deg[e["entity_id"]]} for e in ents]
    known = {n["id"] for n in nodes}
    edges = [{"s": r["source_id"], "t": r["target_id"], "type": r["rel_type"]}
             for r in rels if r["source_id"] in known and r["target_id"] in known]
    return nodes, edges


def compute_views(questions, expand_fn, qvec_fn, systems):
    """Run the real retrieval for every question x system and keep what each hop gathered."""
    out = []
    for q in questions:
        qvec = qvec_fn(q["question"])
        views = {}
        for name, cfg in systems:
            exp = expand_fn(q["question"], qvec=qvec, **cfg)
            views[name] = {"ents": {e.entity_id: e.hop for e in exp.entities},
                           "rels": [[r.source_id, r.target_id, r.rel_type, r.hop] for r in exp.relations]}
        out.append({"id": q["id"], "type": q["type"], "question": q["question"], "gold": q["gold"], "views": views})
    return out


def render_html(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")      # a name can never close the <script>
    return TEMPLATE.replace("__DATA__", payload)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BENCH / "graph_viz.html"))
    ap.add_argument("--questions", default=str(BENCH / "questions.json"))
    ap.add_argument("--no-queries", action="store_true", help="only draw the stored graph")
    ap.add_argument("--max-questions", type=int, default=0)
    args = ap.parse_args(argv)

    from pymilvus import Collection
    from src import config
    from src.ingest.schema import connect

    connect()
    ec, rc = Collection(config.ENTITY_COLLECTION), Collection(config.RELATION_COLLECTION)
    ec.load()
    rc.load()
    nodes, edges = collect_graph(ec, rc)
    data = {"nodes": nodes, "edges": edges, "systems": [], "questions": []}

    qpath = Path(args.questions)
    if not args.no_queries and qpath.exists():
        from src.embeddings.gemini_client import embed_text
        from src.eval.run_eval import SYSTEMS
        from src.ingest import embed_and_load as el
        from src.retrieval.subgraph_expansion import expand

        questions = json.loads(qpath.read_text(encoding="utf-8"))
        if args.max_questions:
            questions = questions[:args.max_questions]
        cache = el.EmbeddingCache()

        def qvec_fn(q):                       # same cache key as run_eval, so no new API calls after an eval run
            key = cache.key("QUERY::" + q)
            if key not in cache.data:
                cache.add({key: embed_text(q, task_type="RETRIEVAL_QUERY")})
            return cache.data[key]

        data["systems"] = [n for n, _ in SYSTEMS]
        data["questions"] = compute_views(questions, expand, qvec_fn, SYSTEMS)
    elif not args.no_queries:
        print(f"[note] {qpath} not found; drawing the stored graph only (run src.eval.make_questions first).")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(render_html(data), encoding="utf-8")
    kinds = Counter(e["type"] for e in edges)
    print(f"Wrote {args.out}: {len(nodes)} nodes, {len(edges)} edges {dict(kinds)}, {len(data['questions'])} questions.")
    print("Open it in a browser (works offline).")
    return 0


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Legal graph in one vector database</title>
<style>
  *{box-sizing:border-box} body{margin:0;font:14px/1.4 system-ui,Segoe UI,Roboto,sans-serif;color:#212529;background:#f8f9fa}
  #app{display:flex;height:100vh}
  #side{width:360px;min-width:360px;padding:16px;overflow:auto;background:#fff;border-right:1px solid #dee2e6}
  h1{font-size:17px;margin:0 0 4px} .sub{color:#495057;margin:0 0 12px;font-size:13px}
  label{display:block;margin:10px 0 3px;font-weight:600;font-size:12px;color:#343a40;text-transform:uppercase;letter-spacing:.03em}
  select{width:100%;padding:6px;font-size:13px} input[type=range]{width:78%} .row{display:flex;align-items:center;gap:8px}
  #hopv{font-weight:700;font-size:18px;min-width:18px}
  #status{margin:12px 0;padding:10px;border-radius:6px;background:#f1f3f5;font-size:13px}
  .ok{background:#d3f9d8!important} .part{background:#fff3bf!important} .bad{background:#ffe3e3!important}
  .legend div{display:flex;align-items:center;gap:8px;margin:3px 0;font-size:12px}
  .sw{display:inline-block;width:26px;height:0;border-top:3px solid} .dot{display:inline-block;width:12px;height:12px;border-radius:50%}
  #list{font-size:12px;margin-top:10px} #list div{padding:2px 0;border-bottom:1px solid #f1f3f5} .gold{font-weight:700;color:#e67700}
  #g{flex:1;height:100vh;background:#fff} .hint{color:#868e96;font-size:11px;margin-top:8px}
</style></head><body>
<div id="app"><div id="side">
  <h1>Legal graph in one vector database</h1>
  <p class="sub">Cases and rules are nodes, relations are edges, all stored as vectors in Milvus. Drag nodes to rearrange.</p>
  <label for="q">Question</label><select id="q"></select>
  <label for="sys">Retrieval system</label><select id="sys"></select>
  <label for="hop">Hop (how far retrieval has expanded)</label>
  <div class="row"><input id="hop" type="range" min="0" max="2" value="2"><span id="hopv">2</span></div>
  <label><input type="checkbox" id="focus" checked> Show only what was retrieved</label>
  <div id="status"></div>
  <div class="legend" id="legend"></div>
  <div id="list"></div>
  <div class="hint">Hop 0 = starting points (entity and relation vector search). Each further hop is ONE batched database query.</div>
</div><svg id="g" viewBox="0 0 1000 720" preserveAspectRatio="xMidYMid meet"></svg></div>
<script>
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg", W = 1000, H = 720;
const TYPE_FILL = {case:"#4c6ef5", rule:"#2f9e44"}, OTHER_FILL = "#868e96";
const EDGE = {cites:"#adb5bd", overturns:"#d6336c", establishes:"#2f9e44", affirms:"#1c7ed6", applies:"#7048e8", distinguishes:"#f08c00"};
const RING = ["#e8590c", "#f59f00", "#fab005", "#ffd43b"], GOLD = "#e67700";
const $ = id => document.getElementById(id), svg = $("g");
const byId = new Map(D.nodes.map(n => [n.id, n]));
const pos = {}; let seed = 7;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
D.nodes.forEach(n => { const a = rnd() * 6.283, r = 80 + rnd() * 280; pos[n.id] = {x: 500 + r * Math.cos(a), y: 360 + r * Math.sin(a)}; });
let tf = {s: 1, cx: 500, cy: 360}, firstLayout = true, cur = null;

// ---------- controls ----------
const qSel = $("q"), sSel = $("sys"), hopEl = $("hop");
qSel.add(new Option("Whole graph (no query)", -1));
D.questions.forEach((q, i) => qSel.add(new Option("[" + q.type + "] " + q.question, i)));
D.systems.forEach(s => sSel.add(new Option(s, s)));
if (D.systems.length) sSel.value = D.systems[D.systems.length - 1];
let maxHop = 2;
D.questions.forEach(q => Object.values(q.views).forEach(v => v.rels.forEach(r => { maxHop = Math.max(maxHop, r[3]); })));
hopEl.max = maxHop; hopEl.value = maxHop; $("hopv").textContent = maxHop;
const qp = new URLSearchParams(location.search);
if (qp.has("q")) {
  const qv = qp.get("q");
  if (/^-?\d+$/.test(qv)) qSel.value = qv;
  else { const idx = D.questions.findIndex(x => x.id === qv || x.id.includes(qv)); if (idx >= 0) qSel.value = idx; }
}
if (qp.has("sys")) {
  const sv = qp.get("sys");
  const match = D.systems.find(s => s === sv || s.startsWith(sv));
  if (match) sSel.value = match;
}
if (qp.has("hop")) {
  const hv = Math.max(0, Math.min(maxHop, parseInt(qp.get("hop"), 10) || 0));
  hopEl.value = hv; $("hopv").textContent = hv;
}
if (qp.has("focus")) $("focus").checked = qp.get("focus") !== "0" && qp.get("focus") !== "false";
const L = $("legend");
L.innerHTML = "<div><span class='dot' style='background:#4c6ef5'></span>case</div><div><span class='dot' style='background:#2f9e44'></span>rule</div>"
  + Object.entries(EDGE).map(([k, c]) => "<div><span class='sw' style='border-color:" + c + "'></span>" + k + "</div>").join("")
  + "<div><span class='sw' style='border-color:" + GOLD + ";border-top-style:dashed'></span>needed evidence, not yet retrieved</div>"
  + "<div><span class='sw' style='border-color:" + GOLD + "'></span>needed evidence, retrieved</div>"
  + "<div>ring colour = hop of arrival:&nbsp;" + RING.map((c, i) => "<span class='dot' style='background:#fff;border:3px solid " + c + "'></span>" + i).join(" ") + "</div>";

// ---------- what to show ----------
function compute() {
  const qi = +qSel.value, focus = $("focus").checked, hop = +hopEl.value;
  const edges = new Map(), nodes = new Set();
  const addEdge = (s, t, type, state, gold) => { const k = s + "|" + t + "|" + type; const old = edges.get(k);
    if (!old || state === "pool" || (state === "missing" && old.state === "faint")) edges.set(k, {s, t, type, state, gold: !!gold || (old && old.gold)}); };
  if (qi < 0) { D.nodes.forEach(n => nodes.add(n.id)); D.edges.forEach(e => addEdge(e.s, e.t, e.type, "plain")); return {qi, nodes, edges, hop}; }
  const q = D.questions[qi], v = q.views[sSel.value];
  if (!focus) { D.nodes.forEach(n => nodes.add(n.id)); D.edges.forEach(e => addEdge(e.s, e.t, e.type, "faint")); }
  const entHop = {};
  Object.entries(v.ents).forEach(([id, h]) => { if (h <= hop) { entHop[id] = h; nodes.add(id); } });
  const goldSet = new Set(); q.gold.forEach(g => g.forEach(k => goldSet.add(k[1] + "|" + k[2] + "|" + k[3])));
  const pool = new Set();
  v.rels.filter(r => r[3] <= hop).forEach(r => { const k = r[0] + "|" + r[1] + "|" + r[2]; pool.add(k);
    addEdge(r[0], r[1], r[2], "pool", goldSet.has(k)); nodes.add(r[0]); nodes.add(r[1]);
    if (!(r[0] in entHop)) entHop[r[0]] = r[3]; if (!(r[1] in entHop)) entHop[r[1]] = r[3]; });
  goldSet.forEach(k => { if (!pool.has(k)) { const p = k.split("|"); addEdge(p[0], p[1], p[2], "missing", true); nodes.add(p[0]); nodes.add(p[1]); } });
  const groups = q.gold.map(g => g.some(k => pool.has(k[1] + "|" + k[2] + "|" + k[3])));
  return {qi, q, v, nodes, edges, hop, entHop, groups, pool, goldSet};
}

// ---------- force layout (Fruchterman-Reingold) ----------
function layout(ids, edges, iters) {
  const idx = new Map(ids.map((id, i) => [id, i])), P = ids.map(id => pos[id]), n = ids.length;
  const E = []; [...edges].forEach(e => { if (idx.has(e.s) && idx.has(e.t)) E.push([idx.get(e.s), idx.get(e.t)]); });
  const k = Math.min(150, Math.sqrt(W * H / Math.max(n, 1)) * 0.6);
  for (let it = 0; it < iters; it++) {
    const temp = 14 * (1 - it / iters) + 0.4, dx = new Float64Array(n), dy = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      let ax = P[i].x - P[j].x, ay = P[i].y - P[j].y; const d = Math.sqrt(ax * ax + ay * ay) + 0.01, f = k * k / d;
      ax = ax / d * f; ay = ay / d * f; dx[i] += ax; dy[i] += ay; dx[j] -= ax; dy[j] -= ay; }
    E.forEach(([a, b]) => { let ax = P[a].x - P[b].x, ay = P[a].y - P[b].y; const d = Math.sqrt(ax * ax + ay * ay) + 0.01, f = d * d / k;
      ax = ax / d * f; ay = ay / d * f; dx[a] -= ax; dy[a] -= ay; dx[b] += ax; dy[b] += ay; });
    for (let i = 0; i < n; i++) { dx[i] -= (P[i].x - 500) * 0.08; dy[i] -= (P[i].y - 360) * 0.08;
      const len = Math.sqrt(dx[i] * dx[i] + dy[i] * dy[i]) + 0.01, m = Math.min(len, temp); P[i].x += dx[i] / len * m; P[i].y += dy[i] / len * m; }
  }
}
function comps(ids, edges) {
  const idx = new Map(ids.map((id, i) => [id, i])), par = ids.map((_, i) => i);
  const f = i => par[i] === i ? i : (par[i] = f(par[i])), E = [];
  [...edges].forEach(e => { if (idx.has(e.s) && idx.has(e.t)) { E.push(e); par[f(idx.get(e.s))] = f(idx.get(e.t)); } });
  const groups = new Map();
  ids.forEach((id, i) => { const r = f(i); if (!groups.has(r)) groups.set(r, {ids: [], edges: []}); groups.get(r).ids.push(id); });
  E.forEach(e => groups.get(f(idx.get(e.s))).edges.push(e));
  return [...groups.values()].sort((a, b) => b.ids.length - a.ids.length);
}
// lay out every connected group on its own, then pack the groups side by side (no giant empty gaps)
function layoutAll(ids, edges, iters) {
  const cs = comps(ids, edges);
  cs.forEach(c => {
    let mx = 0, my = 0; c.ids.forEach(id => { mx += pos[id].x; my += pos[id].y; });
    mx /= c.ids.length; my /= c.ids.length;
    c.ids.forEach(id => { pos[id].x += 500 - mx; pos[id].y += 360 - my; });
    if (c.ids.length > 1) layout(c.ids, c.edges, iters);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    c.ids.forEach(id => { x0 = Math.min(x0, pos[id].x); x1 = Math.max(x1, pos[id].x); y0 = Math.min(y0, pos[id].y); y1 = Math.max(y1, pos[id].y); });
    c.box = {x0, y0, w: x1 - x0 + 110, h: y1 - y0 + 110};
  });
  const rowMax = Math.max(1100, cs.length ? cs[0].box.w : 0); let cx = 0, cy = 0, rowH = 0;
  cs.forEach(c => {
    if (cx > 0 && cx + c.box.w > rowMax) { cx = 0; cy += rowH; rowH = 0; }
    c.ids.forEach(id => { pos[id].x += cx - c.box.x0 + 55; pos[id].y += cy - c.box.y0 + 55; });
    cx += c.box.w; rowH = Math.max(rowH, c.box.h);
  });
}
function fit(ids) {
  if (!ids.length) return;
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  ids.forEach(id => { const p = pos[id]; x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); });
  const s = Math.min((W - 130) / Math.max(x1 - x0, 1), (H - 110) / Math.max(y1 - y0, 1), 2.2);
  tf = {s, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2};
}
const sx = x => (x - tf.cx) * tf.s + W / 2, sy = y => (y - tf.cy) * tf.s + H / 2;

// ---------- drawing ----------
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const label = (parent, x, y, txt, size, fill) => {
  ["halo", "main"].forEach(kind => {
    const t = el("text", {x, y, "font-size": size, "text-anchor": "middle", "font-weight": 600, fill: kind === "halo" ? "#fff" : fill}, parent);
    if (kind === "halo") { t.setAttribute("stroke", "#fff"); t.setAttribute("stroke-width", 4); t.setAttribute("stroke-linejoin", "round"); }
    t.textContent = txt; });
};
const short = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;
const radius = n => Math.min(15, 6 + 1.3 * Math.sqrt(n.deg || 0));
function render() {
  const c = cur; svg.textContent = "";
  const defs = el("defs", {}, svg);
  Object.entries(EDGE).concat([["gold", GOLD]]).forEach(([k, col]) => {
    const m = el("marker", {id: "m-" + k, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 11, markerHeight: 11, markerUnits: "userSpaceOnUse", orient: "auto-start-reverse"}, defs);
    el("path", {d: "M0,0 L10,5 L0,10 z", fill: col}, m); });
  const gE = el("g", {}, svg), gN = el("g", {}, svg), gL = el("g", {}, svg);
  const order = {faint: 0, plain: 1, missing: 2, pool: 3};
  [...c.edges.values()].sort((a, b) => order[a.state] - order[b.state]).forEach(e => {
    const a = pos[e.s], b = pos[e.t], na = byId.get(e.s), nb = byId.get(e.t); if (!a || !b || !na || !nb) return;
    let x1 = sx(a.x), y1 = sy(a.y), x2 = sx(b.x), y2 = sy(b.y); const dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1, r = radius(nb) + 3;
    if (e.state !== "faint" && e.state !== "plain") { x2 -= dx / d * r; y2 -= dy / d * r; }
    const col = e.state === "missing" ? GOLD : (EDGE[e.type] || "#adb5bd"), thick = e.type === "cites" ? 1.8 : 3.4;
    if (e.gold && e.state === "pool") el("line", {x1, y1, x2, y2, stroke: GOLD, "stroke-width": 9, "stroke-opacity": .35, "stroke-linecap": "round"}, gE);
    const ln = el("line", {x1, y1, x2, y2, stroke: col, "stroke-width": e.state === "faint" ? .6 : e.state === "plain" ? (e.type === "cites" ? .8 : 2.6) : thick,
      "stroke-opacity": e.state === "faint" ? .35 : e.state === "plain" ? (e.type === "cites" ? .45 : .95) : 1}, gE);
    if (e.state === "missing") { ln.setAttribute("stroke-dasharray", "7 5"); ln.setAttribute("marker-end", "url(#m-gold)"); }
    else if (e.state === "pool" || (e.state === "plain" && e.type !== "cites")) ln.setAttribute("marker-end", "url(#m-" + (EDGE[e.type] ? e.type : "cites") + ")");
    if (e.type !== "cites" && e.state !== "faint") {
      label(gL, (x1 + x2) / 2, (y1 + y2) / 2 - 4, e.type, 11, col); }
  });
  const important = new Set(); D.edges.forEach(e => { if (e.type !== "cites") { important.add(e.s); important.add(e.t); } });
  [...c.nodes].forEach(id => {
    const n = byId.get(id), p = pos[id]; if (!n || !p) return;
    const inPool = c.qi < 0 ? false : id in c.entHop, ring = inPool ? RING[Math.min(c.entHop[id], RING.length - 1)] : null;
    const dim = c.qi >= 0 && !inPool, goldEnd = c.qi >= 0 && [...c.goldSet].some(k => k.split("|").slice(0, 2).includes(id));
    const g = el("circle", {cx: sx(p.x), cy: sy(p.y), r: radius(n), fill: TYPE_FILL[n.type] || OTHER_FILL, "fill-opacity": dim ? .3 : 1,
      stroke: ring || (dim && goldEnd ? GOLD : "#fff"), "stroke-width": ring ? 4 : (dim && goldEnd ? 3 : 1.5), cursor: "grab"}, gN);
    if (dim && goldEnd) g.setAttribute("stroke-dasharray", "4 3");
    el("title", {}, g).textContent = n.name + " (" + n.type + ")" + (inPool ? " | reached at hop " + c.entHop[id] : "") + "\n" + n.docs;
    g.addEventListener("pointerdown", ev => { drag = id; ev.preventDefault(); });
    if (inPool || (c.qi < 0 && important.has(id)) || (dim && goldEnd)) {
      label(gL, sx(p.x), sy(p.y) - radius(n) - 6, short(n.name, 30), 12, "#212529"); }
  });
}
let drag = null;
svg.addEventListener("pointermove", ev => { if (!drag) return; const r = svg.getBoundingClientRect(), k = Math.min(r.width / W, r.height / H) || 1;
  const px = (ev.clientX - r.left - (r.width - W * k) / 2) / k, py = (ev.clientY - r.top - (r.height - H * k) / 2) / k;
  pos[drag] = {x: (px - W / 2) / tf.s + tf.cx, y: (py - H / 2) / tf.s + tf.cy}; render(); });
["pointerup", "pointerleave"].forEach(t => svg.addEventListener(t, () => { drag = null; }));

// ---------- side panel ----------
function panel() {
  const c = cur, st = $("status"), list = $("list"); list.textContent = ""; st.className = "";
  if (c.qi < 0) {
    const kinds = {}; D.edges.forEach(e => { kinds[e.type] = (kinds[e.type] || 0) + 1; });
    st.textContent = D.nodes.length + " nodes, " + D.edges.length + " edges stored in the vector database: " + Object.entries(kinds).map(([k, v]) => v + " " + k).join(", ") + ".";
    return; }
  const ok = c.groups.filter(Boolean).length, n = c.groups.length;
  st.className = ok === n ? "ok" : ok ? "part" : "bad";
  const nEnt = Object.keys(c.entHop).length;
  st.innerHTML = "<b>Hop \u2264 " + c.hop + ":</b> " + nEnt + " entities, " + c.pool.size + " relations gathered.<br><b>Gold evidence:</b> " +
    (ok === n ? "all " + n + " part(s) retrieved \u2714" : ok ? ok + " of " + n + " parts retrieved (partial)" : "not retrieved yet \u2718");
  const rels = c.v.rels.filter(r => r[3] <= c.hop).sort((a, b) => a[3] - b[3]).slice(0, 60);
  rels.forEach(r => { const d = document.createElement("div"), k = r[0] + "|" + r[1] + "|" + r[2];
    if (c.goldSet.has(k)) d.className = "gold";
    d.textContent = "hop " + r[3] + " \u00b7 " + ((byId.get(r[0]) || {}).name || r[0]) + " \u2014" + r[2] + "\u2192 " + ((byId.get(r[1]) || {}).name || r[1]);
    list.appendChild(d); });
}

// ---------- update ----------
function update() {
  $("hopv").textContent = hopEl.value;
  const c = compute(), ids = [...c.nodes].filter(id => pos[id]); cur = c;
  layoutAll(ids, c.edges.values(), firstLayout ? 260 : 130); firstLayout = false;
  fit(ids); render(); panel();
}
[qSel, sSel, hopEl, $("focus")].forEach(e => e.addEventListener("input", update));
$("focus").addEventListener("change", update); qSel.addEventListener("change", update); sSel.addEventListener("change", update);
update();
</script></body></html>'''


if __name__ == "__main__":
    raise SystemExit(main())
