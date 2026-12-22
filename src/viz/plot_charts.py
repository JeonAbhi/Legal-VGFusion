"""Generate publication-ready SVG charts (and optional PNG via Chrome) from data/benchmark/*.json.

Zero external plotting dependencies (pure Python SVG generator).

Usage:
    python -m src.viz.plot_charts
    python -m src.viz.plot_charts --png
"""
import argparse
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

BENCH = Path("data/benchmark")
OUT_DIR = Path("docs/charts")


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _svg_header(w: int, h: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="background:#ffffff;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif">',
        f'  <text x="{w / 2}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#1e293b">{html.escape(title)}</text>',
    ]


def chart_ablation(out_path: Path):
    """Grouped bar chart: Naive Chunk RAG vs S1-S5 across Pool, Top-5, Top-10, and Hop-Aware."""
    k5_emb = _load_json(BENCH / "results_questions_k5_embedding.json") or []
    k10_emb = _load_json(BENCH / "results_questions_k10_embedding.json") or []
    k5_hop = _load_json(BENCH / "results_questions_k5_hop_aware.json") or []
    nr5 = _load_json(BENCH / "naive_rag_questions_k5.json") or []
    nr10 = _load_json(BENCH / "naive_rag_questions_k10.json") or []

    groups = []
    if nr5 or nr10:
        groups.append((
            "Naive Chunk RAG",
            [
                ("Doc Hit (k=5)", _mean(r["doc_hit"] for r in nr5) if nr5 else 0.0, "#94a3b8"),
                ("Passage (k=5)", _mean(r["passage_hit"] for r in nr5) if nr5 else 0.0, "#64748b"),
                ("Passage (k=10)", _mean(r["passage_hit"] for r in nr10) if nr10 else 0.0, "#475569"),
            ],
        ))

    sys_short = [
        ("S1 entity-only (naive single-hop)", "S1 Entity-Only"),
        ("S2 + relation seeds, no expansion", "S2 +Rel Seeds"),
        ("S3 1-hop expansion", "S3 1-Hop"),
        ("S4 2-hop expansion", "S4 2-Hop"),
        ("S5 full: 2-hop + relation seeds", "S5 Full"),
    ]
    for full_name, label in sys_short:
        r5 = [r for r in k5_emb if r["system"] == full_name]
        r10 = [r for r in k10_emb if r["system"] == full_name]
        rh = [r for r in k5_hop if r["system"] == full_name]
        groups.append((
            label,
            [
                ("Pool Hit", _mean(r["pool_hit"] for r in r5), "#93c5fd"),
                ("Top-5 (emb)", _mean(r["topk_hit"] for r in r5), "#3b82f6"),
                ("Top-10 (emb)", _mean(r["topk_hit"] for r in r10), "#1d4ed8"),
                ("Top-5 (hop_aware)", _mean(r["topk_hit"] for r in rh), "#0f766e"),
            ],
        ))

    w, h = 920, 420
    pad_l, pad_r, pad_t, pad_b = 64, 30, 68, 76
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = _svg_header(w, h, "Retrieval Hit Rate: Naive Chunk RAG vs. Single-Store Vector-Graph Fusion (20 Questions)")

    # Legend
    leg_items = [
        ("Doc/Pool Hit", "#93c5fd"),
        ("Top-5 (embedding)", "#3b82f6"),
        ("Top-10 (embedding)", "#1d4ed8"),
        ("Top-5 (hop_aware)", "#0f766e"),
        ("Naive Passage Hit", "#64748b"),
    ]
    lx = pad_l
    for lbl, col in leg_items:
        lines.append(f'  <rect x="{lx}" y="42" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 17}" y="52" font-size="11" fill="#334155">{html.escape(lbl)}</text>')
        lx += len(lbl) * 6.5 + 32

    # Grid & Y axis
    for tick in (0.0, 0.25, 0.50, 0.75, 1.00):
        y = pad_t + ph * (1.0 - tick)
        lines.append(f'  <line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tick:.2f}</text>')
    lines.append(f'  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#64748b" stroke-width="1.2"/>')
    lines.append(f'  <line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#64748b" stroke-width="1.2"/>')

    gw = pw / max(len(groups), 1)
    for gi, (gname, bars) in enumerate(groups):
        gx = pad_l + gi * gw + 10
        bw = min(24.0, (gw - 24) / max(len(bars), 1))
        total_bw = bw * len(bars) + 4 * (len(bars) - 1)
        start_x = pad_l + gi * gw + (gw - total_bw) / 2
        for bi, (_, val, col) in enumerate(bars):
            bx = start_x + bi * (bw + 4)
            bh = max(1.0, ph * val)
            by = pad_t + ph - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            if val > 0:
                lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#1e293b">{val:.2f}</text>')
        cx = pad_l + (gi + 0.5) * gw
        lines.append(f'  <text x="{cx:.1f}" y="{pad_t + ph + 20}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">{html.escape(gname)}</text>')

    lines.append('  <text x="18" y="210" transform="rotate(-90 18 210)" text-anchor="middle" font-size="12" fill="#334155">Hit Rate (0.00 - 1.00)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def chart_scaling(out_path: Path):
    """Line chart of 2-hop batched expansion latency vs relation count (None vs INVERTED)."""
    dbms = _load_json(BENCH / "dbms_bench.json")
    if not dbms or not dbms.get("graph_scaling"):
        return
    rows = dbms["graph_scaling"]
    sizes = sorted({r["relations"] for r in rows})
    by_key = {(r["relations"], r["scalar_index"]): r for r in rows}

    w, h = 820, 400
    pad_l, pad_r, pad_t, pad_b = 70, 35, 68, 62
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_y = max(max(r["p95_2hop_ms"] for r in rows), 25.0) * 1.12
    lines = _svg_header(w, h, "DBMS Graph Scaling: Batched 2-Hop Frontier Expansion Latency in Milvus")

    series = [
        ("None", "mean_2hop_ms", "Unindexed (Mean ms)", "#dc2626", "none"),
        ("None", "p95_2hop_ms", "Unindexed (P95 ms)", "#f87171", "6,4"),
        ("INVERTED", "mean_2hop_ms", "INVERTED Index (Mean ms)", "#0f766e", "none"),
        ("INVERTED", "p95_2hop_ms", "INVERTED Index (P95 ms)", "#14b8a6", "6,4"),
    ]
    lx = pad_l
    for _, _, lbl, col, dash in series:
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        lines.append(f'  <line x1="{lx}" y1="48" x2="{lx + 22}" y2="48" stroke="{col}" stroke-width="2.8"{da}/>')
        lines.append(f'  <text x="{lx + 27}" y="52" font-size="11" fill="#334155">{html.escape(lbl)}</text>')
        lx += len(lbl) * 6.3 + 42

    for i in range(5):
        val = max_y * i / 4
        y = pad_t + ph * (1 - i / 4)
        lines.append(f'  <line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{val:.0f} ms</text>')
    lines.append(f'  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#64748b" stroke-width="1.2"/>')
    lines.append(f'  <line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#64748b" stroke-width="1.2"/>')

    xs = [pad_l + (i / max(len(sizes) - 1, 1)) * pw for i in range(len(sizes))]
    for x, sz in zip(xs, sizes):
        lines.append(f'  <text x="{x:.1f}" y="{pad_t + ph + 20}" text-anchor="middle" font-size="11" fill="#334155">{sz:,}</text>')
    lines.append(f'  <text x="{pad_l + pw / 2}" y="{h - 14}" text-anchor="middle" font-size="12" fill="#334155">Number of Directed Relations in Milvus Collection</text>')

    for idx_mode, field, _, col, dash in series:
        pts: List[Tuple[float, float, float]] = []
        for x, sz in zip(xs, sizes):
            rec = by_key.get((sz, idx_mode))
            if rec:
                v = rec[field]
                y = pad_t + ph * (1 - v / max_y)
                pts.append((x, y, v))
        if len(pts) >= 2:
            d = " ".join(f"{'M' if i == 0 else 'L'}{p[0]:.1f},{p[1]:.1f}" for i, p in enumerate(pts))
            da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            lines.append(f'  <path d="{d}" fill="none" stroke="{col}" stroke-width="2.5"{da}/>')
        for x, y, v in pts:
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
            if field == "mean_2hop_ms" or (x == xs[-1] and field == "p95_2hop_ms"):
                if idx_mode == "INVERTED" and field == "p95_2hop_ms":
                    dy = -8
                else:
                    dy = -8 if idx_mode == "None" else 15
                lines.append(f'  <text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{col}">{v:.1f}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def chart_hard2hop_and_twostore(out_path: Path):
    """Two-panel chart: Seed=1 2-hop separation (left) and Single-Store vs Two-Store latency/hit (right)."""
    hard = _load_json(BENCH / "results_questions_hard_2hop_k5_hop_aware_seed1.json") or []
    two = _load_json(BENCH / "two_store_k5_hop_aware.json") or []
    k5_hop = _load_json(BENCH / "results_questions_k5_hop_aware.json") or []

    w, h = 920, 380
    lines = _svg_header(w, h, "Seed-Budget 2-Hop Separation (Left) & Single-Store vs. Two-Store Hybrid Latency (Right)")

    # Left panel: Hard 2-hop seed=1
    pl, pt, pw, ph = 58, 70, 380, 235
    lines.append(f'  <text x="{pl + pw / 2}" y="54" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Harder 2-Hop (top_k_seed=1, hop_aware k=5)</text>')
    for tick in (0.0, 0.25, 0.50, 0.75, 1.00):
        y = pt + ph * (1 - tick)
        lines.append(f'  <line x1="{pl}" y1="{y:.1f}" x2="{pl + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{pl - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{tick:.2f}</text>')
    lines.append(f'  <line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#64748b"/>')
    lines.append(f'  <line x1="{pl}" y1="{pt + ph}" x2="{pl + pw}" y2="{pt + ph}" stroke="#64748b"/>')

    sys_short = [
        ("S1 entity-only (naive single-hop)", "S1"),
        ("S2 + relation seeds, no expansion", "S2"),
        ("S3 1-hop expansion", "S3 (1h)"),
        ("S4 2-hop expansion", "S4 (2h)"),
        ("S5 full: 2-hop + relation seeds", "S5 Full"),
    ]
    gw = pw / len(sys_short)
    for i, (full_name, lbl) in enumerate(sys_short):
        rs = [r for r in hard if r["system"] == full_name]
        val = _mean(r["topk_hit"] for r in rs)
        col = "#0f766e" if val >= 0.99 else "#3b82f6" if val > 0 else "#cbd5e1"
        bw = 38
        bx = pl + (i + 0.5) * gw - bw / 2
        bh = max(2.0, ph * val)
        by = pt + ph - bh
        lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{val:.2f}</text>')
        lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{pt + ph + 18}" text-anchor="middle" font-size="11" fill="#334155">{lbl}</text>')

    # Right panel: Two-store vs Single-store Milvus latency & Top-5 hit
    rl, rt, rw, rh = 510, 70, 380, 235
    lines.append(f'  <text x="{rl + rw / 2}" y="54" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">DB Traversal Latency &amp; Top-5 Hit (20 Questions)</text>')
    comp = []
    if two:
        comp.append(("Two-Store (SQLite)", _mean(r["db_ms"] for r in two), _mean(r["topk_hit"] for r in two), "#f59e0b"))
    s4_rows = [r for r in k5_hop if r["system"] == "S4 2-hop expansion"]
    s5_rows = [r for r in k5_hop if r["system"] == "S5 full: 2-hop + relation seeds"]
    if s4_rows:
        comp.append(("Single-Store S4", 1000 * _mean(r["milvus_s"] for r in s4_rows), _mean(r["topk_hit"] for r in s4_rows), "#3b82f6"))
    if s5_rows:
        comp.append(("Single-Store S5", 1000 * _mean(r["milvus_s"] for r in s5_rows), _mean(r["topk_hit"] for r in s5_rows), "#0f766e"))

    max_ms = max([c[1] for c in comp] + [100.0]) * 1.25
    for i in range(5):
        v = max_ms * i / 4
        y = rt + rh * (1 - i / 4)
        lines.append(f'  <line x1="{rl}" y1="{y:.1f}" x2="{rl + rw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{rl - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{v:.0f} ms</text>')
    lines.append(f'  <line x1="{rl}" y1="{rt}" x2="{rl}" y2="{rt + rh}" stroke="#64748b"/>')
    lines.append(f'  <line x1="{rl}" y1="{rt + rh}" x2="{rl + rw}" y2="{rt + rh}" stroke="#64748b"/>')

    if comp:
        cgw = rw / len(comp)
        for i, (lbl, ms, hit, col) in enumerate(comp):
            bw = 54
            bx = rl + (i + 0.5) * cgw - bw / 2
            bh = max(2.0, rh * (ms / max_ms))
            by = rt + rh - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{ms:.1f} ms</text>')
            lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{by + bh / 2 + 4:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#fff">hit {hit:.2f}</text>')
            lines.append(f'  <text x="{bx + bw / 2:.1f}" y="{rt + rh + 18}" text-anchor="middle" font-size="10" fill="#334155">{html.escape(lbl)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_gallery(svgs: List[Path], out_html: Path):
    cards = "\n".join(f'<h2>{p.stem}</h2><img src="{p.name}" style="max-width:100%;border:1px solid #cbd5e1;border-radius:6px;margin-bottom:24px"/>' for p in svgs if p.exists())
    out_html.write_text(
        f'<!doctype html><html><head><meta charset="utf-8"><title>Benchmark Charts</title></head>'
        f'<body style="max-width:980px;margin:24px auto;font-family:system-ui,sans-serif">{cards}</body></html>',
        encoding="utf-8",
    )


def render_pngs(svgs: List[Path]):
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        print("[note] Chrome not found for PNG conversion; SVGs are ready.")
        return
    for svg in svgs:
        if not svg.exists():
            continue
        png = svg.with_suffix(".png")
        svg_txt = svg.read_text(encoding="utf-8")
        mw = re.search(r'width="(\d+)"', svg_txt)
        mh = re.search(r'height="(\d+)"', svg_txt)
        vw, vh = (int(mw.group(1)), int(mh.group(1))) if (mw and mh) else (920, 420)
        html_tmp = svg.with_suffix(".tmp.html")
        html_tmp.write_text(f'<!doctype html><html><body style="margin:0;overflow:hidden;background:#fff">{svg_txt}</body></html>', encoding="utf-8")
        tmp_png = Path(tempfile.gettempdir()) / f"chart_{svg.stem}.png"
        try:
            subprocess.run([
                str(chrome), "--headless", "--no-sandbox", "--disable-gpu",
                f"--user-data-dir={tempfile.gettempdir()}\\chr_charts",
                f"--window-size={vw},{vh}", f"--screenshot={tmp_png}", html_tmp.resolve().as_uri(),
            ], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if tmp_png.exists():
                shutil.copy2(tmp_png, png)
        finally:
            if html_tmp.exists():
                html_tmp.unlink()
            if tmp_png.exists():
                tmp_png.unlink()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", action="store_true", help="Also render PNG versions via headless Chrome")
    args = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svgs = [
        OUT_DIR / "ablation_comparison.svg",
        OUT_DIR / "dbms_scaling.svg",
        OUT_DIR / "hard_2hop_and_two_store.svg",
    ]
    chart_ablation(svgs[0])
    chart_scaling(svgs[1])
    chart_hard2hop_and_twostore(svgs[2])
    build_gallery(svgs, OUT_DIR / "charts_gallery.html")
    if args.png:
        render_pngs(svgs)
    print("Generated charts:", ", ".join(str(p) for p in svgs if p.exists()))


if __name__ == "__main__":
    main()
