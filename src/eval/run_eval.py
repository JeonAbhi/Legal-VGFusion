"""Evaluate retrieval on data/benchmark/questions.json. Needs Milvus + the embedding API only
(no generative model). Five systems form the baseline and ablation table:

  S1  entity-only        naive single-hop vector retrieval over case entities
  S2  + relation seeds   adds relation vectors as seeds, no graph expansion
  S3  1-hop expansion    entity seeds + one batched expansion
  S4  2-hop expansion    entity seeds + two hops
  S5  full               2 hops + relation seeds   (the proposed system)

Per question and system we record whether the gold evidence is in the candidate POOL (retrieval
quality) and in the top-k after the reranker (end quality), group recall, deterministic
extractive answer accuracy, and time split into Milvus time vs. reranking time. Query and
candidate embeddings are cached on disk.

    python -m src.eval.run_eval                         # k = 5, embedding rerank
    python -m src.eval.run_eval --k 10                  # k = 10 (keeps k=5 table too)
    python -m src.eval.run_eval --k 5 --rerank hop_aware
"""
import argparse
import json
import time
from pathlib import Path

SYSTEMS = [
    ("S1 entity-only (naive single-hop)", dict(hops=0, use_relation_seeds=False)),
    ("S2 + relation seeds, no expansion", dict(hops=0, use_relation_seeds=True)),
    ("S3 1-hop expansion", dict(hops=1, use_relation_seeds=False)),
    ("S4 2-hop expansion", dict(hops=2, use_relation_seeds=False)),
    ("S5 full: 2-hop + relation seeds", dict(hops=2, use_relation_seeds=True)),
]
BENCH = Path("data/benchmark")


def pool_keys(exp):
    return ({("rel", r.source_id, r.target_id, r.rel_type) for r in exp.relations}
            | {("ent", e.entity_id) for e in exp.entities})


def group_score(groups, keys, q=None):
    """-> (all groups satisfied?, fraction of groups satisfied).
    For control questions (no gold overruling), succeeds iff no `overturns` relation targets q['target_id']."""
    if not groups:
        if q and q.get("type") == "control" and q.get("target_id"):
            target = q["target_id"]
            hallucinated = any(k[0] == "rel" and k[2] == target and k[3] == "overturns" for k in keys)
            ok = not hallucinated
            return ok, 1.0 if ok else 0.0
        return True, 1.0
    ok = [any(tuple(g) in keys for g in group) for group in groups]
    return all(ok), sum(ok) / len(ok)


def extractive_answer(q, top_items, name_of):
    """Zero-LLM deterministic extractive answer from top-k retrieved items."""
    keys = [k for _, k in top_items]
    if q.get("type") == "control":
        target = q.get("target_id", "")
        hits = [k for k in keys if k[0] == "rel" and k[2] == target and k[3] == "overturns"]
        if hits:
            return f"Yes, overruled by {name_of(hits[0][1])}.", False
        return "No overruling relation found in retrieved graph.", True

    gold = q.get("gold", [])
    if q.get("type") == "2hop" and len(gold) >= 2:
        ov_target = gold[0][0][2]
        ov_src = gold[0][0][1]
        has_ov = tuple(gold[0][0]) in keys
        cites = [k[2] for k in keys if k[0] == "rel" and k[1] == ov_target and k[3] == "cites"]
        ok = has_ov and bool(cites)
        if ok:
            cited_names = ", ".join(name_of(c) for c in cites[:3])
            return f"{name_of(ov_src)} overruled {name_of(ov_target)}, which relied on: {cited_names}.", True
        return "Insufficient multi-hop evidence in top-k.", False

    # 1-hop overruling or chain questions
    if gold and gold[0]:
        target = gold[0][0][2]
        hits = [k for k in keys if k[0] == "rel" and k[2] == target and k[3] == "overturns"]
        expected_srcs = {g[1] for g in gold[0] if len(g) >= 4 and g[3] == "overturns"}
        if hits and (not expected_srcs or hits[0][1] in expected_srcs):
            return f"Yes, overruled by {name_of(hits[0][1])}.", True
        ok, _ = group_score(gold, set(keys), q=q)
        if ok:
            return "Supporting relation retrieved in top-k.", True
    return "No overruling relation found in top-k.", False


def evaluate(questions, k, expand_fn, rerank_fn, qvec_fn, embedder, rerank_mode="embedding", top_k_seed=None):
    rows = []
    for q in questions:
        qvec = qvec_fn(q["question"])
        for name, cfg in SYSTEMS:
            t0 = time.perf_counter()
            kw = dict(cfg)
            if top_k_seed is not None:
                kw["top_k_seed"] = top_k_seed
            exp = expand_fn(q["question"], qvec=qvec, **kw)
            expand_s = time.perf_counter() - t0
            pool = pool_keys(exp)
            t1 = time.perf_counter()
            top_items = rerank_fn(q["question"], exp, top_n=k, mode=rerank_mode, embedder=embedder)
            rerank_s = time.perf_counter() - t1
            top = {key for _, key in top_items}
            pool_hit, _ = group_score(q.get("gold", []), pool, q=q)
            top_hit, top_rec = group_score(q.get("gold", []), top, q=q)
            ans_text, ans_ok = extractive_answer(q, top_items, exp.name_of)
            rows.append({
                "system": name, "qid": q["id"], "qtype": q["type"],
                "pool_hit": pool_hit, "topk_hit": top_hit,
                "topk_group_recall": top_rec, "answer_ok": ans_ok,
                "answer": ans_text, "pool_size": len(pool),
                "milvus_s": exp.db_seconds, "expand_s": expand_s, "rerank_s": rerank_s,
            })
    return rows


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def summarize(rows, k, rerank_mode="embedding"):
    systems = [n for n, _ in SYSTEMS]
    types = sorted({r["qtype"] for r in rows})
    n_q = len({r["qid"] for r in rows})
    out = [f"\n{n_q} questions, k = {k}, rerank = {rerank_mode}\n",
           "| System | Pool hit | Top-k hit | Top-k group recall | Extractive ans | Milvus ms/query | Rerank s/query |",
           "|---|---|---|---|---|---|---|"]
    for s in systems:
        rs = [r for r in rows if r["system"] == s]
        ans_acc = _mean(r.get("answer_ok", r["topk_hit"]) for r in rs)
        out.append(f"| {s} | {_mean(r['pool_hit'] for r in rs):.2f} | {_mean(r['topk_hit'] for r in rs):.2f} | "
                   f"{_mean(r['topk_group_recall'] for r in rs):.2f} | {ans_acc:.2f} | "
                   f"{1000 * _mean(r['milvus_s'] for r in rs):.0f} | {_mean(r['rerank_s'] for r in rs):.2f} |")
    for title, field in (("Pool hit by question type", "pool_hit"), ("Top-k hit by question type", "topk_hit")):
        out += [f"\n{title}\n", "| System | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
        for s in systems:
            cells = [f"{_mean(r[field] for r in rows if r['system'] == s and r['qtype'] == t):.2f}" for t in types]
            out.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rerank", choices=["embedding", "hop_aware", "llm"], default="embedding")
    ap.add_argument("--top-k-seed", type=int, default=None, help="Override config.TOP_K_SEED (e.g. 1 or 2 for harder 2-hop)")
    ap.add_argument("--questions", default=str(BENCH / "questions.json"))
    ap.add_argument("--out", default="", help="Optional JSON output path (also saves per-k/rerank copy)")
    args = ap.parse_args(argv)

    from src.embeddings.gemini_client import embed_text
    from src.ingest import embed_and_load as el
    from src.ingest.schema import connect
    from src.retrieval.rerank import rerank_items
    from src.retrieval.subgraph_expansion import expand

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    connect()
    cache = el.EmbeddingCache()

    def qvec_fn(q):
        key = cache.key("QUERY::" + q)
        if key not in cache.data:
            cache.add({key: embed_text(q, task_type="RETRIEVAL_QUERY")})
        return cache.data[key]

    embedder = lambda texts: el._embed_all(texts, cache, progress=False)
    rows = evaluate(questions, args.k, expand, rerank_items, qvec_fn, embedder,
                    rerank_mode=args.rerank, top_k_seed=args.top_k_seed)

    qstem = Path(args.questions).stem
    seed_tag = f"_seed{args.top_k_seed}" if args.top_k_seed is not None else ""
    tag = f"{qstem}_k{args.k}_{args.rerank}{seed_tag}"
    out_json = Path(args.out) if args.out else (BENCH / f"results_{tag}.json")
    out_json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    (BENCH / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    summary = summarize(rows, args.k, rerank_mode=args.rerank)
    full = SYSTEMS[-1][0]
    misses = [r["qid"] for r in rows if r["system"] == full and not r["topk_hit"]]
    miss_block = f"\nFull system misses in the top-{args.k}: {len(misses)}" + ("".join(f"\n  {m}" for m in misses))
    (BENCH / f"eval_{tag}.md").write_text(summary + "\n" + miss_block + "\n", encoding="utf-8")

    print(summary)
    print(miss_block)
    print(f"\nSaved results to {out_json} and summary table to {BENCH / f'eval_{tag}.md'}")


if __name__ == "__main__":
    main()
