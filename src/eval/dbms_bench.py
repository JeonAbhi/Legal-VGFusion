"""DBMS-focused Milvus benchmarks for single-store vector-graph retrieval.

Measures three database systems dimensions directly inside Milvus v2.6.9:
  1. Scalar index ablation: latency of batched hop expansion (`source_id in [...] or
     target_id in [...]`) WITHOUT scalar indexes vs. WITH `INVERTED` scalar indexes on
     `source_id`, `target_id`, and `entity_id` (and `BITMAP` on `rel_type`).
  2. HNSW `ef` parameter sweep (ef in [16, 32, 64, 128, 256]): seed search latency vs.
     pool/top-k recall on the real benchmark.
  3. Graph-size scaling: single-pass 2-hop expansion latency on synthetic/cloned relation
     collections of N = [250, 1000, 2500, 5000] edges (with and without INVERTED index).

Usage:
    python -m src.eval.dbms_bench
    python -m src.eval.dbms_bench --apply-scalar-index   # keeps INVERTED indexes on live collections
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, utility

from src import config
from src.embeddings.gemini_client import embed_text
from src.eval.run_eval import SYSTEMS, evaluate
from src.ingest import embed_and_load as el
from src.ingest.resolve import hash32
from src.ingest.schema import connect, get_or_create_collection, relation_schema
from src.retrieval import subgraph_expansion as se
from src.retrieval.rerank import rerank_items

BENCH = Path("data/benchmark")


def _drop_scalar_indexes(coll: Collection, fields: list):
    coll.release()
    for f in fields:
        for idx in list(coll.indexes):
            if idx.field_name == f:
                coll.drop_index(index_name=idx.index_name)
    coll.load()


def _create_scalar_indexes(coll: Collection, specs: list):
    coll.release()
    for field_name, index_type in specs:
        idx_name = f"idx_{field_name}_{index_type.lower()}"
        existing = [idx for idx in coll.indexes if idx.field_name == field_name]
        if not existing:
            coll.create_index(
                field_name=field_name,
                index_params={"index_type": index_type},
                index_name=idx_name,
            )
    coll.load()


def _time_expansion_queries(questions, qvecs, runs: int = 3):
    """Measure pure Milvus db_seconds across all 20 questions for S5 (2-hop + relation seeds)."""
    # Warm-up
    se.expand(questions[0]["question"], hops=2, use_relation_seeds=True, qvec=qvecs[0])
    all_ms = []
    for _ in range(runs):
        for q, qv in zip(questions, qvecs):
            exp = se.expand(q["question"], hops=2, use_relation_seeds=True, qvec=qv)
            all_ms.append(exp.db_seconds * 1000.0)
    all_ms.sort()
    p95 = all_ms[min(len(all_ms) - 1, int(0.95 * len(all_ms)))]
    return {
        "mean_ms": round(statistics.mean(all_ms), 2),
        "median_ms": round(statistics.median(all_ms), 2),
        "p95_ms": round(p95, 2),
        "samples": len(all_ms),
    }


def benchmark_scalar_index(questions, qvecs, keep_index: bool = False):
    ec = Collection(config.ENTITY_COLLECTION)
    rc = Collection(config.RELATION_COLLECTION)

    _drop_scalar_indexes(ec, ["entity_id", "type"])
    _drop_scalar_indexes(rc, ["source_id", "target_id", "rel_type"])
    no_idx = _time_expansion_queries(questions, qvecs)

    _create_scalar_indexes(ec, [("entity_id", "INVERTED")])
    _create_scalar_indexes(rc, [("source_id", "INVERTED"), ("target_id", "INVERTED"), ("rel_type", "BITMAP")])
    with_idx = _time_expansion_queries(questions, qvecs)

    if not keep_index:
        _drop_scalar_indexes(ec, ["entity_id"])
        _drop_scalar_indexes(rc, ["source_id", "target_id", "rel_type"])

    return {"without_scalar_index": no_idx, "with_inverted_bitmap_index": with_idx}


def benchmark_hnsw_ef(questions, cache, ef_values=(16, 32, 64, 128, 256)):
    orig_ef = se.SEARCH_PARAMS["params"]["ef"]

    def qvec_fn(txt):
        key = cache.key("QUERY::" + txt)
        if key not in cache.data:
            cache.add({key: embed_text(txt, task_type="RETRIEVAL_QUERY")})
        return cache.data[key]

    embedder = lambda texts: el._embed_all(texts, cache, progress=False)
    results = []
    try:
        for ef in ef_values:
            se.SEARCH_PARAMS["params"]["ef"] = ef
            rows = evaluate(questions, 5, se.expand, rerank_items, qvec_fn, embedder, rerank_mode="hop_aware")
            s5 = [r for r in rows if r["system"] == SYSTEMS[-1][0]]
            results.append({
                "ef": ef,
                "pool_hit": round(sum(r["pool_hit"] for r in s5) / len(s5), 2),
                "topk_hit": round(sum(r["topk_hit"] for r in s5) / len(s5), 2),
                "milvus_ms": round(1000 * sum(r["milvus_s"] for r in s5) / len(s5), 1),
            })
    finally:
        se.SEARCH_PARAMS["params"]["ef"] = orig_ef
    return results


def benchmark_graph_scaling(sizes=(250, 1000, 2500, 5000, 10000, 25000)):
    """Measure batched scalar-filter 2-hop expansion latency as relation count scales."""
    tmp_name = "legal_relations_scale_tmp"
    rng = np.random.default_rng(42)
    out = []
    try:
        for n in sizes:
            # Generate deterministic graph topology + normalized embeddings once per size n
            n_nodes = max(100, n // 4)
            pks, srcs, tgts, types, docs = [], [], [], [], []
            for i in range(n):
                s = f"case::syn_{i % n_nodes}"
                t = f"case::syn_{(i * 7 + 13) % n_nodes}"
                ty = "overturns" if i % 50 == 0 else "cites"
                pks.append(hash32(str(i), s, t, ty))
                srcs.append(s)
                tgts.append(t)
                types.append(ty)
                docs.append(f"syn_{i % n_nodes}")
            mat = rng.normal(size=(n, config.EMBEDDING_DIM)).astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = (mat / norms).tolist()

            for indexed in (False, True):
                if utility.has_collection(tmp_name):
                    utility.drop_collection(tmp_name)
                coll = get_or_create_collection(tmp_name, relation_schema())
                for j in range(0, n, 2000):
                    coll.upsert([pks[j:j + 2000], srcs[j:j + 2000], tgts[j:j + 2000],
                                 types[j:j + 2000], docs[j:j + 2000], vecs[j:j + 2000]])
                coll.flush()
                if indexed:
                    coll.create_index("source_id", {"index_type": "INVERTED"}, index_name="idx_src")
                    coll.create_index("target_id", {"index_type": "INVERTED"}, index_name="idx_tgt")
                coll.load()

                # Warm-up + time 15 2-hop batched frontier expansions
                se._expand_one_hop({f"case::syn_0"}, coll)
                lat_ms = []
                for seed_i in range(15):
                    frontier = {f"case::syn_{(seed_i * 3 + k) % n_nodes}" for k in range(5)}
                    t0 = time.perf_counter()
                    for _ in range(2):
                        rows = se._expand_one_hop(frontier, coll)
                        next_f = set()
                        for r in rows:
                            next_f.add(r["source_id"])
                            next_f.add(r["target_id"])
                        frontier = next_f - frontier
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                out.append({
                    "relations": n,
                    "scalar_index": "INVERTED" if indexed else "None",
                    "mean_2hop_ms": round(statistics.mean(lat_ms), 2),
                    "p95_2hop_ms": round(sorted(lat_ms)[int(0.95 * len(lat_ms))], 2),
                })
    finally:
        if utility.has_collection(tmp_name):
            utility.drop_collection(tmp_name)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(BENCH / "questions.json"))
    ap.add_argument("--apply-scalar-index", action="store_true",
                    help="Keep INVERTED/BITMAP scalar indexes on live collections after benchmarking")
    ap.add_argument("--skip-scaling", action="store_true")
    args = ap.parse_args(argv)

    connect()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    cache = el.EmbeddingCache()
    qvecs = []
    for q in questions:
        key = cache.key("QUERY::" + q["question"])
        if key not in cache.data:
            cache.add({key: embed_text(q["question"], task_type="RETRIEVAL_QUERY")})
        qvecs.append(cache.data[key])

    scalar_res = benchmark_scalar_index(questions, qvecs, keep_index=args.apply_scalar_index)
    hnsw_res = benchmark_hnsw_ef(questions, cache)
    scale_res = [] if args.skip_scaling else benchmark_graph_scaling()

    report = {"scalar_index": scalar_res, "hnsw_ef": hnsw_res, "graph_scaling": scale_res}
    (BENCH / "dbms_bench.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    lines = [
        "# Milvus DBMS Experiments\n",
        "## 1. Scalar Index Ablation (`source_id`, `target_id` INVERTED + `rel_type` BITMAP)\n",
        "| Mode | Mean Milvus ms/query | Median ms/query | P95 ms/query |",
        "|---|---|---|---|",
        f"| Without scalar index | {scalar_res['without_scalar_index']['mean_ms']} | "
        f"{scalar_res['without_scalar_index']['median_ms']} | {scalar_res['without_scalar_index']['p95_ms']} |",
        f"| With INVERTED + BITMAP index | {scalar_res['with_inverted_bitmap_index']['mean_ms']} | "
        f"{scalar_res['with_inverted_bitmap_index']['median_ms']} | {scalar_res['with_inverted_bitmap_index']['p95_ms']} |",
        "\n## 2. HNSW `ef` Sweep (S5, hop-aware k=5)\n",
        "| HNSW ef | Pool hit | Top-5 hit | Milvus ms/query |",
        "|---|---|---|---|",
    ]
    for r in hnsw_res:
        lines.append(f"| {r['ef']} | {r['pool_hit']:.2f} | {r['topk_hit']:.2f} | {r['milvus_ms']} |")
    if scale_res:
        lines += [
            "\n## 3. Graph Scaling (2-hop batched frontier expansion)\n",
            "| Relations | Scalar Index | Mean 2-hop ms | P95 2-hop ms |",
            "|---|---|---|---|",
        ]
        for r in scale_res:
            lines.append(f"| {r['relations']} | {r['scalar_index']} | {r['mean_2hop_ms']} | {r['p95_2hop_ms']} |")

    md = "\n".join(lines) + "\n"
    (BENCH / "dbms_bench.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
