"""Two-Store Hybrid Baseline: Milvus (vector search on entities) + SQLite (relational graph traversal).

Represents the traditional dual-database architecture from our proposal:
  - Store 1 (Milvus `legal_entities`): HNSW vector search for Hop-0 entity seeds.
  - Store 2 (SQLite `relations_graph.db`): B-tree indexed relational edge table
    (`idx_rel_src`, `idx_rel_tgt`) queried across hops 1..N via SQL `IN` clauses.

Measures retrieval accuracy, cross-store latency breakdown (Milvus ms vs. SQLite ms),
and synchronization overhead vs. single-store Vector-Graph Fusion (`S4`/`S5`).

Usage:
    python -m src.baselines.two_store_hybrid --sync --k 5
    python -m src.baselines.two_store_hybrid --k 5 --top-k-seed 1 --questions data/benchmark/questions_hard_2hop.json
"""
import argparse
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set

from pymilvus import Collection

from src import config
from src.embeddings.gemini_client import embed_text
from src.eval.run_eval import extractive_answer, group_score, pool_keys
from src.ingest import embed_and_load as el
from src.ingest.schema import connect
from src.retrieval.rerank import rerank_items
from src.retrieval.subgraph_expansion import (
    CandidateEntity,
    CandidateRelation,
    ENTITY_FIELDS,
    ExpansionResult,
    _search,
)

BENCH = Path("data/benchmark")
DEFAULT_DB = BENCH / "relations_graph.db"


@dataclass
class TwoStoreTiming:
    vector_db_s: float = 0.0
    graph_db_s: float = 0.0


def sync_milvus_to_sqlite(db_path: Path = DEFAULT_DB) -> dict:
    """Export entities and relations from Milvus into a B-tree-indexed SQLite graph store."""
    t0 = time.perf_counter()
    connect()
    ec = Collection(config.ENTITY_COLLECTION)
    rc = Collection(config.RELATION_COLLECTION)
    ec.load()
    rc.load()
    ents = ec.query(expr='entity_id != ""', output_fields=ENTITY_FIELDS, limit=16384)
    rels = rc.query(expr='source_id != ""', output_fields=["source_id", "target_id", "rel_type", "source_doc"], limit=16384)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript("""
            CREATE TABLE entities (
                entity_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                source_doc TEXT NOT NULL
            );
            CREATE TABLE relations (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                rel_type TEXT NOT NULL,
                source_doc TEXT NOT NULL,
                PRIMARY KEY (source_id, target_id, rel_type)
            );
            CREATE INDEX idx_rel_src ON relations(source_id);
            CREATE INDEX idx_rel_tgt ON relations(target_id);
        """)
        conn.executemany(
            "INSERT OR IGNORE INTO entities (entity_id, name, type, source_doc) VALUES (?, ?, ?, ?)",
            [(e["entity_id"], e["name"], e["type"], e["source_doc"]) for e in ents],
        )
        conn.executemany(
            "INSERT OR IGNORE INTO relations (source_id, target_id, rel_type, source_doc) VALUES (?, ?, ?, ?)",
            [(r["source_id"], r["target_id"], r["rel_type"], r["source_doc"]) for r in rels],
        )
        conn.commit()
    finally:
        conn.close()
    elapsed = time.perf_counter() - t0
    return {"entities": len(ents), "relations": len(rels), "sync_s": round(elapsed, 3), "db_bytes": db_path.stat().st_size}


def _sql_expand_one_hop(conn: sqlite3.Connection, frontier: Set[str]) -> List[dict]:
    if not frontier:
        return []
    ids = sorted(frontier)
    ph = ",".join("?" for _ in ids)
    cur = conn.execute(
        f"SELECT source_id, target_id, rel_type, source_doc FROM relations "
        f"WHERE source_id IN ({ph}) OR target_id IN ({ph}) LIMIT ?",
        ids + ids + [config.MAX_CANDIDATES],
    )
    return [{"source_id": s, "target_id": t, "rel_type": ty, "source_doc": d} for s, t, ty, d in cur.fetchall()]


def _sql_fetch_entities(conn: sqlite3.Connection, ids: Set[str]) -> List[dict]:
    if not ids:
        return []
    id_list = sorted(ids)
    ph = ",".join("?" for _ in id_list)
    cur = conn.execute(
        f"SELECT entity_id, name, type, source_doc FROM entities WHERE entity_id IN ({ph})",
        id_list,
    )
    return [{"entity_id": eid, "name": n, "type": ty, "source_doc": d} for eid, n, ty, d in cur.fetchall()]


def expand_two_store(query: str, conn: sqlite3.Connection, hops: int = 2,
                     top_k_seed: int = None, qvec: List[float] = None):
    """Hop 0 from Milvus entity vectors; hops 1..N via SQLite relational edge joins."""
    k_seed = config.TOP_K_SEED if top_k_seed is None else top_k_seed
    result = ExpansionResult()
    timing = TwoStoreTiming()

    entity_coll = Collection(config.ENTITY_COLLECTION)
    t_load = time.perf_counter()
    entity_coll.load()
    timing.vector_db_s += time.perf_counter() - t_load

    if qvec is None:
        t0 = time.perf_counter()
        qvec = embed_text(query, task_type="RETRIEVAL_QUERY")
        result.embed_seconds = time.perf_counter() - t0
    result.query_vec = qvec

    seen_entities: Set[str] = set()
    seen_relations: Set[tuple] = set()

    def add_entities(rows: List[dict], hop: int):
        for h in rows:
            if h["entity_id"] in seen_entities:
                continue
            seen_entities.add(h["entity_id"])
            result.entities.append(CandidateEntity(h["entity_id"], h["name"], h["type"], h["source_doc"], hop))

    def add_relation(r: dict, hop: int) -> bool:
        key = (r["source_id"], r["target_id"], r["rel_type"])
        if key in seen_relations:
            return False
        seen_relations.add(key)
        result.relations.append(CandidateRelation(r["source_id"], r["target_id"], r["rel_type"], r["source_doc"], hop))
        return True

    # Hop 0: vector search in Milvus (entities only, no relation vectors in two-store baseline)
    tv = time.perf_counter()
    seed_rows = _search(entity_coll, qvec, k_seed, ENTITY_FIELDS)
    timing.vector_db_s += time.perf_counter() - tv
    add_entities(seed_rows, 0)

    # Hops 1..N: SQLite relational traversal
    frontier: Set[str] = set(seen_entities)
    for hop in range(1, hops + 1):
        tg = time.perf_counter()
        rel_rows = _sql_expand_one_hop(conn, frontier)
        new_ids: Set[str] = set()
        for r in rel_rows:
            if add_relation(r, hop):
                for ep in (r["source_id"], r["target_id"]):
                    if ep not in seen_entities:
                        new_ids.add(ep)
        if new_ids:
            add_entities(_sql_fetch_entities(conn, new_ids), hop)
        timing.graph_db_s += time.perf_counter() - tg
        if not new_ids:
            break
        frontier = new_ids
        if len(result.entities) >= config.MAX_CANDIDATES:
            break

    result.db_seconds = timing.vector_db_s + timing.graph_db_s
    return result, timing


def evaluate_two_store(questions_path: str, k: int = 5, hops: int = 2,
                       rerank_mode: str = "hop_aware", top_k_seed: int = None,
                       db_path: Path = DEFAULT_DB):
    connect()
    if not db_path.exists():
        sync_info = sync_milvus_to_sqlite(db_path)
        print(f"Synced Milvus -> SQLite ({db_path}): {sync_info}")
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    cache = el.EmbeddingCache()
    embedder = lambda texts: el._embed_all(texts, cache, progress=False)

    conn = sqlite3.connect(str(db_path))
    rows = []
    try:
        # Warm up Milvus entity collection once before timing loop
        Collection(config.ENTITY_COLLECTION).load()
        for q in questions:
            key = cache.key("QUERY::" + q["question"])
            if key not in cache.data:
                cache.add({key: embed_text(q["question"], task_type="RETRIEVAL_QUERY")})
            qvec = cache.data[key]
            exp, timing = expand_two_store(q["question"], conn, hops=hops, top_k_seed=top_k_seed, qvec=qvec)
            pool = pool_keys(exp)
            t1 = time.perf_counter()
            top_items = rerank_items(q["question"], exp, top_n=k, mode=rerank_mode, embedder=embedder)
            rerank_s = time.perf_counter() - t1
            top = {key for _, key in top_items}
            pool_hit, _ = group_score(q.get("gold", []), pool, q=q)
            top_hit, top_rec = group_score(q.get("gold", []), top, q=q)
            _, ans_ok = extractive_answer(q, top_items, exp.name_of)
            rows.append({
                "system": "Two-Store Hybrid (Milvus+SQLite)",
                "qid": q["id"], "qtype": q["type"],
                "pool_hit": pool_hit, "topk_hit": top_hit,
                "topk_group_recall": top_rec, "answer_ok": ans_ok,
                "pool_size": len(pool),
                "vector_db_ms": round(timing.vector_db_s * 1000, 2),
                "graph_db_ms": round(timing.graph_db_s * 1000, 2),
                "db_ms": round(exp.db_seconds * 1000, 2),
                "rerank_s": rerank_s,
            })
    finally:
        conn.close()

    def _mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else 0.0

    qstem = Path(questions_path).stem
    seed_tag = f"_seed{top_k_seed}" if top_k_seed is not None else ""
    tag = f"{qstem}_k{k}_{rerank_mode}{seed_tag}"
    out_json = BENCH / f"two_store_{tag}.json"
    out_json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    # Also save default alias when running standard questions.json
    if qstem == "questions" and top_k_seed is None:
        (BENCH / f"two_store_k{k}_{rerank_mode}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    types = sorted({r["qtype"] for r in rows})
    summary = [
        f"\nTwo-Store Hybrid (Milvus Entities + SQLite Graph), {len(rows)} questions, k={k}, rerank={rerank_mode}\n",
        "| System | Pool hit | Top-k hit | Extractive ans | Milvus ms | SQLite ms | Total DB ms |",
        "|---|---|---|---|---|---|---|",
        f"| Two-Store (Milvus+SQLite) | {_mean(r['pool_hit'] for r in rows):.2f} | "
        f"{_mean(r['topk_hit'] for r in rows):.2f} | {_mean(r['answer_ok'] for r in rows):.2f} | "
        f"{_mean(r['vector_db_ms'] for r in rows):.1f} | {_mean(r['graph_db_ms'] for r in rows):.2f} | "
        f"{_mean(r['db_ms'] for r in rows):.1f} |",
        "\nBy question type (Top-k hit)\n",
        "| " + " | ".join(types) + " |",
        "|" + "---|" * len(types),
        "| " + " | ".join(f"{_mean(r['topk_hit'] for r in rows if r['qtype'] == t):.2f}" for t in types) + " |",
    ]
    md = "\n".join(summary) + "\n"
    (BENCH / f"two_store_{tag}.md").write_text(md, encoding="utf-8")
    print(md)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", action="store_true", help="Re-export Milvus collections into SQLite first")
    ap.add_argument("--questions", default=str(BENCH / "questions.json"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--rerank", choices=["embedding", "hop_aware", "llm"], default="hop_aware")
    ap.add_argument("--top-k-seed", type=int, default=None)
    args = ap.parse_args(argv)

    if args.sync:
        info = sync_milvus_to_sqlite(DEFAULT_DB)
        print(f"Synced Milvus -> {DEFAULT_DB}: {info}")
    evaluate_two_store(
        args.questions, k=args.k, hops=args.hops,
        rerank_mode=args.rerank, top_k_seed=args.top_k_seed,
    )


if __name__ == "__main__":
    main()
