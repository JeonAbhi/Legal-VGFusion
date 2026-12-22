"""Real external baseline: Naive Chunk RAG (no entities, no relations, no graph expansion).

Chunks the landmark court opinions into ~3000-character passages, embeds them into a
separate Milvus collection (`legal_chunks`), and retrieves top-k passages by cosine
similarity. Evaluated against the same benchmark questions under two fair criteria:
  - doc_hit:     top-k chunks cover the required source/target opinion(s)
  - passage_hit: a retrieved chunk from the overruling opinion actually contains both
                 the overruled case mention and an overruling/overturning term (and for
                 2-hop, another chunk from the overruled opinion mentions a cited authority)

Usage:
    python -m src.baselines.naive_rag --ingest --k 5
    python -m src.baselines.naive_rag --k 10
"""
import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List

from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, utility

from src import config
from src.embeddings.gemini_client import embed_text
from src.ingest import embed_and_load as el
from src.ingest.extract_entities import split_chunks
from src.ingest.resolve import hash32, normalize_name
from src.ingest.rules_extract import cite_regex
from src.ingest.schema import connect, get_or_create_collection

CHUNK_COLLECTION = "legal_chunks"
CHUNK_SIZE = 3000
CHUNK_OVERLAP = 300
OVERRULE_RE = re.compile(r"\b(overrul\w*|overturn\w*|repudiat\w*)\b", re.I)
BENCH = Path("data/benchmark")


def chunk_schema() -> CollectionSchema:
    fields = [
        FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="case_name", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="chunk_idx", dtype=DataType.INT64),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=4096),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=config.EMBEDDING_DIM),
    ]
    return CollectionSchema(fields, description="Naive chunk-RAG baseline passages")


def _safe_varchar(s: str, max_bytes: int = 3900) -> str:
    b = s.encode("utf-8")
    return b[:max_bytes].decode("utf-8", errors="ignore")


def load_landmark_docs(input_dir: str = "data/raw", all_docs: bool = False) -> List[Path]:
    files = sorted(Path(input_dir).glob("*.txt"))
    if all_docs:
        return files
    lp = BENCH / "landmark_pairs.json"
    if not lp.exists():
        return files
    wanted = {d for p in json.loads(lp.read_text(encoding="utf-8")) for d in (p["overruling"], p["overruled"])}
    return [f for f in files if f.stem in wanted]


def ingest_chunks(input_dir: str = "data/raw", reset: bool = False, all_docs: bool = False) -> int:
    connect()
    if reset and utility.has_collection(CHUNK_COLLECTION):
        utility.drop_collection(CHUNK_COLLECTION)
        print(f"Dropped existing collection: {CHUNK_COLLECTION}")
    coll = get_or_create_collection(CHUNK_COLLECTION, chunk_schema())
    coll.load()

    nodes, _, _, _ = el.load_corpus_graph(input_dir)
    files = load_landmark_docs(input_dir, all_docs=all_docs)
    pks, doc_ids, names, idxs, texts = [], [], [], [], []
    for f in files:
        doc_id = f.stem
        text = f.read_text(encoding="utf-8")
        case_name = nodes.get(doc_id, {}).get("name") or text.split("\n", 1)[0].strip()
        for ci, chunk in enumerate(split_chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)):
            chunk = _safe_varchar(chunk)
            pks.append(hash32("chunk", doc_id, str(ci)))
            doc_ids.append(doc_id)
            names.append(case_name[:500])
            idxs.append(ci)
            texts.append(chunk)

    cache = el.EmbeddingCache()
    embed_texts = [f"{n}: {t}" for n, t in zip(names, texts)]
    vecs = el._embed_all(embed_texts, cache)
    batch_sz = 200
    for i in range(0, len(pks), batch_sz):
        coll.upsert([
            pks[i:i + batch_sz], doc_ids[i:i + batch_sz], names[i:i + batch_sz],
            idxs[i:i + batch_sz], texts[i:i + batch_sz], vecs[i:i + batch_sz],
        ])
    coll.flush()
    coll.load()
    print(f"Indexed {len(pks)} chunks from {len(files)} opinion(s) into '{CHUNK_COLLECTION}'.")
    return len(pks)


def _mentions_case(text: str, node: dict) -> bool:
    name = node.get("name", "")
    short = name.split(" v. ")[0].strip()
    if short and len(short) >= 4 and re.search(rf"\b{re.escape(short)}\b", text):
        return True
    rx = cite_regex(node.get("cite", ""))
    return bool(rx and re.search(rx, text, re.I))


def score_chunks(q: dict, hits: List[dict], nodes: Dict[str, dict]):
    """Score top-k chunks under document-level and strict evidence-passage criteria."""
    qtype = q.get("type")
    if qtype == "control":
        target = q["target_id"].replace("case::", "")
        tnode = nodes.get(target, {"name": target})
        false_pos = any(
            h["doc_id"] != target and _mentions_case(h["text"], tnode) and OVERRULE_RE.search(h["text"])
            for h in hits
        )
        return (not false_pos), (not false_pos)

    gold = q.get("gold", [])
    ov = gold[0][0]  # ["rel", "case::<src>", "case::<tgt>", "overturns"]
    src_id, tgt_id = ov[1].replace("case::", ""), ov[2].replace("case::", "")
    tgt_node = nodes.get(tgt_id, {"name": tgt_id})

    src_hits = [h for h in hits if h["doc_id"] == src_id]
    doc_ov = bool(src_hits)
    pass_ov = any(_mentions_case(h["text"], tgt_node) and OVERRULE_RE.search(h["text"]) for h in src_hits)

    if qtype in ("2hop", "hard2hop") and len(gold) >= 2:
        cited_nodes = [nodes[g[2].replace("case::", "")] for g in gold[1] if g[2].replace("case::", "") in nodes]
        tgt_hits = [h for h in hits if h["doc_id"] == tgt_id]
        doc_cites = bool(tgt_hits)
        pass_cites = any(_mentions_case(h["text"], cn) for h in tgt_hits for cn in cited_nodes)
        return (doc_ov and doc_cites), (pass_ov and pass_cites)

    return doc_ov, pass_ov


def evaluate_naive_rag(questions_path: str, k: int = 5, input_dir: str = "data/raw"):
    connect()
    if not utility.has_collection(CHUNK_COLLECTION):
        raise SystemExit(f"Collection '{CHUNK_COLLECTION}' not found. Run with --ingest first.")
    coll = Collection(CHUNK_COLLECTION)
    coll.load()
    nodes, _, _, _ = el.load_corpus_graph(input_dir)
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    cache = el.EmbeddingCache()

    rows = []
    for q in questions:
        key = cache.key("QUERY::" + q["question"])
        if key not in cache.data:
            cache.add({key: embed_text(q["question"], task_type="RETRIEVAL_QUERY")})
        qvec = cache.data[key]
        t0 = time.perf_counter()
        res = coll.search(
            data=[qvec], anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"ef": 64}},
            limit=k, output_fields=["doc_id", "case_name", "chunk_idx", "text"],
        )
        db_s = time.perf_counter() - t0
        hits = [h.entity.fields for h in res[0]] if res else []
        doc_hit, pass_hit = score_chunks(q, hits, nodes)
        rows.append({
            "qid": q["id"], "qtype": q["type"],
            "doc_hit": doc_hit, "passage_hit": pass_hit,
            "milvus_s": db_s,
            "top_docs": [f"{h['doc_id']}#{h['chunk_idx']}" for h in hits],
        })

    def _mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else 0.0

    types = sorted({r["qtype"] for r in rows})
    summary = [
        f"\nNaive Chunk RAG ({CHUNK_COLLECTION}), {len(rows)} questions, k = {k}\n",
        "| Metric | Overall | " + " | ".join(types) + " | Milvus ms/query |",
        "|---|---|" + "---|" * len(types) + "---|",
        "| Doc-level hit | " + f"{_mean(r['doc_hit'] for r in rows):.2f} | " +
        " | ".join(f"{_mean(r['doc_hit'] for r in rows if r['qtype'] == t):.2f}" for t in types) +
        f" | {1000 * _mean(r['milvus_s'] for r in rows):.0f} |",
        "| Passage-evidence hit | " + f"{_mean(r['passage_hit'] for r in rows):.2f} | " +
        " | ".join(f"{_mean(r['passage_hit'] for r in rows if r['qtype'] == t):.2f}" for t in types) +
        f" | {1000 * _mean(r['milvus_s'] for r in rows):.0f} |",
    ]
    out_md = "\n".join(summary)
    tag = f"{Path(questions_path).stem}_k{k}"
    (BENCH / f"naive_rag_{tag}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    (BENCH / f"naive_rag_{tag}.md").write_text(out_md + "\n", encoding="utf-8")
    print(out_md)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest", action="store_true", help="Chunk & embed opinions into Milvus")
    ap.add_argument("--reset", action="store_true", help="Drop existing legal_chunks collection before ingest")
    ap.add_argument("--all-docs", action="store_true", help="Chunk all corpus docs instead of landmarks only")
    ap.add_argument("--input", default="data/raw")
    ap.add_argument("--questions", default=str(BENCH / "questions.json"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args(argv)

    if args.ingest:
        ingest_chunks(args.input, reset=args.reset, all_docs=args.all_docs)
    if not args.skip_eval:
        evaluate_naive_rag(args.questions, k=args.k, input_dir=args.input)


if __name__ == "__main__":
    main()
