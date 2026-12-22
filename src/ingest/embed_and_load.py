"""End-to-end ingestion: corpus -> extraction -> entity resolution -> embeddings -> Milvus.

    python -m src.ingest.embed_and_load --input data/raw --limit 3     # cheap smoke test
    python -m src.ingest.embed_and_load --input data/raw               # full run

Entity resolution, in priority order, for every extracted CASE entity:
  1. reporter citation matches a corpus case   -> that case's id  (case::<doc_id>)
  2. normalized name matches exactly ONE corpus case -> that case's id
  3. otherwise: an external node (by citation if given, else by normalized name)
Non-case entities (rules, concepts, courts) merge on normalized name + type.

If <input>/_graph.json exists (written by src.corpus.fetch_cap) its nodes become
case entities and its citation edges become `cites` relations directly from CAP
metadata, with no LLM involved. Writes are upserts with deterministic keys, so
re-running is idempotent; extractions are cached per document (see --refresh).
"""
import argparse
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm
from pymilvus import Collection

from src import config
from src.ingest.schema import connect
from src.ingest.resolve import hash32 as _hash, normalize_name, normalize_cite, canonical_id  # noqa: F401
from src.ingest.extract_entities import (extract_from_text, ExtractionResult, Entity, Relation,
                                         EXTRACTION_VERSION)
from src.ingest import extract_entities as ee
from src.ingest.rules_extract import RuleExtractor
from src.embeddings.gemini_client import embed_batch, is_daily_quota

EMBED_CHUNK = 25  # texts per embedding request
# Client-side throttle (texts/minute) so we stay under Gemini's per-minute quota instead of
# bouncing off HTTP 429. Raise it if your quota is higher:  set EMBED_TEXTS_PER_MINUTE=200
EMBED_TEXTS_PER_MINUTE = int(os.getenv("EMBED_TEXTS_PER_MINUTE", "60"))
CACHE_DIR = Path("data/cache/extractions")
EMBED_CACHE = Path("data/cache/embeddings.jsonl")


class EmbeddingCache:
    """Persist every embedding on disk, keyed by (model, dims, text). Re-runs, the full run after a
    smoke test, and crash recovery never pay for the same text twice."""

    def __init__(self, path: Path = None):
        self.path = path or EMBED_CACHE
        self.data: Dict[str, List[float]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.data[rec["k"]] = rec["v"]
                except (ValueError, KeyError):
                    pass  # ignore a torn last line from an interrupted write

    @staticmethod
    def key(text: str) -> str:
        return _hash(config.EMBEDDING_MODEL, str(config.EMBEDDING_DIM), text)

    def add(self, items: Dict[str, List[float]]):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for k, v in items.items():
                fh.write(json.dumps({"k": k, "v": v}) + "\n")
        self.data.update(items)


def _extract_cached(doc_id: str, text: str, refresh: bool) -> ExtractionResult:
    """Cache each document's extraction on disk. The key covers the text AND the
    extraction version, so changing the prompt/chunking invalidates old entries."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{doc_id}.json"
    key = _hash(EXTRACTION_VERSION, text)
    if path.exists() and not refresh:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("text_hash") == key:
            return ExtractionResult(entities=[Entity(**e) for e in d["entities"]],
                                    relations=[Relation(**r) for r in d["relations"]])
    result = extract_from_text(doc_id, text)
    path.write_text(json.dumps({"text_hash": key,
                                "entities": [asdict(e) for e in result.entities],
                                "relations": [asdict(r) for r in result.relations]}), encoding="utf-8")
    return result


def load_corpus_graph(input_dir: str):
    p = Path(input_dir) / "_graph.json"
    if not p.exists():
        return {}, [], {}, {}
    g = json.loads(p.read_text(encoding="utf-8"))
    nodes = {n["doc_id"]: n for n in g.get("nodes", [])}
    cite_index = {normalize_cite(n["cite"]): d for d, n in nodes.items() if n.get("cite")}
    # Match by full name AND by first party ("Betts" -> "Betts v. Brady"), since opinions
    # use short forms. A key matches only if it points to exactly ONE corpus case.
    by_name: Dict[str, set] = {}
    for d, n in nodes.items():
        full = normalize_name(n["name"])
        by_name.setdefault(full, set()).add(d)
        first = full.split(" v ")[0]
        if " v " in full and len(first) >= 4:
            by_name.setdefault(first, set()).add(d)
    name_index = {k: next(iter(v)) for k, v in by_name.items() if len(v) == 1}
    return nodes, g.get("edges", []), cite_index, name_index


def resolve_entity(ent: Entity, cite_index: dict, name_index: dict):
    """-> (canonical_id, how) where how in {'cite','name','external'}."""
    if ent.type == "case":
        d = cite_index.get(normalize_cite(ent.cite)) if ent.cite else None
        if d:
            return f"case::{d}", "cite"
        d = name_index.get(normalize_name(ent.name))
        if d:
            return f"case::{d}", "name"
        if ent.cite:
            return f"case::cite_{normalize_cite(ent.cite)}", "external"
    return canonical_id(ent.name, ent.type), "external"


_embed_next = 0.0


def _pace_embedding(n: int):
    """Global pacing across ALL calls (ingestion and evaluation): at most EMBED_TEXTS_PER_MINUTE texts/min."""
    global _embed_next
    now = time.monotonic()
    wait = max(0.0, _embed_next - now)
    _embed_next = max(now, _embed_next) + n / EMBED_TEXTS_PER_MINUTE * 60
    if wait:
        time.sleep(wait)


def _embed_all(texts: List[str], cache: EmbeddingCache, progress: bool = True) -> List[List[float]]:
    keys = [cache.key(t) for t in texts]
    missing = [(k, t) for k, t in dict(zip(keys, texts)).items() if k not in cache.data]   # unique, uncached
    for i in tqdm(range(0, len(missing), EMBED_CHUNK), disable=not progress or not missing,
                  desc=f"Embedding ({len(texts) - len(missing)} cached)"):
        batch = missing[i:i + EMBED_CHUNK]
        _pace_embedding(len(batch))
        vecs = embed_batch([t for _, t in batch], task_type="RETRIEVAL_DOCUMENT")
        cache.add({k: v for (k, _), v in zip(batch, vecs)})      # saved immediately: a crash loses <= 1 batch
    return [cache.data[k] for k in keys]


def ingest_directory(input_dir: str, refresh: bool = False, limit: int = 0,
                     landmarks: bool = False, max_chunks: int = 0, extractor: str = "llm",
                     prefix: str = "", bench_dir: str = "data/benchmark"):
    connect()
    entity_coll = Collection(f"{prefix}{config.ENTITY_COLLECTION}")
    relation_coll = Collection(f"{prefix}{config.RELATION_COLLECTION}")

    files = sorted(Path(input_dir).glob("*.txt"))
    if landmarks:
        lp = Path(bench_dir) / "landmark_pairs.json"
        if not lp.exists():
            print(f"[!] {lp} not found; run src.corpus.fetch_cap first."); return
        wanted = {d for pr in json.loads(lp.read_text(encoding="utf-8")) for d in (pr["overruling"], pr["overruled"])}
        files = [f for f in files if f.stem in wanted]
        print(f"--landmarks: {'rule-based' if extractor == 'rules' else 'LLM'} extraction on {len(files)} landmark opinions "
              f"(other cases keep their CAP citation edges only)")
    if limit:
        files = files[:limit]
    if max_chunks:
        ee.MAX_CHUNKS_PER_DOC = max_chunks
    if not files:
        print(f"No .txt files found in {input_dir}")
        return

    nodes, gold_edges, cite_index, name_index = load_corpus_graph(input_dir)
    rx = None
    if extractor == "rules":                     # no-API mode: deterministic overruling extraction
        if not nodes:
            print(f"[!] --extractor rules needs {input_dir}/_graph.json (run src.corpus.fetch_cap first)."); return
        rx = RuleExtractor(nodes, name_index)
    entities: Dict[str, dict] = {}     # cid -> {"name","type","docs","cite"}
    relations: Dict[tuple, dict] = {}  # (src,tgt,type) -> {"docs"}
    cache = EmbeddingCache()
    how_count = {"cite": 0, "name": 0, "external_case": 0, "other": 0}
    failed = []

    # Free structure from CAP metadata: every corpus case + every citation edge.
    for d, n in nodes.items():
        entities[f"case::{d}"] = {"name": n["name"], "type": "case", "docs": [d], "cite": n.get("cite", "")}
    for e in gold_edges:
        relations.setdefault((f"case::{e['source']}", f"case::{e['target']}", "cites"), {"docs": [e["source"]]})

    for f in tqdm(files, desc="Extracting"):
        doc_id = f.stem
        try:
            text = f.read_text(encoding="utf-8")
            result = rx.extract(doc_id, text) if rx else _extract_cached(doc_id, text, refresh)
        except Exception as e:  # exhausted retries, bad JSON in every chunk, ...
            print(f"[WARN] {doc_id} failed: {type(e).__name__}: {str(e)[:200]}")
            failed.append(doc_id)
            if is_daily_quota(e):
                print("\n[!] DAILY Gemini quota exhausted: stopping extraction (retrying cannot help today).\n"
                      "    Finished documents are cached. Re-run tomorrow, switch GENERATION_MODEL in src/config.py\n"
                      "    to a model with more quota (see AI Studio -> rate limits), or enable billing.\n")
                break
            continue

        local = {}
        for ent in result.entities:
            cid, how = resolve_entity(ent, cite_index, name_index)
            how_count[how if how != "external" else ("external_case" if ent.type == "case" else "other")] += 1
            local[ent.id] = cid
            rec = entities.setdefault(cid, {"name": ent.name, "type": ent.type, "docs": [], "cite": ent.cite})
            if doc_id not in rec["docs"]:
                rec["docs"].append(doc_id)
        for rel in result.relations:
            s, t = local.get(rel.source), local.get(rel.target)
            if s and t and s != t:
                rec = relations.setdefault((s, t, rel.type), {"docs": []})
                if doc_id not in rec["docs"]:
                    rec["docs"].append(doc_id)

    if rx is not None:
        bpath = Path(bench_dir)
        bpath.mkdir(parents=True, exist_ok=True)
        (bpath / "overrule_evidence.json").write_text(json.dumps(rx.evidence, indent=1), encoding="utf-8")
        (bpath / "treatment_evidence.json").write_text(json.dumps(rx.treatment_evidence, indent=1), encoding="utf-8")
        shown = set()
        print(f"\nRule-based treatment edges found: {len({(e['source'], e['target'], e['rel_type']) for e in rx.treatment_evidence})} "
              f"(overruling evidence: {bpath / 'overrule_evidence.json'}, all treatments: {bpath / 'treatment_evidence.json'}).")
        for e in rx.evidence:
            if (e["source"], e["target"]) not in shown:
                shown.add((e["source"], e["target"]))
                print(f"  {e['source']} --overturns--> {e['target']}\n      \"...{e['snippet']}...\"")
        print()

    if not entities:
        print("Nothing extracted.")
        return

    cids = list(entities)
    texts = [f"{entities[c]['type']}: {entities[c]['name']}" +
             (f", {entities[c]['cite']}" if entities[c]["type"] == "case" and entities[c]["cite"] else "")
             for c in cids]
    entity_coll.upsert([
        [_hash(c) for c in cids], cids,
        [entities[c]["name"][:500] for c in cids],
        [entities[c]["type"][:30] for c in cids],
        [",".join(entities[c]["docs"])[:120] for c in cids],
        _embed_all(texts, cache),
    ])
    entity_coll.flush()

    keys = [k for k in relations if k[0] in entities and k[1] in entities]
    if keys:
        rel_texts = [f"{entities[s]['name']} {ty} {entities[t]['name']}" for (s, t, ty) in keys]
        relation_coll.upsert([
            [_hash(s, t, ty) for (s, t, ty) in keys],
            [k[0] for k in keys], [k[1] for k in keys], [k[2] for k in keys],
            [",".join(relations[k]["docs"])[:120] for k in keys],
            _embed_all(rel_texts, cache),
        ])
        relation_coll.flush()

    cases = how_count["cite"] + how_count["name"] + how_count["external_case"]
    matched = how_count["cite"] + how_count["name"]
    print(f"Entities: {len(cids)} ({len(nodes)} corpus cases).")
    print(f"Case mentions in extractor output: {cases}; matched to corpus cases: {matched} "
          f"({how_count['cite']} by citation, {how_count['name']} by name); "
          f"unmatched/external: {how_count['external_case']}. Other entities (rules, courts, concepts): {how_count['other']}.")
    types = Counter(k[2] for k in keys)
    print(f"Relations: {len(keys)} unique ({len(gold_edges)} citation edges from CAP metadata). "
          f"By type: " + ", ".join(f"{t}={n}" for t, n in sorted(types.items())))
    if failed:
        print(f"\n[!] {len(failed)} document(s) failed and are NOT fully indexed: {failed}\n"
              f"    Re-run the same command; finished documents are cached, so only these retry.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Directory of .txt files (+ optional _graph.json)")
    ap.add_argument("--refresh", action="store_true", help="Ignore the extraction cache")
    ap.add_argument("--limit", type=int, default=0, help="Only process the first N files (smoke test)")
    ap.add_argument("--landmarks", action="store_true",
                    help="LLM-extract only the landmark opinions listed in data/benchmark/landmark_pairs.json")
    ap.add_argument("--max-chunks", type=int, default=0, help="Max chunks sent to the LLM per opinion (default 6)")
    ap.add_argument("--extractor", choices=["llm", "rules"], default="llm",
                    help="rules = deterministic treatment extractor, no Gemini generation calls")
    ap.add_argument("--prefix", default="", help="Optional Milvus collection prefix (e.g. exp_)")
    ap.add_argument("--bench-dir", default="data/benchmark", help="Directory for evidence/benchmark files")
    args = ap.parse_args()
    ingest_directory(args.input, refresh=args.refresh, limit=args.limit,
                     landmarks=args.landmarks, max_chunks=args.max_chunks, extractor=args.extractor,
                     prefix=args.prefix, bench_dir=args.bench_dir)
