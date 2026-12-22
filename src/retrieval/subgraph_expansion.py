"""THE CORE CONTRIBUTION of the project: single-pass multi-hop expansion.

Standard multi-hop RAG is iterative: N sequential LLM calls for N hops.
We do this instead:
    1. Vector-search the query against the ENTITY collection  -> seed entities.
    2. Vector-search the query against the RELATION collection -> seed relations
       (relations are first-class vectors, so "overturned" in a query can match
       an "overturns" relation directly, even if no entity name matches).
    3. Per hop, ONE batched scalar-filter query on the relation collection
       (`source_id in [...] or target_id in [...]`) expands the whole frontier.
    4. Repeat for config.EXPANSION_HOPS; return the deduplicated candidate pool.

No LLM calls happen during expansion -- only the query embedding.
"""
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set

from pymilvus import Collection

from src import config
from src.embeddings.gemini_client import embed_text


@dataclass
class CandidateEntity:
    entity_id: str
    name: str
    type: str
    source_doc: str
    hop: int


@dataclass
class CandidateRelation:
    source_id: str
    target_id: str
    rel_type: str
    source_doc: str
    hop: int


@dataclass
class ExpansionResult:
    entities: List[CandidateEntity] = field(default_factory=list)
    relations: List[CandidateRelation] = field(default_factory=list)
    query_vec: List[float] = field(default_factory=list)  # reused by the reranker
    embed_seconds: float = 0.0   # time in the embedding API (network)
    db_seconds: float = 0.0      # time in Milvus calls

    def name_of(self, entity_id: str) -> str:
        for e in self.entities:
            if e.entity_id == entity_id:
                return e.name
        return entity_id.split("::")[-1].replace("_", " ")


ENTITY_FIELDS = ["entity_id", "name", "type", "source_doc"]
RELATION_FIELDS = ["source_id", "target_id", "rel_type", "source_doc"]
SEARCH_PARAMS = {"metric_type": "COSINE", "params": {"ef": 64}}


def _search(coll: Collection, vec: List[float], top_k: int, fields: List[str]) -> List[dict]:
    results = coll.search(data=[vec], anns_field="embedding", param=SEARCH_PARAMS,
                          limit=top_k, output_fields=fields)
    return [hit.entity.fields for hit in results[0]] if results else []


def _in_list(ids: Iterable[str]) -> str:
    return ", ".join(f'"{i}"' for i in ids)


def _expand_one_hop(frontier_ids: Set[str], relation_coll: Collection) -> List[dict]:
    """One batched query: every relation touching any entity in the frontier."""
    if not frontier_ids:
        return []
    lst = _in_list(frontier_ids)
    return relation_coll.query(
        expr=f"source_id in [{lst}] or target_id in [{lst}]",
        output_fields=RELATION_FIELDS,
        limit=config.MAX_CANDIDATES,
    )


def _fetch_entities(ids: Set[str], entity_coll: Collection) -> List[dict]:
    if not ids:
        return []
    return entity_coll.query(expr=f"entity_id in [{_in_list(ids)}]", output_fields=ENTITY_FIELDS)


def expand(query: str, hops: int = None, use_relation_seeds: bool = True, qvec: List[float] = None,
           top_k_seed: int = None) -> ExpansionResult:
    """hops / use_relation_seeds / qvec / top_k_seed exist for the evaluation (ablations, one embedding per question)."""
    hops = config.EXPANSION_HOPS if hops is None else hops
    k_seed = config.TOP_K_SEED if top_k_seed is None else top_k_seed
    result = ExpansionResult()

    def timed_db(fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        result.db_seconds += time.perf_counter() - t0
        return out

    entity_coll = Collection(config.ENTITY_COLLECTION)
    relation_coll = Collection(config.RELATION_COLLECTION)
    timed_db(entity_coll.load)
    timed_db(relation_coll.load)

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
            result.entities.append(CandidateEntity(
                h["entity_id"], h["name"], h["type"], h["source_doc"], hop))

    def add_relation(r: dict, hop: int) -> bool:
        key = (r["source_id"], r["target_id"], r["rel_type"])
        if key in seen_relations:
            return False
        seen_relations.add(key)
        result.relations.append(CandidateRelation(
            r["source_id"], r["target_id"], r["rel_type"], r["source_doc"], hop))
        return True

    # ---- hop 0: seed entities + seed relations (both by vector similarity) ----
    add_entities(timed_db(_search, entity_coll, qvec, k_seed, ENTITY_FIELDS), 0)
    endpoints: Set[str] = set()
    for r in (timed_db(_search, relation_coll, qvec, k_seed, RELATION_FIELDS) if use_relation_seeds else []):
        if add_relation(r, 0):
            endpoints.update((r["source_id"], r["target_id"]))
    add_entities(timed_db(_fetch_entities, endpoints - seen_entities, entity_coll), 0)

    # ---- hops 1..N: one batched relation query per hop ----
    frontier: Set[str] = set(seen_entities)
    for hop in range(1, hops + 1):
        new_ids: Set[str] = set()
        for r in timed_db(_expand_one_hop, frontier, relation_coll):
            if add_relation(r, hop):
                for ep in (r["source_id"], r["target_id"]):
                    if ep not in seen_entities:
                        new_ids.add(ep)
        if not new_ids:
            break
        add_entities(timed_db(_fetch_entities, new_ids, entity_coll), hop)
        frontier = new_ids
        if len(result.entities) >= config.MAX_CANDIDATES:
            break

    return result
