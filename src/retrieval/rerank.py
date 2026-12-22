"""Rerank the candidate pool from subgraph_expansion against the query.

Three modes (ablations):
  embedding (default): cosine similarity between the query vector and each candidate
      sentence's vector; no generative LLM call.
  hop_aware: cosine similarity with structural round-robin across relation types and
      source nodes so high-degree anchor cases cannot crowd out multi-hop evidence.
  llm: ask a Gemini model to order the candidates (slower, nondeterministic).

rerank_items() returns (text, key) pairs so the evaluation can check results by id:
  key = ("rel", source_id, target_id, rel_type)  or  ("ent", entity_id)
rerank() keeps the old interface and returns just the text lines.
"""
import json
import re
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src import config
from src.embeddings.gemini_client import generate, embed_text, embed_batch
from src.retrieval.subgraph_expansion import ExpansionResult

EMBED_CHUNK = 50

RERANK_SYSTEM_PROMPT = """You are ranking candidate legal facts by how
useful they are for answering a question. Given the question and a numbered
list of candidate facts (entities and relations), return ONLY a JSON array
of the candidate numbers, most useful first, keeping at most the top N.
No commentary, no markdown fences."""

Item = Tuple[str, tuple]


def _candidates(expansion: ExpansionResult) -> List[Item]:
    items, seen = [], set()

    def add(line: str, key: tuple):
        if line not in seen:
            seen.add(line)
            items.append((line, key))

    for r in expansion.relations:
        add(f"[relation] {expansion.name_of(r.source_id)} --{r.rel_type}--> {expansion.name_of(r.target_id)}",
            ("rel", r.source_id, r.target_id, r.rel_type))
    for e in expansion.entities:
        add(f"[entity] {e.name} ({e.type}), from {e.source_doc}", ("ent", e.entity_id))
    return items


def _format_candidates(expansion: ExpansionResult) -> List[str]:
    return [t for t, _ in _candidates(expansion)]


def _default_embedder(texts: List[str]) -> List[List[float]]:
    out: List[List[float]] = []
    for i in range(0, len(texts), EMBED_CHUNK):
        out.extend(embed_batch(texts[i:i + EMBED_CHUNK], task_type="RETRIEVAL_DOCUMENT"))
    return out


def _rerank_embedding(query: str, items: List[Item], top_n: int, qvec=None,
                      embedder: Optional[Callable] = None) -> List[Item]:
    q = np.array(qvec if qvec else embed_text(query, task_type="RETRIEVAL_QUERY"))
    vecs = (embedder or _default_embedder)([t for t, _ in items])
    scores = np.array(vecs) @ q          # vectors are L2-normalized, so dot product = cosine
    return [items[i] for i in np.argsort(-scores)[:top_n]]


def _stratum_of(key: tuple, expansion: ExpansionResult) -> Tuple[int, str]:
    """Group items into structural strata so one anchor node's citations cannot crowd out 2-hop edges.
    Priority tier: 0 = treatment relations (per target), 1 = citations (per source case name), 2 = entities."""
    if key[0] == "rel":
        if key[3] != "cites":
            return (0, f"treat::{key[3]}::{key[2]}")
        return (1, f"cites::{expansion.name_of(key[1]).lower()}")
    return (2, "ent")


def _rerank_hop_aware(query: str, items: List[Item], top_n: int, expansion: ExpansionResult,
                      qvec=None, embedder: Optional[Callable] = None) -> List[Item]:
    q = np.array(qvec if qvec else embed_text(query, task_type="RETRIEVAL_QUERY"))
    vecs = (embedder or _default_embedder)([t for t, _ in items])
    scores = np.array(vecs) @ q
    buckets: Dict[Tuple[int, str], List[Tuple[float, Item]]] = defaultdict(list)
    for sc, it in zip(scores, items):
        buckets[_stratum_of(it[1], expansion)].append((float(sc), it))
    for b in buckets.values():
        b.sort(key=lambda x: -x[0])

    treat_keys = sorted((st for st in buckets if st[0] == 0), key=lambda st: -buckets[st][0][0])
    cites_keys = sorted((st for st in buckets if st[0] == 1), key=lambda st: -buckets[st][0][0])
    out: List[Item] = []
    # Pass 1: take top treatment targets (up to half of top_n) + one citation per distinct source case
    for st in treat_keys[:max(2, top_n // 2)]:
        if len(out) >= top_n:
            return out
        out.append(buckets[st].pop(0)[1])
    for st in cites_keys:
        if len(out) >= top_n:
            return out
        out.append(buckets[st].pop(0)[1])
    # Fill remaining slots globally by cosine score across all leftovers
    leftovers = sorted((pair for b in buckets.values() for pair in b), key=lambda x: -x[0])
    for _, it in leftovers:
        if len(out) >= top_n:
            break
        out.append(it)
    return out


def _rerank_llm(query: str, items: List[Item], top_n: int) -> List[Item]:
    numbered = "\n".join(f"{i+1}. {t}" for i, (t, _) in enumerate(items))
    prompt = f"Question: {query}\n\nCandidates:\n{numbered}\n\nReturn top {top_n} numbers as JSON array."
    raw = generate(prompt, system_instruction=RERANK_SYSTEM_PROMPT)
    cleaned = re.sub(r"^```(json)?|```$", "", raw.strip()).strip()
    try:
        return [items[i - 1] for i in json.loads(cleaned) if 1 <= i <= len(items)][:top_n]
    except (ValueError, IndexError, TypeError):
        return items[:top_n]             # malformed LLM output: fall back to pool order


def rerank_items(query: str, expansion: ExpansionResult, top_n: int = None, mode: str = "embedding",
                 embedder: Optional[Callable] = None) -> List[Item]:
    top_n = top_n or config.RERANK_TOP_N
    items = _candidates(expansion)
    if not items:
        return []
    if mode == "llm":
        return _rerank_llm(query, items, top_n)
    if mode == "embedding":
        return _rerank_embedding(query, items, top_n, qvec=expansion.query_vec, embedder=embedder)
    if mode == "hop_aware":
        return _rerank_hop_aware(query, items, top_n, expansion, qvec=expansion.query_vec, embedder=embedder)
    raise ValueError(f"unknown rerank mode: {mode!r} (use 'embedding', 'hop_aware', or 'llm')")


def rerank(query: str, expansion: ExpansionResult, top_n: int = None, mode: str = "embedding",
           embedder: Optional[Callable] = None) -> List[str]:
    return [t for t, _ in rerank_items(query, expansion, top_n=top_n, mode=mode, embedder=embedder)]
