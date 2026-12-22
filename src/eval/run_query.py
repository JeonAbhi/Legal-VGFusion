"""End-to-end manual test:

    python -m src.eval.run_query --query "Was Case B's precedent ever overturned?"
    python -m src.eval.run_query --query "..." --rerank hop_aware
    python -m src.eval.run_query --query "..." --no-cache        # measure cold API latency

Prints the expansion stats, reranked results, and a timing breakdown. Uses the on-disk
EmbeddingCache + client rate pacer by default so live demos avoid Gemini HTTP 429 bursts.
"""
import argparse
import time

from src.embeddings.gemini_client import embed_text
from src.ingest import embed_and_load as el
from src.ingest.schema import connect
from src.retrieval.subgraph_expansion import expand
from src.retrieval.rerank import rerank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--rerank", choices=["embedding", "hop_aware", "llm"], default="embedding")
    parser.add_argument("--no-cache", action="store_true", help="Bypass on-disk EmbeddingCache")
    args = parser.parse_args()

    connect()
    cache = None if args.no_cache else el.EmbeddingCache()
    qvec = None
    embed_s = 0.0
    if cache is not None:
        key = cache.key("QUERY::" + args.query)
        if key not in cache.data:
            t_emb = time.perf_counter()
            cache.add({key: embed_text(args.query, task_type="RETRIEVAL_QUERY")})
            embed_s = time.perf_counter() - t_emb
        qvec = cache.data[key]

    t0 = time.perf_counter()
    expansion = expand(args.query, qvec=qvec)
    expand_time = time.perf_counter() - t0 + embed_s
    total_embed_s = expansion.embed_seconds + embed_s

    print(f"\n=== Expansion ({expand_time:.2f}s) ===")
    print(f"Entities found: {len(expansion.entities)}")
    print(f"Relations found: {len(expansion.relations)}")
    print(f"  of which query embedding (API): {total_embed_s:.2f}s | "
          f"Milvus calls: {expansion.db_seconds:.2f}s")

    embedder = None if cache is None else (lambda texts: el._embed_all(texts, cache, progress=False))
    t1 = time.perf_counter()
    top_results = rerank(args.query, expansion, mode=args.rerank, embedder=embedder)
    rerank_time = time.perf_counter() - t1

    print(f"\n=== Top results, {args.rerank} rerank ({rerank_time:.2f}s) ===")
    for i, r in enumerate(top_results, 1):
        print(f"{i}. {r}")

    print(f"\nTotal latency: {expand_time + rerank_time:.2f}s "
          f"(expansion {expand_time:.2f}s + rerank {rerank_time:.2f}s)")


if __name__ == "__main__":
    main()
