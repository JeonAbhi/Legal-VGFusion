# 15–20 Minute Presentation Script (`Vector_Graph_Fusion_Presentation.pptx`)

**Target Duration:** ~17–18 minutes (plus 2–3 minutes Q&A).

---

## Slide 1 — Title & Snapshot (1.0 min)
> "Good morning/afternoon everyone. My project is **Single-Store Vector–Graph Fusion for Multi-Hop Legal Retrieval**.
>
> Normally, when you build a multi-hop Question Answering system over legal precedents, people deploy *two* databases: a vector database like Milvus for semantic search, and a graph database like Neo4j to follow citation links — or they run an iterative LLM agent that calls a language model at every hop.
>
> In this project, we ask a database systems question: **Can we eliminate the separate graph database and the query-time LLM loop completely, and do the entire multi-hop retrieval inside a single Milvus instance?**
>
> As a quick preview of what we built and measured: running on Milvus v2.6.9 Standalone with 90 U.S. Supreme Court and cited opinions — 222 citations and 4 verified overrulings — our system reaches **1.00 Top-5 Hit Rate (20 out of 20)** in roughly **107 milliseconds** of Milvus database time, with **zero LLM generation calls at query time**."

---

## Slide 2 — The Problem & Setup (1.5 mins)
> "Let's look at why this problem matters in legal AI. Legal questions fall into two broad shapes:
> - First, **1-hop treatment questions**: e.g., *'Was Betts v. Brady ever overruled?'* — answered by a directed edge `Citizens United / Gideon --overturns--> Betts`.
> - Second, **2-hop reasoning chains**: e.g., *'What authorities did the case overruled by Gideon v. Wainwright rely on?'* Here, the system must first find which case *Gideon* overruled (*Betts v. Brady*), and then follow *Betts*'s own citations to older authorities.
>
> On the left card: **why flat chunk RAG struggles.** Supreme Court opinions run 50 to 100+ pages. An overruling holding may be a single sentence buried deep in the opinion. When we built a real Naive Chunk RAG baseline across 359 passages of the 10 landmark opinions, it achieved only **0.35** passage-level hit rate at $k=5$, and **0.00** on 2-hop queries — because top-k cosine similarity over text chunks cannot reliably chain from Opinion A to Opinion B and then to Opinion B's citations.
>
> On the right card: **why dual-DB and agent loops add cost.** Pairing Milvus with Neo4j or a relational store means duplicating data, maintaining cross-store synchronization, and paying network round-trip overhead across stores. Iterative LLM-agent RAG loops add seconds of LLM latency at every hop. Our goal is single-database, zero-LLM-at-query-time multi-hop retrieval."

---

## Slide 3 — Literature & Positioning (1.5 mins)
> "Briefly positioning our work against prior literature:
> - **Vector Graph RAG** (Zilliz's open-source GitHub project, `zilliztech/vector-graph-rag`) introduced the single-store pattern of encoding entities and relations inside Milvus instead of maintaining a separate graph DB.
> - **HippoRAG 2** (Gutiérrez et al., arXiv 2025, *'From RAG to Memory'*) combines knowledge graphs with Personalized PageRank for multi-hop memory.
> - From the DBMS literature, **Pan, Wang, & Li** (*VLDB Journal*, 2024) emphasize hybrid query processing — combining vector similarity with scalar attribute filtering — as a central challenge in Vector DBMSs.
>
> On the legal benchmark side, **LegalBench** (Guha et al., NeurIPS 2023) provides 162 tasks covering single-document legal reasoning such as classification and issue-spotting, rather than citation-graph traversal across cases. So we constructed our multi-hop benchmark directly from **Caselaw Access Project (CAP)** citation graphs paired with Court-verified overruling sentences."

---

## Slide 4 — System Architecture in Milvus (2.0 mins)
> "Here is the core DBMS design. Everything lives in **one Milvus v2.6.9 Standalone container** using two HNSW collections with 768-dimensional cosine-normalized `gemini-embedding-001` vectors (`M=16`, `efConstruction=200`):
>
> 1. **`legal_entities` (90 rows):** stores cases with `entity_id`, `name`, `type`, `source_doc`, and the vector embedding of the case name + citation. We place an `INVERTED` scalar index on `entity_id`.
> 2. **`legal_relations` (226 rows):** stores directed edges as first-class vector rows. Each row has scalar attributes `source_id`, `target_id`, `rel_type`, and `source_doc`, plus the vector embedding of a natural-language triple like *'Gideon v. Wainwright overturns Betts v. Brady'*. We index `source_id` and `target_id` with Milvus `INVERTED` scalar indexes, and `rel_type` with a `BITMAP` index.
>
> Why vectorize relations? Look at a vague query like *'Is Bowers v. Hardwick still good law?'* — the vector for that query aligns semantically with the `overturns` relation vector at Hop 0, even before any graph traversal runs.
>
> At query time, execution happens in **one single pass**:
> - **Hop 0:** One query embedding searches both `legal_entities` and `legal_relations` (`TOP_K_SEED = 5`).
> - **Hops 1 and 2:** For each hop, we issue **one batched scalar-filtered query** on `legal_relations`: `source_id in [frontier] or target_id in [frontier]`, capped at `MAX_CANDIDATES = 50`.
> - **Reranking:** Instead of calling an LLM, we reuse the cached query vector and rank the candidate pool via dot-product cosine similarity — completely deterministic and LLM-free."

---

## Slide 5 — Data Pipeline, Rule Extraction & Entity Resolution (1.5 mins)
> "Let's look at how the graph was built without hitting LLM quota walls:
> - **CAP Snowball (`fetch_cap.py`):** Starting from 10 landmark Supreme Court seeds, a BFS crawler fetched **90 cases and 222 gold `cites` edges** directly from CAP metadata — zero LLM needed for citations. We also tested scaling the crawl to **250 cases and 874 edges**.
> - **Zero-API `RuleExtractor` (`rules_extract.py`):** Because Gemini free-tier daily generation quotas blocked full-corpus LLM extraction, we built a deterministic rule extractor for active and passive overruling holdings (e.g., *'Betts v. Brady should be overruled'*). Crucially, it filters out negations, *'whether'* clauses, party briefs (*'Brief for Appellant...'*), *'plea'* clauses, and unclosed quotation marks so dissenting quotes or party arguments aren't mislabeled as Court holdings. That gave **4 verified `overturns` edges**: *Gideon → Betts*, *Lawrence → Bowers*, and *Citizens United → Austin* and *McConnell* (partial). In our expanded 250-case test, the upgraded rules also captured `affirms` (*Adamson → Twining*, *Wolf → Palko*) and `distinguishes` (*State v. Madison → Boyd*).
> - **3-Tier Entity Resolution:** Resolves mentions first by normalized reporter citation (`372 U.S. 335` → `372us335`, resolving **14/14** landmark mentions), then unique normalized name/first party, then external fallback. All embeddings are stored in `embeddings.jsonl` on disk, cutting warm `run_query.py` latency from 71.8s (with 429 retries) down to **0.58s**."

---

## Slide 6 — Interactive Graph Visualization + Live Demo (3.0 mins)
> "To inspect what Milvus actually stores and retrieves, we built `build_viz.py`, which outputs a self-contained offline HTML visualizer (`graph_viz.html`) — zero internet needed during a demo."
*(Switch briefly to `graph_viz.html` in the browser or point to the two screenshots on Slide 6, plus run `run_query.py` in terminal!)*
> "On the left is the full 90-node, 226-edge graph inside Milvus: 222 grey `cites` edges and 4 pink `overturns` edges.
>
> On the right, if we select the Gideon 2-hop question (*'What authorities did the case overruled by Gideon v. Wainwright rely on?'*) under **S5**, we can drag the hop slider from 0 to 2:
> - At **Hop 0**, the orange ring shows `Gideon --overturns--> Betts` was already retrieved via the relation vector index.
> - At **Hop 2**, the pool expands to 55 entities and 73 relations, lighting up `Betts`'s cited authorities like *State v. Gomez*, *Thomas v. State*, and *O'Neil v. Vermont* in gold.
>
> *(Live terminal command — takes 0.58s:)* Let's run the exact same query live against Milvus with `run_query.py --rerank hop_aware`. In **0.58 seconds** (0.46s Milvus, 0.01s rerank), `Gideon --overturns--> Betts` is #1 and `Betts --cites--> O'Neil v. Vermont` is #4."

---

## Slide 7 — Main Retrieval Results & Hop-Aware Reranking (2.0 mins)
> "Now let's examine our quantitative evaluation across **20 core questions** (4 one-hop wordings + 1 two-hop question per verified pair) and **5 negative control questions**.
>
> We report four retrieval metrics:
> 1. **Pool Hit:** Did the expanded candidate pool contain all required gold evidence groups?
> 2. **Top-k Hit:** Did all required gold groups survive into the final top-$k$ after reranking?
> 3. **Top-k Group Recall:** Fraction of gold groups satisfied (for 2-hop, 0.50 means 1 of 2 groups survived).
> 4. **Extractive Answer Accuracy:** Deterministic, zero-LLM answer correctness.
>
> Look at the bar chart from left to right:
> - **Naive Chunk RAG** (359 chunks) gets **0.45** doc-level hit, **0.35** passage-evidence hit at $k=5$ (**0.00** on 2-hop), and **0.40** at $k=10$.
> - **S1 (Entity-Only)** scores **0.00** by design because it returns entity nodes, not directed relations.
> - **S2 (+ Relation Seeds, 0 Hops)** jumps straight to **0.75** (15/20) — solving 75% of one-hop questions without a single graph traversal hop, though 0/4 on 2-hop.
> - **S3, S4, S5 (1-hop / 2-hop / full)** all reach **1.00 Pool Hit (20/20)**!
>
> However, notice the drop after flat cosine reranking: **0.80** at $k=5$ (4 misses) and **0.90** at $k=10$ (2 misses — both 2-hop!). Why? Because the 2-hop question names *Gideon v. Wainwright* or *Lawrence v. Texas*, flat cosine similarity boosts all 14 of *Gideon*'s own 1-hop `cites` edges into top-5, crowding out *Betts*'s citations.
>
> To fix this without any extra API call, we implemented **`hop_aware` reranking**, which stratifies candidates by treatment target and distinct normalized source-case names. That prevents one anchor hub from monopolizing top-$k$, raising **S3–S5 Top-5 Hit to 1.00 (20/20)** and **Extractive Answer Accuracy to 1.00** — while scoring **1.00 (5/5)** on non-overruled adversarial control questions (like *'Was Gideon overruled?'*), proving zero false positives and strict edge-direction awareness."

---

## Slide 8 — Harder 2-Hop & Two-Store Hybrid Baseline (1.5 mins)
> "Two natural questions came up during our diagnostics:
>
> **First, why did S3 (1-hop) match S4 (2-hop) on the initial 20 questions?**
> When we checked Hop-0 seeds, with `TOP_K_SEED = 5` on a 90-node graph, companion cases like *Betts*, *Bowers*, and *McConnell* were already pulled directly into Hop 0 by vector search, letting 1 hop expand them immediately. When we tighten the seed budget to `--top-k-seed 1` (shown on the left panel), **1-hop (S3) drops to 0.25**, while **2-hop (S4 and S5) maintain 1.00** — confirming genuine 2-hop necessity.
>
> **Second, how does single-store Milvus compare to a traditional Two-Store Hybrid?**
> We built a real two-store baseline (`two_store_hybrid.py`) pairing Milvus (entity vectors only) with a B-tree-indexed SQLite edge database (`relations_graph.db`). Both architectures achieve **1.00 Top-5 Hit** (64.9 ms total DB time for Milvus+SQLite vs. 107 ms for S5). Single-store Milvus matches two-store accuracy while eliminating the second storage engine, schema duplication, and synchronization step — and adds 0-hop relation vector seeding (`S2`), which entity-only vector + SQLite systems lack."

---

## Slide 9 — DBMS Experiments: Scalar Index Crossover & 25k Scaling (1.5 mins)
> "Since this is a DBMS course, we ran three Milvus storage-engine benchmarks in `dbms_bench.py`:
>
> 1. **Small-Table Crossover (226 real edges):** Unindexed scan (`110.31 ms` mean) is slightly faster than `INVERTED + BITMAP` (`119.18 ms`) because fixed index-lookup overhead outweighs sequential scan on a tiny 226-row segment.
> 2. **25,000-Relation Scaling (chart on left):** As soon as the relation collection grows past ~2,500 edges, unindexed `source_id in [...] or target_id in [...]` scans degrade sharply — hitting `34.26 ms` (`89.12 ms` P95) at 5k and `33.45 ms` (`52.29 ms` P95) at 25k. Meanwhile, the **`INVERTED` scalar index keeps 2-hop batched traversal nearly flat at 11.3–14.5 ms** across 100× growth (**2.83× mean / 2.89× P95 speedup at 25k**, and **5.12× P95 at 5k**).
> 3. **HNSW `ef` Sweep (`16..256`):** Recall stays `1.00` across every `ef` setting (`104.5–118.8 ms`), showing HNSW seed search is insensitive to `ef` at this scale."

---

## Slide 10 — Limitations & Conclusion (1.5 mins)
> "Finally, we want to be transparent about four key limitations:
> 1. **Small Verified Benchmark:** 20 core questions from 4 verified overruling pairs (supplemented by 5 controls and 4 hard 2-hop queries).
> 2. **S1 Baseline by Design:** Entity-only search cannot emit relation tuples (mitigated by adding our Naive Chunk RAG and Two-Store Hybrid baselines).
> 3. **Rule-Based Extraction Scope:** Free-tier Gemini daily quotas prevented full-corpus LLM extraction, so treatment edges come from deterministic rules, which miss implicit repudiations without explicit *overrule* verbs (e.g., *Brown v. Board* vs. *Plessy*).
> 4. **Conservative Short-Name Matching:** Entity resolution requires unique corpus party names, trading recall for precision.
>
> **In conclusion:** Encoding legal entities and relations as vectors inside a single Milvus instance — backed by `INVERTED` scalar indexes and hop-aware reranking — delivers **1.00 multi-hop retrieval accuracy** in **~107 ms DB time (0.58s warm end-to-end)** with zero query-time LLM calls and no separate graph database. Thank you — I'm happy to take questions."
