# Results, Ablations, and Limitations

*(Synced with the `09-12-2026` full end-to-end live Milvus run.)*

## 1. Corpus & Knowledge Graph Summary

- **Database Engine:** Milvus v2.6.9 Standalone (Docker, embedded etcd, local storage), dual collections (`legal_entities`, `legal_relations`) with HNSW (`M=16`, `efConstruction=200`, `COSINE`, 768-dim `gemini-embedding-001`) plus `INVERTED` scalar indexes on `entity_id`, `source_id`, `target_id` and `BITMAP` on `rel_type`.
- **Core Benchmark Corpus (`data/raw`):** 90 U.S. Supreme Court and lower-court opinions fetched via Caselaw Access Project (CAP) snowball traversal (`data/raw/_graph.json`), yielding **222 `cites` edges** and **4 verified `overturns` edges** (`data/benchmark/gold_pairs.json`):
  1. *Gideon v. Wainwright* (372 U.S. 335) $\rightarrow$ *Betts v. Brady* (316 U.S. 455)
  2. *Lawrence v. Texas* (539 U.S. 558) $\rightarrow$ *Bowers v. Hardwick* (478 U.S. 186)
  3. *Citizens United v. FEC* (558 U.S. 310) $\rightarrow$ *Austin v. Michigan Chamber of Commerce* (494 U.S. 652)
  4. *Citizens United v. FEC* (558 U.S. 310) $\rightarrow$ *McConnell v. FEC* (540 U.S. 93) *(partial overruling)*
- **Expanded CAP Corpus + Multi-Type Rule Extraction (`data/raw_expanded`):** 250 CAP cases and **874 citation edges** (`data/raw_expanded/_graph.json`). Running the expanded zero-API `RuleExtractor` (`src/ingest/rules_extract.py`) across all 250 opinions extracts **9 candidate treatment edges across 3 types** (`6` `overturns`, `2` `affirms` including *Adamson v. California* $\rightarrow$ *Twining v. New Jersey* and *Wolf v. Colorado* $\rightarrow$ *Palko v. Connecticut*, and `1` `distinguishes` *State v. Madison* $\rightarrow$ *Boyd v. United States*), saved in `data/benchmark_expanded/treatment_evidence.json`.

---

## 2. Main Ablation Evaluation (20 Questions, Warm Embedding Cache)

### 2.1 Flat Embedding Reranker: $k = 5$ vs. $k = 10$

**$k = 5$, `embedding` rerank (`data/benchmark/eval_questions_k5_embedding.md`):**

| System | Pool hit | Top-5 hit | Top-5 group recall | Extractive ans | Milvus ms/query | Rerank s/query |
|---|---:|---:|---:|---:|---:|---:|
| S1 entity-only (naive single-hop) | 0.00 | 0.00 | 0.00 | 0.00 | 78 | 0.00 |
| S2 + relation seeds, no expansion | 0.75 | 0.75 | 0.85 | 0.75 | 91 | 0.00 |
| S3 1-hop expansion | 1.00 | 0.80 | 0.88 | 0.80 | 82 | 0.00 |
| S4 2-hop expansion | 1.00 | 0.80 | 0.88 | 0.80 | 93 | 0.01 |
| S5 full: 2-hop + relation seeds | 1.00 | 0.80 | 0.88 | 0.80 | 108 | 0.01 |

- **Top-5 hit by type (S5):** `direct` = 1.00, `which` = 1.00, `short` = 1.00, `vague` = 0.75, `2hop` = 0.25.
- **S5 misses in top-5 (4):** `us_372_0335-01__us_316_0455-01__vague`, `us_372_0335-01__us_316_0455-01__2hop`, `us_539_0558-01__us_478_0186-01__2hop`, `us_558_0310-01__us_540_0093-01__2hop`.

**$k = 10$, `embedding` rerank (`data/benchmark/eval_questions_k10_embedding.md`):**

| System | Pool hit | Top-10 hit | Top-10 group recall | Extractive ans | Milvus ms/query | Rerank s/query |
|---|---:|---:|---:|---:|---:|---:|
| S1 entity-only (naive single-hop) | 0.00 | 0.00 | 0.00 | 0.00 | 82 | 0.00 |
| S2 + relation seeds, no expansion | 0.75 | 0.75 | 0.85 | 0.75 | 100 | 0.00 |
| S3 1-hop expansion | 1.00 | 0.90 | 0.95 | 0.90 | 93 | 0.01 |
| S4 2-hop expansion | 1.00 | 0.90 | 0.95 | 0.90 | 108 | 0.01 |
| S5 full: 2-hop + relation seeds | 1.00 | 0.90 | 0.95 | 0.90 | 119 | 0.01 |

- **Top-10 hit by type (S5):** `direct` = 1.00, `which` = 1.00, `short` = 1.00, `vague` = 1.00, `2hop` = 0.50.
- **S5 misses in top-10 (2):** `us_372_0335-01__us_316_0455-01__2hop`, `us_539_0558-01__us_478_0186-01__2hop`.

### 2.2 Hop-Aware Reranker ($k = 5$, `data/benchmark/eval_questions_k5_hop_aware.md`)

Because `2hop` queries name the overruling case (e.g., *Gideon v. Wainwright*), flat cosine similarity boosts all `Gideon --cites--> ...` edges into the top-5 and top-10 slots, crowding out the overruled case's citations (`Betts --cites--> ...`). Stratifying candidates across treatment targets and distinct normalized source-case buckets eliminates this crowding with zero extra API calls:

| System | Pool hit | Top-5 hit | Top-5 group recall | Extractive ans | Milvus ms/query | Rerank s/query |
|---|---:|---:|---:|---:|---:|---:|
| S1 entity-only (naive single-hop) | 0.00 | 0.00 | 0.00 | 0.00 | 77 | 0.00 |
| S2 + relation seeds, no expansion | 0.75 | 0.75 | 0.85 | 0.75 | 93 | 0.00 |
| S3 1-hop expansion | 1.00 | **1.00** | **1.00** | **1.00** | 84 | 0.00 |
| S4 2-hop expansion | 1.00 | **1.00** | **1.00** | **1.00** | 95 | 0.01 |
| S5 full: 2-hop + relation seeds | 1.00 | **1.00** | **1.00** | **1.00** | 107 | 0.01 |

- **S5 misses in top-5:** **0 / 20** (1.00 across all five question types).

---

## 3. External Baselines: Naive Chunk RAG & Two-Store Hybrid

### 3.1 Naive Chunk RAG (`legal_chunks`, 359 Chunks, `src/baselines/naive_rag.py`)

| Baseline & $k$ | Overall | `2hop` | `direct` | `short` | `vague` | `which` | Milvus ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Chunk RAG ($k=5$, Doc-level hit) | 0.45 | 0.25 | 0.25 | 1.00 | 0.25 | 0.50 | 10 |
| Naive Chunk RAG ($k=5$, Passage-evidence hit) | 0.35 | 0.00 | 0.25 | 1.00 | 0.25 | 0.25 | 10 |
| Naive Chunk RAG ($k=10$, Doc-level hit) | 0.45 | 0.25 | 0.25 | 1.00 | 0.25 | 0.50 | 7 |
| Naive Chunk RAG ($k=10$, Passage-evidence hit) | 0.40 | 0.25 | 0.25 | 1.00 | 0.25 | 0.25 | 7 |

### 3.2 Two-Store Hybrid Baseline (`Milvus Entities + SQLite Graph`, `src/baselines/two_store_hybrid.py`)
Synced `90` entities and `226` relations into `data/benchmark/relations_graph.db` (`86,016` bytes, `0.448s` sync time) with B-tree indexes (`idx_rel_src`, `idx_rel_tgt`):

| Architecture (`k=5`, `hop_aware`) | Pool hit | Top-5 hit | Extractive ans | Vector DB ms | Graph DB ms | Total DB ms | Stores |
|---|---:|---:|---:|---:|---:|---:|---|
| Two-Store Hybrid (20 questions) | 1.00 | 1.00 | 1.00 | 62.2 | 2.70 | 64.9 | **2** (Milvus + SQLite) |
| Two-Store Hybrid (Hard 2-hop, `seed=1`) | 1.00 | 1.00 | 1.00 | 67.7 | 3.46 | 71.1 | **2** (Milvus + SQLite) |
| Single-Store S5 (20 questions) | 1.00 | 1.00 | 1.00 | 107.0 | 0.00 | 107.0 | **1** (Milvus only) |

Single-store Vector–Graph Fusion achieves identical **1.00** accuracy without maintaining a second database engine or synchronization pipeline, while adding relation vector seeding (`S2` = `0.75` at 0 hops) unavailable to entity-only vector + SQLite hybrids.

---

## 4. Control Questions & Harder 2-Hop Separation

### 4.1 Control Questions (`questions_with_control.json`, 25 Questions, $k=5$, `hop_aware`)
5 negative control questions for non-overruled cases (*Gideon*, *Lawrence*, *Citizens United*, *Brown*, *Yick Wo*):
- **Control accuracy:** **1.00 (5/5)** across S1–S5 (zero false-positive overrulings).
- **Overall S3–S5 Top-5 Hit & Extractive Answer:** **1.00 (25/25)** (`103–126 ms` Milvus latency).

### 4.2 Harder 2-Hop Seed-Budget Ablation (`questions_hard_2hop.json`, `--top-k-seed 1`, $k=5$, `hop_aware`)

| System | Pool hit | Top-5 hit | Extractive ans | Milvus ms/query |
|---|---:|---:|---:|---:|
| S1 entity-only | 0.00 | 0.00 | 0.00 | 105 |
| S2 + relation seeds | 0.00 | 0.00 | 0.50 | 93 |
| S3 1-hop expansion | 0.25 | 0.25 | 0.75 | 82 |
| **S4 2-hop expansion** | **1.00** | **1.00** | **1.00** | 121 |
| **S5 full: 2-hop + relation seeds** | **1.00** | **1.00** | **1.00** | 100 |

---

## 5. DBMS-Flavored Milvus Experiments (`src/eval/dbms_bench.py`)

### 5.1 Scalar Index Crossover (`226` Real Relations vs. `250–25,000` Scaling)
On the 226-relation live corpus, `With INVERTED + BITMAP index` (`119.18 ms` mean / `155.11 ms` P95) incurs slight fixed index-lookup overhead compared to an unindexed in-segment scan (`110.31 ms` mean / `133.15 ms` P95). However, as the relation table grows up to **25,000 edges**, unindexed scalar scans degrade sharply while the `INVERTED` index stays flat (**2.83× mean speedup, 2.89× P95 speedup** at 25k, and **5.12× P95 speedup** at 5k):

| Relations | Scalar Index | Mean 2-hop ms | P95 2-hop ms |
|---:|---|---:|---:|
| 250 | None | 10.88 | 17.04 |
| 250 | `INVERTED` | 14.46 | 19.94 |
| 1,000 | None | 11.39 | 12.88 |
| 1,000 | `INVERTED` | 12.64 | 25.40 |
| 2,500 | None | 11.67 | 15.08 |
| 2,500 | `INVERTED` | 14.53 | 19.39 |
| 5,000 | None | 34.26 | 89.12 |
| 5,000 | `INVERTED` | 11.45 | 17.40 |
| 10,000 | None | 23.05 | 34.40 |
| 10,000 | `INVERTED` | 11.26 | 12.44 |
| 25,000 | None | 33.45 | 52.29 |
| **25,000** | **`INVERTED`** | **11.81** | **18.06** |

### 5.2 HNSW `ef` Sweep (S5, `hop_aware` $k=5$)
All `ef` values (`16, 32, 64, 128, 256`) achieved **1.00 Pool Hit** and **1.00 Top-5 Hit**, with Milvus latency `104.5–118.8 ms/query`.

---

## 6. Visual Artifacts

- **Benchmark Charts (`src/viz/plot_charts.py`):**
  - `docs/charts/ablation_comparison.svg` / `.png`
  - `docs/charts/dbms_scaling.svg` / `.png`
  - `docs/charts/hard_2hop_and_two_store.svg` / `.png`
  - `docs/charts/charts_gallery.html`
- **Graph Visualization Screenshots (`data/benchmark/graph_viz.html`):**
  - `docs/screenshots/viz_whole_graph.png`
  - `docs/screenshots/viz_gideon_s5_hop2.png`
  - `docs/screenshots/viz_gideon_s3_hop1.png`

---

## 7. Limitations to State in Report

1. **Small Benchmark Size:** The positive benchmark consists of 20 questions derived from 4 verified overruling pairs (plus 5 negative control questions and 4 harder `--top-k-seed 1` 2-hop questions).
2. **S1 Baseline Design:** The entity-only baseline (`S1`) retrieves only entity nodes and scores `0.00` on relation-level evaluation by design; `naive_rag.py` (`0.35`–`0.40` passage hit) and `two_store_hybrid.py` (`1.00`, 2 DBs) provide realistic external baselines.
3. **Rule-Based Treatment Extraction Scope:** Full-corpus LLM extraction was constrained by Gemini free-tier daily generation quotas, so treatment edges were extracted deterministically via `rules_extract.py` (which misses implicit rejections without explicit treatment verbs, such as *Brown v. Board of Education* vs. *Plessy v. Ferguson*).
4. **Conservative Short-Name Matching:** Entity resolution matches short names only when unique to a single corpus case and excludes generic party names (`State`, `United States`, etc.), prioritizing precision over recall.
5. **Corpus Size vs. Hop Depth:** With `TOP_K_SEED = 5` on 90 cases, companion cases often appear in Hop-0 seeds; evaluating `--top-k-seed 1` and scaling synthetic graphs to 25,000 edges isolates true multi-hop behavior and scalar-index crossover benefits.
