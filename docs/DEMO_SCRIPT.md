# Presentation Demo Script (3–5 Minutes)

## Setup Before Presenting
1. Ensure Docker Desktop is running and Milvus is up:
   ```powershell
   docker compose up -d
   ```
2. Open `data/benchmark/graph_viz.html` in Chrome/Edge (works completely offline — no internet or API calls needed during the demo).
3. Have a terminal ready at `C:\Abhi\Mtech CSE\DBMS\PROJECT\legal-vgfusion`.

---

## Part 1: Architecture Pitch (45 seconds)
- *"Normally, multi-hop legal QA pairs a vector database like Milvus with a separate graph database like Neo4j, or runs an iterative LLM agent loop across hops. Both add extra infrastructure or seconds of LLM latency per hop."*
- *"Our system stores **both** legal entities and directed relations (`cites`, `overturns`) inside **one Milvus standalone instance** using two HNSW vector collections (`legal_entities` and `legal_relations`) with `INVERTED` scalar indexes on the relation endpoints."*
- *"At query time, there are **zero generative LLM calls**: one query embedding seeds both entities and relations, and each graph hop is **one batched scalar-filtered Milvus query** (`source_id in [...] or target_id in [...]`)."*

---

## Part 2: Interactive Graph Walkthrough (`graph_viz.html`, 90 seconds)
1. **Whole Graph View** (default on load):
   - Point to the status box: *"90 U.S. cases and 226 edges (222 CAP citations in grey, 4 rule-verified overrulings in pink/red) stored inside Milvus."*
2. **Select Question:** `[2hop] What authorities did the case overruled by Gideon v. Wainwright rely on?`
   - Select **System = `S3 1-hop expansion`**, set **Hop slider = `1`**:
     - Show that `Betts v. Brady` already has an orange Hop-0 ring because `TOP_K_SEED=5` seeded it directly, and 1-hop expansion gathers 30 entities and 33 relations (`all 2 parts retrieved ✔`).
   - Switch **System = `S5 full: 2-hop + relation seeds`**, drag **Hop slider `0 -> 1 -> 2`**:
     - At **Hop 0**: `Gideon --overturns--> Betts` is already retrieved directly from the **relation vector index** (even before traversing any edges!).
     - At **Hop 2**: the pool expands to 55 entities and 73 relations, lighting up `Betts`'s cited authorities (*State v. Gomez*, *Thomas v. State*, *Korf v. Jasper County*) in gold.

---

## Part 3: Live Query & Quantitative Results (60 seconds)
Run one live query in the terminal:
```powershell
.\venv\Scripts\python.exe -m src.eval.run_query --query "What authorities did the case overruled by Gideon v. Wainwright rely on?" --rerank hop_aware
```
Highlight the key numbers:
- **Latency:** Milvus takes **61–92 ms per query** across S1–S5 (`Rerank = 0.00s` on cached embeddings, zero LLM calls).
- **Ablation & Baseline Comparison ($k=5$):**
  - Entity-only (`S1`): **0.00** (cannot return directed relations).
  - Naive Chunk RAG (359 passages): **0.35** passage hit (**0.00** on 2-hop).
  - + Relation seeds (`S2`): **0.75** (15/20 one-hop treatment questions directly, 0/4 on 2-hop).
  - + Expansion (`S3`–`S5`): **1.00** Pool Hit (20/20); flat cosine rerank hits **0.80** at $k=5$ (**0.90** at $k=10$) due to anchor-citation crowding; **hop-aware reranking** hits **1.00 (20/20)** at $k=5$ (and **1.00** on all 5 negative control questions).
  - Under `--top-k-seed 1`, **1-hop (S3) drops to 0.25** while **2-hop (S4/S5) reaches 1.00**.
- **DBMS Scaling (5,000 edges):** `INVERTED` scalar index cuts 2-hop batched traversal latency from **39.64 ms to 8.32 ms** (**4.76× speedup**).
