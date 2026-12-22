# Vector–Graph Fusion for Multi-Hop Legal Retrieval

Single-store multi-hop retrieval over U.S. case law inside **Milvus v2.6.9 Standalone** — storing entities *and* directed relations as vectors with scalar endpoint attributes, eliminating the need for a separate graph database (e.g., Neo4j) or iterative LLM-agent loops at query time.

## Project Layout

```
legal-vgfusion/
├── docker-compose.yml              # Milvus v2.6.9 standalone (embedded etcd + local storage)
├── requirements.txt                # pymilvus, google-genai, numpy, dotenv, tqdm, tenacity
├── docs/
│   ├── Legal_MultiHop_VectorGraph_Proposal_Corrected.docx
│   ├── RESULTS_AND_LIMITATIONS.md  # observed numbers, diagnostics, pending runs, limitations
│   ├── REFERENCES_AND_CORRECTIONS.md
│   ├── DEMO_SCRIPT.md              # 3-5 min presentation script
│   └── screenshots/                # headless browser captures of graph_viz.html
├── data/
│   ├── raw/                        # 90 CAP case texts + _graph.json (222 citation edges)
│   ├── cache/                      # extraction JSON cache + persistent embeddings.jsonl
│   └── benchmark/                  # landmark_pairs.json, gold_pairs.json, questions*.json, graph_viz.html
└── src/
    ├── config.py                   # .env loader, Gemini & Milvus settings
    ├── corpus/fetch_cap.py         # CAP snowball downloader
    ├── embeddings/gemini_client.py # Gemini embedding/generation wrapper with pacing + quota fallback
    ├── ingest/
    │   ├── schema.py               # Milvus HNSW schemas (legal_entities, legal_relations)
    │   ├── build_collection.py     # create/reset Milvus collections
    │   ├── extract_entities.py     # chunked parallel LLM entity/relation extractor
    │   ├── rules_extract.py        # zero-API deterministic overruling extractor (with brief filter)
    │   ├── resolve.py              # deterministic ID & citation/name normalization
    │   └── embed_and_load.py       # entity resolution + cached batch embedding + Milvus upsert
    ├── retrieval/
    │   ├── subgraph_expansion.py   # single-pass dual-seed + batched scalar-filter hop expansion
    │   └── rerank.py               # embedding, hop_aware, and llm rerankers
    ├── baselines/
    │   ├── naive_rag.py            # Naive Chunk RAG baseline (legal_chunks collection)
    │   └── two_store_hybrid.py     # Two-store hybrid baseline (Milvus entities + SQLite graph)
    ├── eval/
    │   ├── make_questions.py       # builds 20-q benchmark, +5 control questions, +hard 2-hop set
    │   ├── run_eval.py             # S1-S5 ablation + extractive QA evaluator (saves per-k tables)
    │   ├── dbms_bench.py           # Milvus INVERTED/BITMAP scalar index, HNSW ef & 25k scaling
    │   └── run_query.py            # interactive single-query CLI
    └── viz/
        ├── build_viz.py            # self-contained offline HTML graph & hop-slider visualizer
        └── plot_charts.py          # generates SVG/PNG benchmark & scaling charts in docs/charts/
└── tests/
    └── test_pipeline.py            # offline unit tests (reranker, extractive QA, SQLite, rules, viz)
```

## Quickstart

1. **Start Milvus Standalone:**
   ```powershell
   docker compose up -d
   ```

2. **Build Collections & Ingest (Rule Extractor + CAP Graph):**
   ```powershell
   .\venv\Scripts\python.exe -m src.ingest.build_collection --reset
   .\venv\Scripts\python.exe -m src.ingest.embed_and_load --input data/raw --landmarks --extractor rules
   ```

3. **Build Benchmark Questions & Run Evaluations:**
   ```powershell
   .\venv\Scripts\python.exe -m src.eval.make_questions --with-control --hard-2hop
   .\venv\Scripts\python.exe -m src.eval.run_eval --k 5 --rerank embedding
   .\venv\Scripts\python.exe -m src.eval.run_eval --k 10 --rerank embedding
   .\venv\Scripts\python.exe -m src.eval.run_eval --k 5 --rerank hop_aware
   ```

4. **External Baselines (Naive Chunk RAG & Two-Store Hybrid) & DBMS Experiments:**
   ```powershell
   .\venv\Scripts\python.exe -m src.baselines.naive_rag --ingest --k 5
   .\venv\Scripts\python.exe -m src.baselines.naive_rag --k 10
   .\venv\Scripts\python.exe -m src.baselines.two_store_hybrid --sync --k 5
   .\venv\Scripts\python.exe -m src.eval.dbms_bench --apply-scalar-index
   ```

5. **Interactive Graph Visualization & Benchmark Charts:**
   ```powershell
   .\venv\Scripts\python.exe -m src.viz.build_viz
   .\venv\Scripts\python.exe -m src.viz.plot_charts --png
   ```
   Open `data/benchmark/graph_viz.html` or `docs/charts/charts_gallery.html` in any browser (works offline; `graph_viz.html` supports `?q=...&sys=S5&hop=2`).

6. **Expanded Corpus + Multi-Type Rule Extraction (250 CAP cases):**
   ```powershell
   .\venv\Scripts\python.exe -m src.corpus.fetch_cap --out data/raw_expanded --bench-dir data/benchmark_expanded --max-cases 250 --per-case 12 --hops 2
   .\venv\Scripts\python.exe -m src.ingest.build_collection --prefix exp_ --reset
   .\venv\Scripts\python.exe -m src.ingest.embed_and_load --input data/raw_expanded --extractor rules --prefix exp_ --bench-dir data/benchmark_expanded
   ```

7. **Run Offline Unit Tests:**
   ```powershell
   .\venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
