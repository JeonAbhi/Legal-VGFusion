# Verified References and Document Corrections

## 1. Corrections Applied to Proposal (`docs/Legal_MultiHop_VectorGraph_Proposal_Corrected.docx`)
*(Note: Replace `..\Legal_MultiHop_VectorGraph_Proposal.docx` with this corrected copy if you submit the updated Word file.)*

1. **LegalBench "multi-hop-style tasks" claim:**
   - **Correction:** LegalBench (Guha et al., NeurIPS 2023) contains 162 tasks covering six legal reasoning categories (issue-spotting, rule-recall, rule-application, rule-conclusion, interpretation, and rhetorical analysis). It targets single-document / single-hop legal reasoning rather than citation-graph traversal across precedents. Our multi-hop benchmark is constructed directly from Caselaw Access Project (CAP) citation links and verified overruling holdings.
2. **Vector Graph RAG "Zilliz blog, Feb. 2026" claim:**
   - **Correction:** Vector Graph RAG is an open-source GitHub reference implementation by Zilliz (`https://github.com/zilliztech/vector-graph-rag`), not a February 2026 blog post with a verified release date.
3. **HippoRAG 2 entry (Proposal & Slide 9):**
   - **Exact Title:** *From RAG to Memory: Non-Parametric Continual Learning for Large Language Models*
   - **Exact Authors:** Bernal Jiménez Gutiérrez, Yiheng Shu, Weijian Qi, Sizhe Zhou, and Yu Su
   - **Identifier:** arXiv:2502.14802 (2025)

---

## 2. Verified BibTeX / Reference Entries for `.tex` Files

```bibtex
@misc{zilliz_vector_graph_rag,
  author       = {{Zilliz}},
  title        = {Vector Graph {RAG}},
  howpublished = {\url{https://github.com/zilliztech/vector-graph-rag}},
  note         = {Open-source single-vector-database multi-hop RAG implementation (Milvus)}
}

@article{gutierrez2025hipporag2,
  title   = {From {RAG} to Memory: Non-Parametric Continual Learning for Large Language Models},
  author  = {Guti{\'e}rrez, Bernal Jim{\'e}nez and Shu, Yiheng and Qi, Weijian and Zhou, Sizhe and Su, Yu},
  journal = {arXiv preprint arXiv:2502.14802},
  year    = {2025}
}

@inproceedings{guha2023legalbench,
  title     = {{LegalBench}: A Collaboratively Built Benchmark for Measuring Legal Reasoning in Large Language Models},
  author    = {Guha, Neel and Nyarko, Julian and Ho, Daniel and R{\'e}, Christopher and Chilton, Adam and Narayana, Aditya and Chohlas-Wood, Alex and Peters, Austin and Waldon, Brandon and Rockmore, Daniel and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  year      = {2023},
  note      = {arXiv:2308.11462}
}

@article{pan2024survey_vdbms,
  title   = {Survey of Vector Database Management Systems},
  author  = {Pan, James Jie and Wang, Jianguo and Li, Guoliang},
  journal = {The VLDB Journal},
  year    = {2024},
  note    = {arXiv:2310.14021 (2023 preprint)}
}
```

---

## 3. Slide Deck & `.tex` TODO Checklist

- [ ] Replace `..\Legal_MultiHop_VectorGraph_Proposal.docx` with `docs/Legal_MultiHop_VectorGraph_Proposal_Corrected.docx`.
- [ ] In your slides:
  - Update **Slide 9 (HippoRAG 2)**: use *"From RAG to Memory: Non-Parametric Continual Learning for Large Language Models"* — Gutiérrez, Shu, Qi, Zhou, & Su (arXiv:2502.14802, 2025).
  - Remove **"multi-hop-style tasks"** on LegalBench slides; state that custom multi-hop questions were built over CAP citation + overruling edges.
  - Change **"Zilliz blog, Feb. 2026"** to **"Zilliz Vector Graph RAG (GitHub: `zilliztech/vector-graph-rag`)"**.
  - Clarify **Baselines**: evaluation compares 5 principled single-store ablations (S1–S5), plus the Naive Chunk RAG baseline (`src/baselines/naive_rag.py`) and Milvus scalar-index / HNSW DBMS experiments (`src/eval/dbms_bench.py`), rather than a separate Neo4j deployment or iterative LLM agent.
- [ ] In `ieee_abstract_intro.tex` and `literature_survey.tex`:
  - Fill in author name, affiliation/email, and `\today` / URL access dates.
  - Paste the tables from `docs/RESULTS_AND_LIMITATIONS.md` (and live `--k 10` / `dbms_bench.md` outputs) into the Results & Limitations sections.
