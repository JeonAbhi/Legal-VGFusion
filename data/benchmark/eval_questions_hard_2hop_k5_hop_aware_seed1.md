
4 questions, k = 5, rerank = hop_aware

| System | Pool hit | Top-k hit | Top-k group recall | Extractive ans | Milvus ms/query | Rerank s/query |
|---|---|---|---|---|---|---|
| S1 entity-only (naive single-hop) | 0.00 | 0.00 | 0.00 | 0.00 | 105 | 0.00 |
| S2 + relation seeds, no expansion | 0.00 | 0.00 | 0.25 | 0.50 | 93 | 0.00 |
| S3 1-hop expansion | 0.25 | 0.25 | 0.50 | 0.75 | 82 | 0.00 |
| S4 2-hop expansion | 1.00 | 1.00 | 1.00 | 1.00 | 121 | 0.00 |
| S5 full: 2-hop + relation seeds | 1.00 | 1.00 | 1.00 | 1.00 | 100 | 0.01 |

Pool hit by question type

| System | hard2hop |
|---|---|
| S1 entity-only (naive single-hop) | 0.00 |
| S2 + relation seeds, no expansion | 0.00 |
| S3 1-hop expansion | 0.25 |
| S4 2-hop expansion | 1.00 |
| S5 full: 2-hop + relation seeds | 1.00 |

Top-k hit by question type

| System | hard2hop |
|---|---|
| S1 entity-only (naive single-hop) | 0.00 |
| S2 + relation seeds, no expansion | 0.00 |
| S3 1-hop expansion | 0.25 |
| S4 2-hop expansion | 1.00 |
| S5 full: 2-hop + relation seeds | 1.00 |

Full system misses in the top-5: 0
