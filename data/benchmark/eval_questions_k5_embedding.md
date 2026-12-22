
20 questions, k = 5, rerank = embedding

| System | Pool hit | Top-k hit | Top-k group recall | Extractive ans | Milvus ms/query | Rerank s/query |
|---|---|---|---|---|---|---|
| S1 entity-only (naive single-hop) | 0.00 | 0.00 | 0.00 | 0.00 | 78 | 0.00 |
| S2 + relation seeds, no expansion | 0.75 | 0.75 | 0.85 | 0.75 | 91 | 0.00 |
| S3 1-hop expansion | 1.00 | 0.80 | 0.88 | 0.80 | 82 | 0.00 |
| S4 2-hop expansion | 1.00 | 0.80 | 0.88 | 0.80 | 93 | 0.01 |
| S5 full: 2-hop + relation seeds | 1.00 | 0.80 | 0.88 | 0.80 | 108 | 0.01 |

Pool hit by question type

| System | 2hop | direct | short | vague | which |
|---|---|---|---|---|---|
| S1 entity-only (naive single-hop) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S2 + relation seeds, no expansion | 0.00 | 1.00 | 1.00 | 0.75 | 1.00 |
| S3 1-hop expansion | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S4 2-hop expansion | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S5 full: 2-hop + relation seeds | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Top-k hit by question type

| System | 2hop | direct | short | vague | which |
|---|---|---|---|---|---|
| S1 entity-only (naive single-hop) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S2 + relation seeds, no expansion | 0.00 | 1.00 | 1.00 | 0.75 | 1.00 |
| S3 1-hop expansion | 0.25 | 1.00 | 1.00 | 0.75 | 1.00 |
| S4 2-hop expansion | 0.25 | 1.00 | 1.00 | 0.75 | 1.00 |
| S5 full: 2-hop + relation seeds | 0.25 | 1.00 | 1.00 | 0.75 | 1.00 |

Full system misses in the top-5: 4
  us_372_0335-01__us_316_0455-01__vague
  us_372_0335-01__us_316_0455-01__2hop
  us_539_0558-01__us_478_0186-01__2hop
  us_558_0310-01__us_540_0093-01__2hop
