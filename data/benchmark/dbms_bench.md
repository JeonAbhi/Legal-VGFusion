# Milvus DBMS Experiments

## 1. Scalar Index Ablation (`source_id`, `target_id` INVERTED + `rel_type` BITMAP)

| Mode | Mean Milvus ms/query | Median ms/query | P95 ms/query |
|---|---|---|---|
| Without scalar index | 110.31 | 109.99 | 133.15 |
| With INVERTED + BITMAP index | 119.18 | 115.73 | 155.11 |

## 2. HNSW `ef` Sweep (S5, hop-aware k=5)

| HNSW ef | Pool hit | Top-5 hit | Milvus ms/query |
|---|---|---|---|
| 16 | 1.00 | 1.00 | 104.5 |
| 32 | 1.00 | 1.00 | 115.0 |
| 64 | 1.00 | 1.00 | 109.2 |
| 128 | 1.00 | 1.00 | 109.9 |
| 256 | 1.00 | 1.00 | 118.8 |

## 3. Graph Scaling (2-hop batched frontier expansion)

| Relations | Scalar Index | Mean 2-hop ms | P95 2-hop ms |
|---|---|---|---|
| 250 | None | 10.88 | 17.04 |
| 250 | INVERTED | 14.46 | 19.94 |
| 1000 | None | 11.39 | 12.88 |
| 1000 | INVERTED | 12.64 | 25.4 |
| 2500 | None | 11.67 | 15.08 |
| 2500 | INVERTED | 14.53 | 19.39 |
| 5000 | None | 34.26 | 89.12 |
| 5000 | INVERTED | 11.45 | 17.4 |
| 10000 | None | 23.05 | 34.4 |
| 10000 | INVERTED | 11.26 | 12.44 |
| 25000 | None | 33.45 | 52.29 |
| 25000 | INVERTED | 11.81 | 18.06 |
