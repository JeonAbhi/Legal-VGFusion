
Two-Store Hybrid (Milvus Entities + SQLite Graph), 20 questions, k=5, rerank=hop_aware

| System | Pool hit | Top-k hit | Extractive ans | Milvus ms | SQLite ms | Total DB ms |
|---|---|---|---|---|---|---|
| Two-Store (Milvus+SQLite) | 1.00 | 1.00 | 1.00 | 62.2 | 2.70 | 64.9 |

By question type (Top-k hit)

| 2hop | direct | short | vague | which |
|---|---|---|---|---|
| 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
