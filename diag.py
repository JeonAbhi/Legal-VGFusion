import json
from src.ingest.schema import connect
from src.ingest import embed_and_load as el
from src.retrieval.subgraph_expansion import expand

connect()
qs = json.load(open("data/benchmark/questions.json", encoding="utf-8"))
cache = el.EmbeddingCache()
for q in [x for x in qs if x["type"] == "2hop"]:
    v = cache.data[cache.key("QUERY::" + q["question"])]
    e = expand(q["question"], hops=1, use_relation_seeds=False, qvec=v)
    y = q["gold"][0][0][2]  # the overruled case's id
    print(q["question"])
    print("  hop-0 entities:", [x.name for x in e.entities if x.hop == 0])
    print("  citations of the overruled case found by hop 1:",
          [(r.hop, e.name_of(r.target_id)) for r in e.relations if r.source_id == y and r.rel_type == "cites"])