"""Milvus collection schemas.

Design note (this is the core systems decision of the project): entities
and relations are stored in TWO Milvus collections, but both live in the
SAME Milvus instance -- no separate graph database. Relations carry
source/target entity IDs as scalar fields, which lets us do the "single-pass
subgraph expansion" by combining a vector search with a scalar filter
(`source in [...]`), all inside one system.
"""
from pymilvus import (
    connections, utility, FieldSchema, CollectionSchema, DataType, Collection
)

from src import config


def connect():
    connections.connect(alias="default", host=config.MILVUS_HOST, port=config.MILVUS_PORT)


def entity_schema() -> CollectionSchema:
    fields = [
        FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="entity_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="source_doc", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=config.EMBEDDING_DIM),
    ]
    return CollectionSchema(fields, description="Legal entities (cases, statutes, courts, concepts)")


def relation_schema() -> CollectionSchema:
    fields = [
        FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="source_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="target_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="rel_type", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="source_doc", dtype=DataType.VARCHAR, max_length=128),
        # Relation embedding = embedding of a natural-language rendering of
        # the relation, e.g. "Case A cites Case B". This is what lets the
        # relation itself be found by semantic similarity, not just exact ID match.
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=config.EMBEDDING_DIM),
    ]
    return CollectionSchema(fields, description="Legal relations between entities")


def get_or_create_collection(name: str, schema: CollectionSchema) -> Collection:
    if utility.has_collection(name):
        return Collection(name)
    coll = Collection(name=name, schema=schema)
    coll.create_index(
        field_name="embedding",
        index_params={
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 16, "efConstruction": 200},
        },
    )
    return coll
