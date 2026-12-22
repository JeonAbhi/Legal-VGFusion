"""Run once (or whenever you want a clean slate) to (re)create the Milvus
collections.

    python -m src.ingest.build_collection [--reset]
"""
import argparse
from pymilvus import utility

from src import config
from src.ingest.schema import connect, entity_schema, relation_schema, get_or_create_collection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Drop existing collections first")
    parser.add_argument("--prefix", default="", help="Optional collection name prefix (e.g. exp_)")
    args = parser.parse_args()

    connect()
    ent_name = f"{args.prefix}{config.ENTITY_COLLECTION}"
    rel_name = f"{args.prefix}{config.RELATION_COLLECTION}"

    if args.reset:
        for name in (ent_name, rel_name):
            if utility.has_collection(name):
                utility.drop_collection(name)
                print(f"Dropped existing collection: {name}")

    entity_coll = get_or_create_collection(ent_name, entity_schema())
    relation_coll = get_or_create_collection(rel_name, relation_schema())

    entity_coll.load()
    relation_coll.load()

    print(f"Ready: '{ent_name}' and '{rel_name}' collections loaded.")


if __name__ == "__main__":
    main()
