"""Central configuration, loaded from .env"""
import os
from dotenv import load_dotenv
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*ORM-style PyMilvus API.*")

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")

# Gemini embedding model. `text-embedding-004` was deprecated Jan 2026 --
# `gemini-embedding-001` is the current stable text-only model (supports
# task_type, same API shape we use below). There's also a newer
# `gemini-embedding-2`, but it drops task_type in favor of prompt-prefix
# instructions and aggregates multi-input calls differently -- not a drop-in
# swap, so stick with 001 unless you deliberately want to migrate.
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768  # truncated via output_dimensionality; model default is 3072

# Gemini generation model, used for entity/relation extraction and reranking.
# NOTE: gemini-2.0-flash was shut down June 1, 2026. gemini-3.6-flash is the
# current stable Flash-tier model as of this writing (Aug 2026). Check
# https://ai.google.dev/gemini-api/docs/models for anything newer before
# your write-up -- model names in this space turn over every few months.
GENERATION_MODEL = "gemini-3.6-flash"

# Milvus collection names
ENTITY_COLLECTION = "legal_entities"
RELATION_COLLECTION = "legal_relations"

# Retrieval params
TOP_K_SEED = 5          # how many seed entities to retrieve for a query
EXPANSION_HOPS = 2       # how many hops to expand in the single-pass expansion
MAX_CANDIDATES = 50      # cap on candidate pool size before reranking
RERANK_TOP_N = 8         # how many results to keep after reranking

if not GEMINI_API_KEY:
    print(
        "[config] WARNING: GEMINI_API_KEY not set. Copy .env.example to .env "
        "and add your key before running ingestion or retrieval."
    )
