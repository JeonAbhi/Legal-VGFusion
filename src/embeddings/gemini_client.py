"""Thin wrapper around the Gemini API for embeddings + generation.

Retry policy: only TRANSIENT errors (429 rate limit, 5xx incl. 503 "high
demand") are retried, with long exponential backoff (4s -> 60s, 6 attempts).
Permanent errors (400 bad request, 401/403 auth, 404 model not found) fail
immediately so you see them right away instead of after minutes of retrying.

Optional fallback: if config.FALLBACK_GENERATION_MODEL is set (add the line
to src/config.py), generate() switches to it after the primary model's
retries are exhausted on a transient error.
"""
import os
import re
import threading
import time
from typing import List
import numpy as np
from google import genai
from google.genai import errors, types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src import config

_client = genai.Client(api_key=config.GEMINI_API_KEY)

TRANSIENT_CODES = {429, 500, 502, 503, 504}


# Stay under the generation quota instead of bouncing off 429s. Raise it if your quota allows:
#   set GEN_CALLS_PER_MINUTE=30        (check your limits in Google AI Studio)
GEN_CALLS_PER_MINUTE = float(os.getenv("GEN_CALLS_PER_MINUTE", "10"))
_gen_lock = threading.Lock()
_gen_next = 0.0


def _pace_generation():
    """Thread-safe: space generation calls at least 60/GEN_CALLS_PER_MINUTE seconds apart."""
    global _gen_next
    with _gen_lock:
        now = time.monotonic()
        wait = max(0.0, _gen_next - now)
        _gen_next = max(now, _gen_next) + 60.0 / GEN_CALLS_PER_MINUTE
    if wait:
        time.sleep(wait)


def is_daily_quota(exc: BaseException) -> bool:
    """A 429 that names a per-day limit will not clear by retrying within minutes."""
    return (isinstance(exc, errors.APIError) and getattr(exc, "code", None) == 429
            and re.search(r"per ?day|daily", str(exc), re.I) is not None)


def _is_transient(exc: BaseException) -> bool:
    return (isinstance(exc, errors.APIError) and getattr(exc, "code", None) in TRANSIENT_CODES
            and not is_daily_quota(exc))


def _log_retry(rs):
    exc = rs.outcome.exception()
    print(f"[gemini] attempt {rs.attempt_number} failed (HTTP {getattr(exc, 'code', '?')}); "
          f"retrying in {rs.next_action.sleep:.0f}s")


_retry = retry(
    retry=retry_if_exception(_is_transient),
    before_sleep=_log_retry,
    stop=stop_after_attempt(6),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    reraise=True,
)


def _normalize(vec: List[float]) -> List[float]:
    """gemini-embedding-001 needs manual L2 normalization when output is
    truncated (non-3072 dims); Milvus uses COSINE so this keeps search honest."""
    arr = np.array(vec)
    norm = np.linalg.norm(arr)
    return vec if norm == 0 else (arr / norm).tolist()


@_retry
def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
    """task_type: RETRIEVAL_DOCUMENT for indexed items, RETRIEVAL_QUERY for queries."""
    result = _client.models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=config.EMBEDDING_DIM),
    )
    return _normalize(result.embeddings[0].values)


@_retry
def embed_batch(texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
    """One embedding per input string (gemini-embedding-001 behaviour)."""
    result = _client.models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=config.EMBEDDING_DIM),
    )
    return [_normalize(e.values) for e in result.embeddings]


@_retry
def _generate_with(model: str, prompt: str, system_instruction: str = None) -> str:
    _pace_generation()
    response = _client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system_instruction),
    )
    return response.text


def _models():
    """Models can be set in .env (GENERATION_MODEL / FALLBACK_GENERATION_MODEL); .env wins over config.py."""
    primary = os.getenv("GENERATION_MODEL") or config.GENERATION_MODEL
    fallback = os.getenv("FALLBACK_GENERATION_MODEL") or getattr(config, "FALLBACK_GENERATION_MODEL", "")
    return primary, fallback


def generate(prompt: str, system_instruction: str = None) -> str:
    """Generation for extraction / reranking / QA. If the primary model is overloaded (503) or its
    quota is exhausted (including the DAILY quota, which is tracked per model), switch to the fallback."""
    primary, fallback = _models()
    try:
        return _generate_with(primary, prompt, system_instruction)
    except errors.APIError as e:
        if fallback and fallback != primary and (_is_transient(e) or is_daily_quota(e)):
            print(f"[gemini] {primary} unavailable (HTTP {e.code}); using {fallback}")
            return _generate_with(fallback, prompt, system_instruction)
        raise
