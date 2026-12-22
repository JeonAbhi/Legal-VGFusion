"""Identity helpers shared by extraction and ingestion (no project imports -> no cycles)."""
import hashlib
import re


def hash32(*parts: str) -> str:
    return hashlib.sha256("::".join(parts).encode()).hexdigest()[:32]


def normalize_name(name: str) -> str:
    """lowercase, strip punctuation, unify 'v.'/'vs'/'versus', collapse spaces."""
    s = re.sub(r"[^\w\s]", " ", name.lower())
    s = re.sub(r"\b(vs|versus)\b", "v", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_cite(cite: str) -> str:
    """'372 U.S. 335, 83 S. Ct. 792 (1963)' -> '372us335' (primary cite only)."""
    c = re.sub(r"\(.*?\)", "", cite or "").split(",")[0]
    return re.sub(r"[^a-z0-9]", "", c.lower())


def canonical_id(name: str, etype: str) -> str:
    slug = normalize_name(name).replace(" ", "_")
    if len(slug) > 100:
        slug = slug[:90] + "_" + hash32(slug)[:8]
    return f"{etype.lower().strip()}::{slug}"
