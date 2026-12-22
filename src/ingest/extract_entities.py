"""LLM-assisted entity/relation extraction, built for LONG documents.

Long opinions are split into chunks (at most MAX_CHUNKS_PER_DOC, preferring
chunks with treatment language such as 'overruled'), chunks are extracted in
parallel, and the results are merged into ONE result keyed by canonical ids.
A chunk whose JSON cannot be parsed is skipped; a document fails only if every
chunk fails. Bump EXTRACTION_VERSION whenever the prompt or chunking changes:
the ingestion cache includes it, so stale cached extractions are never reused.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import List

from src.embeddings.gemini_client import generate
from src.ingest.resolve import canonical_id

EXTRACTION_VERSION = "v2-chunked-cite"
CHUNK_CHARS = 12000
CHUNK_OVERLAP = 400
MAX_CHUNKS_PER_DOC = 6
MAX_WORKERS = 2
ALLOWED_RELATIONS = {"cites", "overturns", "affirms", "distinguishes", "applies", "establishes"}
TREATMENT = re.compile(r"overrul|reaffirm|distinguish|repudiat|abrogat|no longer|disapprov|"
                       r"supersed|reject|follow", re.I)

EXTRACTION_SYSTEM_PROMPT = """You are a legal document parser. The text is part of
a court opinion; the "Document" line names the case the opinion belongs to.
Extract:
1. Entities: the case itself, every other case or statute it mentions, courts,
   legal rules/standards/tests, and other key legal concepts.
2. Relations: directed, using ONLY these types: cites, overturns, affirms,
   distinguishes, applies, establishes.

Modeling rules (precedent is the RULE a case announces):
- When a case announces or adopts a legal rule, standard or test, create a
  "rule" entity for it and an "establishes" relation from the case to the rule.
- When a case overrules, replaces or narrows an earlier case or rule, use
  "overturns" from the later case to the earlier case (or to the rule).
- Use each case's full name as written (e.g. "Betts v. Brady"). For every case
  give its primary reporter citation when the text shows it (e.g. "316 U.S. 455"),
  otherwise an empty string. Never invent a citation.
- Use one entity per thing; reuse its id everywhere in your output.

Respond with ONLY valid JSON, no markdown fences, no commentary:
{
  "entities": [
    {"id": "short_unique_id", "name": "Full Name", "type": "case|statute|court|rule|concept", "cite": ""}
  ],
  "relations": [
    {"source": "entity_id", "target": "entity_id", "type": "cites|overturns|affirms|distinguishes|applies|establishes"}
  ]
}
"""


@dataclass
class Entity:
    id: str
    name: str
    type: str
    source_doc: str = ""
    cite: str = ""


@dataclass
class Relation:
    source: str
    target: str
    type: str
    source_doc: str = ""


@dataclass
class ExtractionResult:
    entities: List[Entity] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)


def _strip_code_fences(text: str) -> str:
    text = re.sub(r"^```(json)?", "", text.strip())
    return re.sub(r"```$", "", text).strip()


def split_chunks(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("\n\n", start + size // 2, end)   # prefer a paragraph boundary
            if cut != -1:
                end = cut
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def select_chunks(chunks: List[str], limit: int = None) -> List[str]:
    """Keep the opening two chunks plus those densest in treatment language."""
    limit = limit or MAX_CHUNKS_PER_DOC          # read at call time so --max-chunks works
    if len(chunks) <= limit:
        return chunks
    keep = {0, 1}
    for i in sorted(range(2, len(chunks)), key=lambda i: -len(TREATMENT.findall(chunks[i]))):
        if len(keep) >= limit:
            break
        keep.add(i)
    return [chunks[i] for i in sorted(keep)]


def _merge(doc_id: str, parsed_list: List[dict]) -> ExtractionResult:
    entities, relations = {}, {}
    for parsed in parsed_list:
        local = {}
        for e in parsed.get("entities", []):
            if not all(k in e for k in ("id", "name", "type")):
                continue
            cid = canonical_id(e["name"], e["type"])
            local[e["id"]] = cid
            cite = (e.get("cite") or "").strip()
            if cid not in entities:
                entities[cid] = Entity(id=cid, name=e["name"], type=e["type"], source_doc=doc_id, cite=cite)
            elif cite and not entities[cid].cite:
                entities[cid].cite = cite
        for r in parsed.get("relations", []):
            s, t, ty = local.get(r.get("source")), local.get(r.get("target")), r.get("type")
            if s and t and ty in ALLOWED_RELATIONS:
                relations.setdefault((s, t, ty), Relation(source=s, target=t, type=ty, source_doc=doc_id))
    return ExtractionResult(list(entities.values()), list(relations.values()))


def extract_from_text(doc_id: str, text: str) -> ExtractionResult:
    header = text.split("\n\n", 1)[0][:300]
    chunks = select_chunks(split_chunks(text))

    def run(chunk: str):
        prompt = f"Document ID: {doc_id}\nDocument: {header}\n\nText:\n{chunk}"
        try:
            return json.loads(_strip_code_fences(generate(prompt, system_instruction=EXTRACTION_SYSTEM_PROMPT))), None
        except ValueError as e:                      # unparsable JSON: skip this chunk only
            return None, e

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(chunks))) as ex:
        outs = list(ex.map(run, chunks))
    good = [o for o, _ in outs if o is not None]
    if not good:
        raise ValueError(f"all {len(chunks)} chunks failed for {doc_id}: {outs[0][1]}")
    if len(good) < len(outs):
        print(f"[warn] {doc_id}: {len(outs) - len(good)}/{len(outs)} chunks unparsable (skipped)")
    return _merge(doc_id, good)
