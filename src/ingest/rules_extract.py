"""Rule-based (NO API) extraction of `overturns`, `affirms`, and `distinguishes` relations.

Finds the opinion's OWN holdings, e.g.:
  overturns:     "Betts v. Brady should be overruled", "we now overrule Austin"
  affirms:       "we reaffirm ...", "decline to overrule ...", "... should not be overruled"
  distinguishes: "we distinguish ...", "... is clearly distinguishable"

Resolves the target against the corpus (full name, unique first party, or reporter
citation), and keeps the sentence as evidence.

Deliberately conservative (precision over recall): skips party arguments ("Brief for
Appellant ..."), questions and "whether ..." clauses, and targets not uniquely
resolved in the corpus.
"""
import re
from typing import Dict, List

from src.ingest.extract_entities import Entity, ExtractionResult, Relation
from src.ingest.resolve import normalize_name  # noqa: F401

VERB = re.compile(r"\b(overruled|overrule|overturned|overturn)\b", re.I)
PASSIVE_WORDS, ACTIVE_WORDS = {"overruled", "overturned"}, {"overrule", "overturn"}
ADV = r"(?:(?:and\s+now\s+is|hereby|now|expressly|therefore|also|thus|today)\s+)*"
PASSIVE_LEAD = re.compile(r"\b(?:be|is|are)\s+" + ADV + r"$", re.I)
ACTIVE_LEAD = re.compile(r"\bwe\s+(?:(?:now|today|hereby|expressly|therefore|also|thus|must|should|do|will|can|need)\s+)*$", re.I)

AFFIRM_ACTIVE = re.compile(
    r"\b(?:we\s+(?:now|today|hereby|expressly|therefore|also|thus)?\s*(?:reaffirm|adhere\s+to)|"
    r"(?:we\s+)?(?:decline|refuse)\s+to\s+(?:overrule|overturn))\b",
    re.I,
)
AFFIRM_PASSIVE = re.compile(
    r"\b(?:(?:is|are)\s+(?:hereby\s+)?reaffirmed|should\s+not\s+be\s+(?:overruled|overturned))\b",
    re.I,
)
DIST_ACTIVE = re.compile(r"\bwe\s+(?:(?:also|therefore|thus|readily|easily)\s+)?distinguish\b", re.I)
DIST_PASSIVE = re.compile(r"\b(?:is|are)\s+(?:(?:readily|clearly|plainly|easily)\s+)?distinguishable\b", re.I)

NEG = re.compile(r"\b(not|never|neither|nor|decline\w*|refus\w*|unwilling|cannot)\b|n't\b", re.I)
ARGUMENT = re.compile(r"\b(brief|argu\w*|contend\w*|urg(?:e|es|ed|ing)|asked|asks|plea|dissent\w*|claims?|alleges?|asserts?|insists?|said|wrote)\b", re.I)
BOUNDARY = re.compile(r"[.?!][\"”’')]*\s+(?=[A-Z])")
ABBREV = {"v", "vs", "no", "nos", "co", "inc", "corp", "ltd", "mr", "mrs", "ms", "dr", "ct", "cir", "dist", "ed",
          "st", "ex", "fed", "supp", "ann", "rep", "stat", "sec", "cl", "art", "amend", "jr", "sr", "rev", "app",
          "div", "dep", "dept", "assn", "bros", "comm", "bd"}
GENERIC = {"state", "people", "united states", "united", "commonwealth", "city", "county", "town", "board",
           "matter", "estate", "company", "railroad", "district", "federal", "national", "american", "united states v"}


def _in_open_quote(sent_pre: str) -> bool:
    """True when sent_pre opens a quotation that has not yet closed before the trigger verb."""
    if sent_pre.count("“") > sent_pre.count("”"):
        return True
    return sent_pre.count('"') % 2 == 1


def _is_boundary(text: str, m) -> bool:
    if m.group(0)[0] in "?!":
        return True
    w = re.search(r"(\w+)$", text[:m.start()])
    if not w:
        return False
    word = w.group(1)
    if word.isdigit():       # "3. Whether..." (list number at line start) is NOT a boundary; "in 1942. It" IS
        at_line_start = text[:w.start()].rsplit("\n", 1)[-1].strip() == ""
        return not (len(word) <= 2 and at_line_start)
    return len(word) > 1 and word.lower() not in ABBREV


def _last_boundary_end(text: str) -> int:
    end = 0
    for m in BOUNDARY.finditer(text):
        if _is_boundary(text, m):
            end = m.end()
    return end


def _first_boundary_start(text: str) -> int:
    for m in BOUNDARY.finditer(text):
        if _is_boundary(text, m):
            return m.start()
    return len(text)


def cite_regex(cite: str):
    m = re.match(r"^\s*(\d+)\s+(.+?)\s+(\d+)\s*$", cite or "")
    if not m:
        return None
    parts = re.findall(r"[A-Za-z0-9]+", m.group(2))
    return rf"\b{m.group(1)}\s+" + r"\.?\s?".join(re.escape(p) for p in parts) + rf"\.?\s+{m.group(3)}\b" if parts else None


class RuleExtractor:
    def __init__(self, nodes: Dict[str, dict], name_index: Dict[str, str], include_extra_treatments: bool = True):
        self.nodes, self.aliases, self.evidence = nodes, [], []
        self.treatment_evidence: List[dict] = []
        self.include_extra_treatments = include_extra_treatments
        for key, doc in name_index.items():
            if key in GENERIC or len(key) < 4:
                continue
            toks = key.split()
            pat = r"\b" + r"[\s.,]+".join(re.escape(t) for t in toks) + r"\b"
            self.aliases.append((re.compile(pat, re.I), doc, "name" if len(toks) > 1 else "short"))
        for doc, n in nodes.items():
            rx = cite_regex(n.get("cite", ""))
            if rx:
                self.aliases.append((re.compile(rx, re.I), doc, "cite"))

    def _mentions(self, window: str):
        found = []
        for rx, doc, kind in self.aliases:
            for m in rx.finditer(window):
                if kind == "short" and not window[m.start()].isupper():
                    continue                                   # "state"/"wolf" in lowercase is not a case
                found.append((m.start(), m.end(), doc))
        found.sort(key=lambda t: (t[0], -(t[1] - t[0])))        # longest match wins at each position
        out, last_end = [], -1
        for s, e, d in found:
            if s >= last_end:
                out.append((s, e, d))
                last_end = e
        return out

    def _add_match(self, doc_id: str, target: str, rel_type: str, text: str, m,
                   ents: List[Entity], rels: List[Relation], seen: set, target_ids: Dict[str, str]):
        if not target or target == doc_id:
            return
        snippet = re.sub(r"\s+", " ", text[max(0, m.start() - 140):m.end() + 40]).strip()
        rec = {"source": doc_id, "target": target, "rel_type": rel_type, "snippet": snippet}
        self.treatment_evidence.append(rec)
        if rel_type == "overturns":
            self.evidence.append({"source": doc_id, "target": target, "snippet": snippet})
        key = (doc_id, target, rel_type)
        if key in seen:
            return
        seen.add(key)
        if target not in target_ids:
            n = self.nodes[target]
            tid = f"t_{len(target_ids) + 1}"
            target_ids[target] = tid
            ents.append(Entity(tid, n["name"], "case", doc_id, n.get("cite", "")))
        rels.append(Relation("self", target_ids[target], rel_type, doc_id))

    def _scan_pattern(self, doc_id: str, text: str, rx: re.Pattern, kind: str, rel_type: str,
                      ents: List[Entity], rels: List[Relation], seen: set, target_ids: Dict[str, str],
                      allow_neg: bool = False):
        for m in rx.finditer(text):
            pre = text[max(0, m.start() - 400):m.start()]
            sent_pre = pre[_last_boundary_end(pre):]
            if (not allow_neg and NEG.search(sent_pre[-60:])) or re.search(r"\bwhether\b", sent_pre, re.I) or ARGUMENT.search(sent_pre) or _in_open_quote(sent_pre):
                continue
            post = text[m.end():m.end() + 300]
            if post.lstrip().startswith("?"):
                continue
            if kind == "passive":
                ms = self._mentions(sent_pre)
                target = ms[-1][2] if ms else None
            else:
                window = post[:_first_boundary_start(post)]
                ms = self._mentions(window)
                target = ms[0][2] if ms else None
            self._add_match(doc_id, target, rel_type, text, m, ents, rels, seen, target_ids)

    def extract(self, doc_id: str, text: str) -> ExtractionResult:
        lines = text.split("\n", 2)
        own_cite = lines[1].split(" (")[0].strip() if len(lines) > 1 else ""
        ents = [Entity("self", lines[0].strip(), "case", doc_id, own_cite)]
        rels, seen, target_ids = [], set(), {}
        for m in VERB.finditer(text):
            word = m.group(1).lower()
            pre = text[max(0, m.start() - 400):m.start()]
            sent_pre = pre[_last_boundary_end(pre):]
            if word in PASSIVE_WORDS and PASSIVE_LEAD.search(pre):
                kind = "passive"
            elif word in ACTIVE_WORDS and ACTIVE_LEAD.search(pre):
                kind = "active"
            else:
                continue
            if NEG.search(sent_pre[-60:]) or re.search(r"\bwhether\b", sent_pre, re.I) or ARGUMENT.search(sent_pre) or _in_open_quote(sent_pre):
                continue
            post = text[m.end():m.end() + 300]
            if post.lstrip().startswith("?"):
                continue
            if kind == "passive":
                ms = self._mentions(sent_pre)
                target = ms[-1][2] if ms else None
            else:
                window = post[:_first_boundary_start(post)]
                ms = self._mentions(window)
                target = ms[0][2] if ms else None
            self._add_match(doc_id, target, "overturns", text, m, ents, rels, seen, target_ids)

        if self.include_extra_treatments:
            self._scan_pattern(doc_id, text, AFFIRM_ACTIVE, "active", "affirms", ents, rels, seen, target_ids, allow_neg=True)
            self._scan_pattern(doc_id, text, AFFIRM_PASSIVE, "passive", "affirms", ents, rels, seen, target_ids, allow_neg=True)
            self._scan_pattern(doc_id, text, DIST_ACTIVE, "active", "distinguishes", ents, rels, seen, target_ids)
            self._scan_pattern(doc_id, text, DIST_PASSIVE, "passive", "distinguishes", ents, rels, seen, target_ids)

        return ExtractionResult(ents, rels)
