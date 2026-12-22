"""Fetch a CONNECTED slice of U.S. case law from the Caselaw Access Project
(CAP) static files: no API key, no signup, plain HTTPS, standard library only.

How it works
  1. Start from seed cases (default: five landmark overruling pairs, e.g.
     Gideon v. Wainwright / Betts v. Brady).
  2. Snowball: follow each case's `cites_to` links (CAP already resolved them to
     case paths) to pull in the cases it cites, up to --max-cases.
  3. Write one .txt per case (feeds src.ingest.embed_and_load unchanged) plus
     data/raw/_graph.json: the GOLD citation graph among the fetched cases,
     taken from CAP metadata, not from an LLM.

    python -m src.corpus.fetch_cap --max-cases 120
    python -m src.corpus.fetch_cap --seed "372 U.S. 335" --seed "316 U.S. 455" --hops 2

Layout assumed (verified from a LIL-hosted CAP demo mirror, NOT yet against
production): {base}/{reporter}/{volume}/CasesMetadata.json and
{base}/{reporter}/{volume}/cases/{page}-{ordinal}.json. The pre-flight check
tells you clearly if the base URL is wrong; change it with --base-url.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path

DEFAULT_BASE = "https://static.case.law"
UA = {"User-Agent": "legal-vgfusion-research/0.1 (academic project)"}

# (overruling cite, overruled cite, note). Treatment labels here are public
# legal knowledge, NOT verified by this script: confirm each against the
# opinion text (try: findstr /i overrul data\raw\*.txt) before using as gold.
LANDMARK_PAIRS = [
    ("372 U.S. 335", "316 U.S. 455", "Gideon v. Wainwright overruled Betts v. Brady"),
    ("539 U.S. 558", "478 U.S. 186", "Lawrence v. Texas overruled Bowers v. Hardwick"),
    ("558 U.S. 310", "494 U.S. 652", "Citizens United v. FEC overruled Austin v. Michigan Chamber of Commerce"),
    ("367 U.S. 643", "338 U.S. 25", "Mapp v. Ohio overruled Wolf v. Colorado (exclusionary rule, as applied to states)"),
    ("347 U.S. 483", "163 U.S. 537", "Brown v. Board of Education repudiated Plessy v. Ferguson in public education"),
]
CITE_RE = re.compile(r"^\s*(\d+)\s+U\.\s?S\.\s+(\d+)\s*$")


def get_json(url, retries=3, delay=0.25):
    """GET a JSON document. Returns None on 404; retries transient failures."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            time.sleep(delay)  # be polite to the host
            return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise


def case_url(base, path):
    parts = path.strip("/").split("/")
    if len(parts) != 3:
        return None
    reporter, volume, name = (urllib.parse.quote(p) for p in parts)
    return f"{base}/{reporter}/{volume}/cases/{name}.json"


def doc_id(path):
    raw = "_".join(path.strip("/").split("/"))           # /us/347/0483-01 -> us_347_0483-01
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw)


def resolve_seed(cite, base):
    """'347 U.S. 483' -> '/us/347/0483-01' via the volume's CasesMetadata.json."""
    m = CITE_RE.match(cite)
    if not m:
        return None
    vol, page = m.group(1), int(m.group(2))
    meta = get_json(f"{base}/us/{vol}/CasesMetadata.json")
    if isinstance(meta, dict):
        meta = meta.get("results") or meta.get("cases") or []
    for c in meta or []:
        try:
            first = int(str(c.get("first_page", "")).strip())
        except ValueError:
            continue
        if first == page:
            return f"/us/{vol}/{c.get('file_name') or f'{page:04d}-01'}"
    return None


def snowball(seed_paths, base, max_cases, per_case, hops):
    """BFS over cites_to links. Seeds are always fetched before neighbours."""
    fetched, queued = {}, set(seed_paths)
    queue = deque((p, 0) for p in seed_paths)
    while queue and len(fetched) < max_cases:
        path, depth = queue.popleft()
        url = case_url(base, path)
        if not url:
            print(f"[warn] skipping malformed path {path!r}")
            continue
        try:
            case = get_json(url)
        except Exception as e:
            print(f"[warn] failed {path}: {type(e).__name__}: {e}")
            continue
        if not case:
            print(f"[warn] could not fetch {path}")
            continue
        fetched[path] = case
        if depth >= hops:
            continue
        added = 0
        for ct in case.get("cites_to") or []:
            for p in ct.get("case_paths") or []:
                if p not in queued and added < per_case:
                    queued.add(p)
                    queue.append((p, depth + 1))
                    added += 1
    return fetched


def opinion_text(case):
    body = case.get("casebody") or {}
    parts = [o["text"].strip() for o in (body.get("opinions") or [])
             if isinstance(o, dict) and o.get("text")]
    if not parts and isinstance(body.get("data"), str):
        parts = [body["data"].strip()]
    return (body.get("head_matter") or "").strip(), "\n\n".join(parts)


def primary_cite(case):
    cites = case.get("citations") or []
    for c in cites:
        if isinstance(c, dict) and c.get("type") == "official":
            return c.get("cite", "")
    return cites[0].get("cite", "") if cites and isinstance(cites[0], dict) else ""


def write_corpus(fetched, out_dir, bench_dir, resolved_pairs, max_chars=0):
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes, written = [], {}
    for path, case in fetched.items():
        head, text = opinion_text(case)
        if not text:
            print(f"[warn] no opinion text for {path}; skipped (keys: {sorted(case)[:8]})")
            continue
        name = case.get("name_abbreviation") or case.get("name") or path
        cite = primary_cite(case)
        court = (case.get("court") or {}).get("name", "")
        body = (head + "\n\n" if head else "") + text
        if max_chars:
            body = body[:max_chars]
        (out_dir / f"{doc_id(path)}.txt").write_text(
            f"{name}\n{cite} ({case.get('decision_date', '')}) {court}\n\n{body}", encoding="utf-8")
        written[path] = doc_id(path)
        nodes.append({"doc_id": doc_id(path), "name": name, "cite": cite,
                      "date": case.get("decision_date", ""), "path": path})
    edges = []
    for path, case in fetched.items():
        if path not in written:
            continue
        seen = set()
        for ct in case.get("cites_to") or []:
            for p in ct.get("case_paths") or []:
                if p in written and p != path and p not in seen:
                    seen.add(p)
                    edges.append({"source": written[path], "target": written[p]})
    (out_dir / "_graph.json").write_text(json.dumps({"nodes": nodes, "edges": edges}, indent=1), encoding="utf-8")

    bench_dir.mkdir(parents=True, exist_ok=True)
    pairs = [{"overruling": written[a], "overruled": written[b], "note": note, "verified": False}
             for a, b, note in resolved_pairs if a in written and b in written]
    (bench_dir / "landmark_pairs.json").write_text(json.dumps(pairs, indent=1), encoding="utf-8")
    return len(nodes), len(edges), len(pairs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--bench-dir", default="data/benchmark")
    ap.add_argument("--max-cases", type=int, default=120)
    ap.add_argument("--per-case", type=int, default=8, help="max cited cases followed per case")
    ap.add_argument("--hops", type=int, default=1)
    ap.add_argument("--seed", action="append", help='e.g. "347 U.S. 483" (repeatable)')
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--max-chars", type=int, default=0, help="truncate opinions (0 = keep full text)")
    args = ap.parse_args(argv)
    base = args.base_url.rstrip("/")

    err = None
    try:
        ok = get_json(f"{base}/us/347/CasesMetadata.json") is not None
    except Exception as e:
        ok, err = False, e
    if not ok:
        print(f"[!] Could not read {base}/us/347/CasesMetadata.json"
              f"{f' ({type(err).__name__}: {err})' if err else ' (HTTP 404)'}\n"
              f"    Open that URL in a browser. If it loads, send me the error shown here; if it 404s,\n"
              f"    find the real URL pattern and re-run with --base-url (or tell me and I'll adapt).")
        return 1

    pairs = LANDMARK_PAIRS
    seeds = args.seed or [c for a, b, _ in pairs for c in (a, b)]
    seed_paths, seed_map = [], {}
    for cite in seeds:
        p = resolve_seed(cite, base)
        print(f"seed {cite:14s} -> {p or 'NOT FOUND (skipping)'}")
        if p:
            seed_paths.append(p)
            seed_map[cite] = p
    if not seed_paths:
        print("[!] No seed resolved; nothing to fetch.")
        return 1

    fetched = snowball(seed_paths, base, args.max_cases, args.per_case, args.hops)
    resolved = [(seed_map.get(a), seed_map.get(b), n) for a, b, n in pairs]
    n, e, k = write_corpus(fetched, Path(args.out), Path(args.bench_dir), resolved, args.max_chars)
    print(f"\nWrote {n} cases and {e} citation edges to {args.out} (graph: {args.out}/_graph.json)")
    print(f"Landmark pairs with both cases present: {k} ({args.bench_dir}/landmark_pairs.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
