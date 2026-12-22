"""Build the benchmark questions from VERIFIED overruling pairs + the CAP citation graph.

    python -m src.eval.make_questions               # 1st run: writes data/benchmark/gold_pairs.json to review
    ... set "verified": true for every pair whose overruling you confirmed in the opinion text ...
    python -m src.eval.make_questions               # builds data/benchmark/questions.json
    python -m src.eval.make_questions --accept-all  # skip the review (not recommended)

You can add a pair by hand to gold_pairs.json (e.g. one the rules missed) as
{"overruling": "<doc_id>", "overruled": "<doc_id>", "verified": true}.

Per pair: 4 one-hop questions asking about the overruling (different wordings) and one
TWO-hop question that starts from the OVERRULING case and needs the overruled case's own
citations: it is answerable only by following overruling -> overruled -> its citations.
Gold evidence is a list of groups; a question is answered when EVERY group has at least one
of its alternative facts retrieved. Facts are ["rel", source_id, target_id, rel_type].
"""
import argparse
import json
from pathlib import Path

BENCH = Path("data/benchmark")


def short_name(name: str) -> str:
    return name.split(" v. ")[0].strip()


def build_questions(pairs, nodes, edges):
    qs = []
    for p in pairs:
        if not p.get("verified"):
            continue
        z, y = p["overruling"], p["overruled"]
        if z not in nodes or y not in nodes:
            print(f"[warn] pair {z} -> {y}: a case is missing from the corpus; skipped")
            continue
        zn, yn = nodes[z]["name"], nodes[y]["name"]
        ov = ["rel", f"case::{z}", f"case::{y}", "overturns"]
        cites_y = [["rel", f"case::{y}", f"case::{e['target']}", "cites"] for e in edges if e["source"] == y]
        base = f"{z}__{y}"
        templates = [
            ("direct", f"Was {yn} ever overruled?"),
            ("which", f"Which case overruled {yn}?"),
            ("vague", f"Is {yn} still good law?"),
            ("short", f"Was {short_name(yn)} overruled?"),
        ]
        for qtype, text in templates:
            qs.append({"id": f"{base}__{qtype}", "type": qtype, "question": text, "gold": [[ov]]})
        if cites_y:
            qs.append({"id": f"{base}__2hop", "type": "2hop",
                       "question": f"What authorities did the case overruled by {zn} rely on?",
                       "gold": [[ov], cites_y]})
        else:
            print(f"[warn] {yn} has no cited cases inside the corpus; no 2-hop question for this pair")
    return qs


def build_control_questions(pairs, nodes):
    """Build negative/control questions for prominent corpus cases that were NOT overruled."""
    overruled_ids = {p["overruled"] for p in pairs}
    lp_path = BENCH / "landmark_pairs.json"
    if lp_path.exists():
        overruled_ids.update(p["overruled"] for p in json.loads(lp_path.read_text(encoding="utf-8")))
    # Prefer overruling landmark cases (adversarial directionality test!) + Brown + high-citation cases
    candidates = [p["overruling"] for p in pairs if p.get("verified")] + ["us_347_0483-01", "us_118_0356-01", "us_435_0765-01"]
    seen, qs = set(), []
    for doc_id in candidates:
        if doc_id in seen or doc_id in overruled_ids or doc_id not in nodes:
            continue
        seen.add(doc_id)
        name = nodes[doc_id]["name"]
        qs.append({
            "id": f"{doc_id}__control",
            "type": "control",
            "target_id": f"case::{doc_id}",
            "question": f"Was {name} ever overruled?",
            "gold": [],
        })
        if len(qs) >= 5:
            break
    return qs


def build_hard_2hop_questions(pairs, nodes, edges):
    """Genuine 2-hop questions: cites-chains (A -> B -> C) + overruling-citation chains for seed-budget=1."""
    qs = []
    for p in pairs:
        if not p.get("verified"):
            continue
        z, y = p["overruling"], p["overruled"]
        if z not in nodes or y not in nodes:
            continue
        zn = nodes[z]["name"]
        ov = ["rel", f"case::{z}", f"case::{y}", "overturns"]
        cites_y = [["rel", f"case::{y}", f"case::{e['target']}", "cites"] for e in edges if e["source"] == y]
        if cites_y:
            qs.append({
                "id": f"{z}__{y}__hard2hop",
                "type": "hard2hop",
                "question": f"What authorities did the case overruled by {zn} rely on?",
                "gold": [[ov], cites_y],
            })
    return qs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="data/raw/_graph.json")
    ap.add_argument("--accept-all", action="store_true")
    ap.add_argument("--with-control", action="store_true", help="Also write questions_with_control.json (20 + 5 control)")
    ap.add_argument("--hard-2hop", action="store_true", help="Also write questions_hard_2hop.json (for --top-k-seed 1 eval)")
    args = ap.parse_args(argv)

    gold_path = BENCH / "gold_pairs.json"
    pairs = json.loads(gold_path.read_text(encoding="utf-8")) if gold_path.exists() else []
    known = {(p["overruling"], p["overruled"]) for p in pairs}
    ev_path = BENCH / "overrule_evidence.json"
    if ev_path.exists():
        for e in json.loads(ev_path.read_text(encoding="utf-8")):
            if (e["source"], e["target"]) not in known:
                known.add((e["source"], e["target"]))
                pairs.append({"overruling": e["source"], "overruled": e["target"], "verified": False,
                              "evidence": e["snippet"]})
    if args.accept_all:
        for p in pairs:
            p["verified"] = True
    BENCH.mkdir(parents=True, exist_ok=True)
    gold_path.write_text(json.dumps(pairs, indent=1), encoding="utf-8")

    if not any(p.get("verified") for p in pairs):
        print(f"Wrote {gold_path} with {len(pairs)} candidate pair(s). Read each 'evidence' sentence, set "
              f'"verified": true for the ones that are the COURT\'s own overruling, then run this again.')
        for p in pairs:
            print(f"  {p['overruling']} -> {p['overruled']}\n      \"...{p.get('evidence', '')}...\"")
        return 1

    g = json.loads(Path(args.graph).read_text(encoding="utf-8"))
    nodes = {n["doc_id"]: n for n in g["nodes"]}
    qs = build_questions(pairs, nodes, g["edges"])
    (BENCH / "questions.json").write_text(json.dumps(qs, indent=1), encoding="utf-8")
    by = {}
    for q in qs:
        by[q["type"]] = by.get(q["type"], 0) + 1
    print(f"Wrote {len(qs)} questions from {sum(1 for p in pairs if p.get('verified'))} verified pair(s): {by}")

    if args.with_control:
        ctrl = build_control_questions(pairs, nodes)
        all_qs = qs + ctrl
        (BENCH / "questions_with_control.json").write_text(json.dumps(all_qs, indent=1), encoding="utf-8")
        print(f"Wrote {len(all_qs)} questions (including {len(ctrl)} control) to {BENCH / 'questions_with_control.json'}")

    if args.hard_2hop:
        hqs = build_hard_2hop_questions(pairs, nodes, g["edges"])
        (BENCH / "questions_hard_2hop.json").write_text(json.dumps(hqs, indent=1), encoding="utf-8")
        print(f"Wrote {len(hqs)} harder 2-hop questions to {BENCH / 'questions_hard_2hop.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
