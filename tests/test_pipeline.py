import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.baselines.naive_rag import chunk_schema, load_landmark_docs, score_chunks
from src.baselines.two_store_hybrid import _sql_expand_one_hop, _sql_fetch_entities
from src.corpus.fetch_cap import case_url, doc_id
from src.eval.run_eval import extractive_answer, group_score
from src.ingest.embed_and_load import load_corpus_graph
from src.ingest.rules_extract import RuleExtractor
from src.retrieval.rerank import rerank_items
from src.retrieval.subgraph_expansion import CandidateEntity, CandidateRelation, ExpansionResult
from src.viz.build_viz import render_html


class ProjectPipelineTests(unittest.TestCase):
    def test_questions_files_exist_and_counts(self):
        q20 = json.loads(Path("data/benchmark/questions.json").read_text(encoding="utf-8"))
        q25 = json.loads(Path("data/benchmark/questions_with_control.json").read_text(encoding="utf-8"))
        qh = json.loads(Path("data/benchmark/questions_hard_2hop.json").read_text(encoding="utf-8"))
        self.assertEqual(len(q20), 20)
        self.assertEqual(len(q25), 25)
        self.assertEqual(sum(1 for q in q25 if q["type"] == "control"), 5)
        self.assertEqual(len(qh), 4)

    def test_hop_aware_rerank_diversifies_sources(self):
        exp = ExpansionResult(
            entities=[
                CandidateEntity("case::gideon", "Gideon v. Wainwright", "case", "g", 0),
                CandidateEntity("case::betts", "Betts v. Brady", "case", "b", 1),
                CandidateEntity("case::gomez", "State v. Gomez", "case", "sg", 2),
            ],
            relations=[
                CandidateRelation("case::gideon", "case::betts", "overturns", "g", 0),
                CandidateRelation("case::gideon", "case::a", "cites", "g", 1),
                CandidateRelation("case::gideon", "case::b", "cites", "g", 1),
                CandidateRelation("case::gideon", "case::c", "cites", "g", 1),
                CandidateRelation("case::gideon", "case::d", "cites", "g", 1),
                CandidateRelation("case::gideon", "case::e", "cites", "g", 1),
                CandidateRelation("case::betts", "case::gomez", "cites", "b", 2),
            ],
            query_vec=[1.0, 0.0],
        )

        def mock_emb(texts):
            out = []
            for t in texts:
                if "overturns" in t:
                    out.append([0.99, 0.0])
                elif "Gideon v. Wainwright --cites-->" in t:
                    out.append([0.95, 0.0])
                elif "Betts v. Brady --cites-->" in t:
                    out.append([0.85, 0.0])
                else:
                    out.append([0.50, 0.0])
            return out

        flat = [k for _, k in rerank_items("q", exp, top_n=5, mode="embedding", embedder=mock_emb)]
        hop = [k for _, k in rerank_items("q", exp, top_n=5, mode="hop_aware", embedder=mock_emb)]
        self.assertNotIn(("rel", "case::betts", "case::gomez", "cites"), flat)
        self.assertIn(("rel", "case::gideon", "case::betts", "overturns"), hop)
        self.assertIn(("rel", "case::betts", "case::gomez", "cites"), hop)

    def test_control_and_extractive_answer(self):
        ctrl_q = {
            "id": "us_372_0335-01__control",
            "type": "control",
            "target_id": "case::us_372_0335-01",
            "question": "Was Gideon v. Wainwright ever overruled?",
            "gold": [],
        }
        keys_ok = {("rel", "case::us_372_0335-01", "case::us_316_0455-01", "overturns")}
        ok, rec = group_score(ctrl_q["gold"], keys_ok, q=ctrl_q)
        self.assertTrue(ok)
        self.assertEqual(rec, 1.0)
        ans, ans_ok = extractive_answer(ctrl_q, [("txt", k) for k in keys_ok], lambda x: x)
        self.assertTrue(ans_ok)
        self.assertIn("No overruling", ans)

        keys_bad = {("rel", "case::other", "case::us_372_0335-01", "overturns")}
        ok_bad, _ = group_score(ctrl_q["gold"], keys_bad, q=ctrl_q)
        self.assertFalse(ok_bad)

    def test_naive_rag_scoring_and_schema(self):
        self.assertEqual(len(chunk_schema().fields), 6)
        self.assertEqual(len(load_landmark_docs()), 10)
        nodes = {
            "us_372_0335-01": {"name": "Gideon v. Wainwright", "cite": "372 U.S. 335"},
            "us_316_0455-01": {"name": "Betts v. Brady", "cite": "316 U.S. 455"},
        }
        q = {"id": "q1", "type": "direct", "gold": [[["rel", "case::us_372_0335-01", "case::us_316_0455-01", "overturns"]]]}
        hits_pass = [{"doc_id": "us_372_0335-01", "text": "We conclude that Betts v. Brady should be overruled."}]
        self.assertEqual(score_chunks(q, hits_pass, nodes), (True, True))
        hits_doc_only = [{"doc_id": "us_372_0335-01", "text": "The Sixth Amendment guarantees counsel."}]
        self.assertEqual(score_chunks(q, hits_doc_only, nodes), (True, False))

    def test_two_store_sqlite_queries(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "test.db"
            conn = sqlite3.connect(str(db))
            conn.executescript("""
                CREATE TABLE entities (entity_id TEXT PRIMARY KEY, name TEXT, type TEXT, source_doc TEXT);
                CREATE TABLE relations (source_id TEXT, target_id TEXT, rel_type TEXT, source_doc TEXT);
                INSERT INTO entities VALUES ('case::a', 'Case A', 'case', 'a'), ('case::b', 'Case B', 'case', 'b');
                INSERT INTO relations VALUES ('case::a', 'case::b', 'overturns', 'a');
            """)
            rels = _sql_expand_one_hop(conn, {"case::a"})
            ents = _sql_fetch_entities(conn, {"case::b"})
            conn.close()
            self.assertEqual(len(rels), 1)
            self.assertEqual(rels[0]["rel_type"], "overturns")
            self.assertEqual(ents[0]["name"], "Case B")

    def test_expanded_rules_and_quote_filter(self):
        nodes = {
            "a": {"name": "Case A v. Alpha", "cite": "100 U.S. 1"},
            "b": {"name": "Case B v. Beta", "cite": "200 U.S. 2"},
            "c": {"name": "Case C v. Gamma", "cite": "300 U.S. 3"},
            "d": {"name": "Case D v. Delta", "cite": "400 U.S. 4"},
        }
        ni = {"case b v beta": "b", "case c v gamma": "c", "case d v delta": "d"}
        rx = RuleExtractor(nodes, ni)
        txt = (
            "Case A v. Alpha\n100 U.S. 1 (1990) Supreme Court\n\n"
            "We reaffirm Case B v. Beta.\n"
            "We distinguish Case C v. Gamma.\n"
            'In answer to a plea that we overturn Case D v. Delta, Justice X said: "Case D v. Delta should not be overruled."\n'
        )
        res = rx.extract("a", txt)
        rel_types = {r.type for r in res.relations}
        self.assertIn("affirms", rel_types)
        self.assertIn("distinguishes", rel_types)
        self.assertNotIn("overturns", rel_types)

    def test_fetch_cap_url_quoting_and_viz_escape(self):
        self.assertEqual(
            case_url("https://static.case.law", "/cal-app-2d/161/Supp. 860-01"),
            "https://static.case.law/cal-app-2d/161/cases/Supp.%20860-01.json",
        )
        self.assertEqual(doc_id("/cal-app-2d/161/Supp. 860-01"), "cal-app-2d_161_Supp._860-01")
        html = render_html({
            "nodes": [{"id": "x", "name": "</script><script>alert(1)</script>", "type": "case", "docs": "x", "deg": 1}],
            "edges": [], "systems": [], "questions": [],
        })
        self.assertNotIn("</script><script>alert", html)
        self.assertIn("URLSearchParams", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
