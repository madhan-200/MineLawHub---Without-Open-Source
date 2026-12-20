import os
import unittest

from fastapi.testclient import TestClient

from backend.library import LAWS
from backend.main import app
from backend.train_bpe_tokenizer import BPETokenizer


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = cls.enterClassContext(TestClient(app))

    def chat(self, query, **data):
        response = self.api.post("/api/chat", json={"query": query, **data})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_real_citations_across_all_documents(self):
        for query, source, section, page in [
            ("What is Section 40 of the Mines Act?", "mines-act", "40", 17),
            ("Coal Mines Regulation 44", "coal", "44", 181),
            ("Section 9 under MMDR", "mmdr", "9", 9),
            ("MCDR rule 45", "mcdr", "45", 22),
            ("Mines Rules rule 29b", "mines-rules", "29B", 5),
            ("Metalliferous Regulation 131", "metalliferous", "131", 85),
        ]:
            with self.subTest(query=query):
                result = self.chat(query)
                c = result["citations"][0]
                self.assertEqual(
                    (c["law_id"], c["number"], c["page"]), (source, section, page)
                )
                self.assertIn(result["used_chunks"][0]["text"], result["answer"])

    def test_all_featured_references_and_pdf_files(self):
        total = 0
        for law_id, law in LAWS.items():
            with self.subTest(law=law_id):
                path = f"/api/laws/{law_id}"
                sections = self.api.get(path + "/provisions").json()
                total += len(sections)
                numbers = {p["number"] for p in sections}
                self.assertTrue(set(law["topics"]) <= numbers)
                self.assertEqual(len(numbers), len(sections))
                self.assertTrue(
                    all(
                        law["pages"][0] <= p["page"] <= law["pages"][1]
                        for p in sections
                    )
                )
                if law.get("external"):
                    redirect = self.api.get(path + "/pdf", follow_redirects=False)
                    self.assertEqual(redirect.status_code, 307)
                    self.assertEqual(redirect.headers["location"], law["source"])
                    continue
                response = self.api.get(path + "/pdf", headers={"Range": "bytes=0-3"})
                self.assertEqual(response.content, b"%PDF")
                self.assertEqual(response.status_code, 206)
        self.assertEqual(
            total, self.api.get("/stats").json()["database"]["total_documents"]
        )

    def test_topic_search(self):
        for query, expected in [
            ("What is the minimum age to work in a mine?", ("osh", "70")),
            (
                "What are the working hours below ground under the Mines Act?",
                ("mines-act", "31"),
            ),
            ("Which shifts are night shifts?", ("osh", "28")),
            ("What are the duties of a safety officer in coal mines?", ("coal", "44")),
            ("What are the ventilation requirements for coal mines?", ("coal", "153")),
            ("What does the MMDR Act say about mining lease royalties?", ("mmdr", "9")),
            ("MCDR mine closure plan", ("mcdr", "22")),
        ]:
            with self.subTest(query=query):
                c = self.chat(query)["citations"][0]
                self.assertEqual((c["law_id"], c["number"]), expected)

    def test_scope_and_no_fabricated_citations(self):
        self.assertEqual(
            self.chat("Section 9", law_id="mmdr")["citations"][0]["law_id"], "mmdr"
        )
        for query in [
            "Section 999",
            "What is the capital of France?",
            "Mines Act Section 40",
            "Which law is in force today?",
            "latest DGMS circulars",
            "Hello!",
        ]:
            self.assertEqual(self.chat(query, law_id="mmdr")["citations"], [])
        self.assertEqual(self.chat("Hi")["intent"], "general_query")
        self.assertEqual(self.chat("Current rules")["intent"], "current_law")
        self.assertEqual(self.chat("overtime")["intent"], "static_law")

    def test_validation_and_legacy_endpoints(self):
        for data in (
            {"query": "  "},
            {"query": "x" * 601},
            {"query": "hello", "law_id": "other"},
        ):
            self.assertEqual(self.api.post("/chat", json=data).status_code, 422)
        self.assertEqual(self.api.get("/api/laws/unknown/pdf").status_code, 404)
        for limit in (0, 11):
            response = self.api.post(
                "/embed-search", json={"query": "hours", "top_k": limit}
            )
            self.assertEqual(response.status_code, 422)
        self.assertTrue(
            self.api.post("/chat", json={"query": "Section 40"}).json()["choices"]
        )
        self.assertTrue(self.chat("Mines Act Section 40")["citations"])
        result = self.api.post(
            "/embed-search", json={"query": "mine safety", "top_k": 2}
        )
        self.assertEqual(result.json()["total"], 2)
        self.assertEqual(
            self.api.get("/health").json()["mode"], os.getenv("MINELAW_MODE", "hybrid")
        )

    def test_ocr_boundaries(self):
        by_id = {(p.law_id, p.number): p.text for p in app.state.engine.entries}
        self.assertNotIn("Winding of material", by_id["metalliferous", "85"])
        self.assertNotIn("CONVENTIONS FOR PREPARING", by_id["coal", "260"])
        self.assertNotIn("Transitory provision", by_id["mines-act", "88"])

    def test_tokenizer_preserves_merge_priority(self):
        tokenizer = BPETokenizer(merges=[("a", "b"), ("b", "c"), ("ab", "c")])
        self.assertEqual(tokenizer._apply_merges(list("abcabc")), ["abc", "abc"])

    @unittest.skipIf(os.getenv("MINELAW_MODE") == "lexical", "Requires PyTorch")
    def test_custom_weights(self):
        models = app.state.engine.client
        self.assertEqual(len(models.get_embedding("ventilation")), 256)
        self.assertEqual(models.vectors.shape[0], len(app.state.engine.entries))
        self.assertIsInstance(
            models.generate_with_transformer("mines", "short title"), str
        )
