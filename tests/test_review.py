import unittest

from fastapi.testclient import TestClient

from backend.answers import GUIDES, NOTES
from backend.library import LAWS, SOURCES, load_library
from backend.main import app
from backend.search_engine import SearchEngine
from scripts.review_feedback import totals


class ReviewTests(unittest.TestCase):
    def test_approved_only(self):
        self.assertEqual(set(SOURCES["approved"]), {"osh", "central"})
        self.assertEqual(len(load_library()), 1109)
        self.assertEqual(len(SOURCES["pending"]), 25)
        self.assertEqual({p.law_id for p in load_library()}, set(LAWS))
        self.assertFalse(
            {p["url"] for p in SOURCES["pending"]}
            & {s["source"] for s in LAWS.values() if s["source_kind"] == "Official PDF"}
        )
        for law in LAWS.values():
            self.assertTrue(law["source"].startswith("https://"))
            self.assertEqual(len(law["sha256"]), 64)

    def test_safe_feedback(self):
        with TestClient(app) as client:
            data = {
                "rating": "unclear",
                "language": "ta",
                "law_id": "osh",
                "number": "70",
            }
            self.assertEqual(client.post("/api/feedback", json=data).status_code, 200)
            for extra in [
                {"question": "unexpected"},
                {"rating": "invalid"},
                {"number": "999"},
            ]:
                self.assertEqual(
                    client.post("/api/feedback", json={**data, **extra}).status_code,
                    422,
                )
            self.assertEqual(
                client.get("/api/sources").json()["approved"], SOURCES["approved"]
            )
        self.assertEqual(
            sum(
                totals(
                    [
                        "other",
                        "MLH_FEEDBACK {}",
                        'MLH_FEEDBACK {"rating":"missing","language":"hi"}',
                    ]
                ).values()
            ),
            1,
        )

    def test_guides_and_languages(self):
        engine = SearchEngine()
        self.assertFalse((set(GUIDES) | set(NOTES)) - set(engine.lookup))
        for language, phrase in [
            ("ta", "வயது"),
            ("hi", "आयु"),
            ("ta-Latn", "vayasu"),
            ("en", "age"),
        ]:
            with self.subTest(language=language):
                card = engine.chat("OSH Code section 70", language=language)["cards"][0]
                self.assertIn(phrase, card["summary"] + card["qualification"])
                self.assertIn("16", card["qualification"])
        self.assertTrue(engine.chat("Section 9")["choices"])
        self.assertFalse(engine.chat("Mines Act Section 40", law_id="mmdr")["cards"])
        self.assertFalse(engine.chat("What is the latest circular?")["cards"])
        self.assertTrue(
            engine.chat("Mines Act Section 30")["cards"][0]["qualification"]
        )
