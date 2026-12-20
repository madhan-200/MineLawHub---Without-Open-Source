"""Regression tests for title questions, conversational scope and guarded fallback."""

import unittest

from fastapi.testclient import TestClient

from backend.answers import LANGS
from backend.library import LAWS
from backend.main import app
from backend.search_engine import SearchEngine


class ConversationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SearchEngine()
        cls.initial = cls.engine.chat("mining act 1952 na ena")["context"]

    def test_screenshots(self):
        for q, lang, fragment in [
            ("mining act 1952 na ena", "ta-Latn", "suranga thozhilaalargala"),
            ("can you tell about Mining Act 1952", "en", "protected people"),
        ]:
            answer = self.engine.chat(q, context=self.initial)
            self.assertEqual(answer["language"], lang)
            self.assertIn(fragment, answer["cards"][0]["summary"])
            self.assertIn("21 November 2025", answer["cards"][0]["warning"])
            self.assertIn(LAWS["mines-act"]["evidence"], answer["answer"])
            self.assertEqual(
                [c["number"] for c in answer["citations"]], ["1", "18", "31", "40"]
            )

    def test_every_edition_and_language(self):
        for key, law in LAWS.items():
            translations = set()
            for lang in LANGS:
                with self.subTest(key=key, lang=lang):
                    result = self.engine.chat(law["name"], language=lang)
                    self.assertEqual(result["intent"], "overview")
                    self.assertEqual(result["language"], lang)
                    card = result["cards"][0]
                    translations.add(card["summary"])
                    self.assertEqual(card["points"], [1, 2, 3])
                    for c in result["citations"]:
                        self.assertEqual(c["law_id"], key)
                        self.assertEqual(
                            self.engine.lookup[key + ":" + c["number"]].page, c["page"]
                        )
                    self.assertEqual(
                        self.engine.search(law["name"]), result["used_chunks"]
                    )
            self.assertEqual(len(translations), 4)

    def test_auto_language(self):
        for q, expected in [
            ("Explain Mining Act 1952 in hindi", "hi"),
            ("சுரங்கச் சட்டம் என்றால் என்ன?", "ta"),
            ("खान अधिनियम 1952 क्या है?", "hi"),
            ("Minning Act 1952-na enna bro", "ta-Latn"),
            ("Mines Act pathi sollunga", "ta-Latn"),
            ("Mines Act Tamil la sollu", "ta"),
        ]:
            with self.subTest(q=q):
                result = self.engine.chat(q)
                self.assertEqual(result["language"], expected)
                self.assertEqual(result["intent"], "overview")

    def test_follow_ups(self):
        for q, expected in [
            ("adhula working hours epdi?", ["31", "30"]),
            ("what about overtime?", ["33"]),
            ("section 40?", ["40"]),
            ("40", ["40"]),
            ("who does it apply to?", ["1", "3"]),
            ("adhula owner duties enna?", ["18"]),
        ]:
            with self.subTest(q=q):
                result = self.engine.chat(q, context=self.initial)
                self.assertEqual(
                    [c["law_id"] + ":" + c["number"] for c in result["citations"]],
                    ["mines-act:" + n for n in expected],
                )
        status = self.engine.chat("is it still valid?", context=self.initial)
        self.assertIn("OSH Code", status["answer"])
        self.assertEqual(status["status_law_id"], "mines-act")

    def test_scope_boundaries(self):
        for q in (
            "Mines Act 1953",
            "Mines Act latest news",
            "mining act 1952 crypto",
            "Mines Act section 999",
            "thank you",
        ):
            self.assertFalse(self.engine.chat(q, context=self.initial)["citations"], q)
        self.assertTrue(self.engine.chat("Section 40")["choices"])
        self.assertEqual(
            self.engine.chat("Mines Act 1953")["suggestions"], ["mines-act"]
        )
        self.assertEqual(
            self.engine.chat("summary", law_id="mmdr", context=self.initial)[
                "citations"
            ][0]["law_id"],
            "mmdr",
        )
        self.assertFalse(self.engine.chat("Mines Act", law_id="mmdr")["cards"])
        self.assertEqual(
            self.engine.chat("OSH 70", context=self.initial)["citations"][0]["law_id"],
            "osh",
        )
        self.assertEqual(
            self.engine.chat(
                "What is the minimum age to work in a mine?", context=self.initial
            )["citations"][0]["law_id"],
            "osh",
        )
        self.assertEqual(self.engine.chat("Mining law in India")["intent"], "clarify")
        self.assertEqual(
            self.engine.chat("What is the latest DGMS circular?", context=self.initial)[
                "intent"
            ],
            "current_law",
        )

    def test_two_documents(self):
        result = self.engine.chat("Difference between MMDR Act and the Mines Act 1952")
        self.assertNotIn("context", result)
        self.assertEqual([c["citation"] for c in result["cards"]], [0, 4])
        for card in result["cards"]:
            self.assertEqual(
                len(
                    {
                        result["citations"][i]["law_id"]
                        for i in [card["citation"], *card["points"]]
                    }
                ),
                1,
            )

    def test_context_api(self):
        with TestClient(app) as client:

            def post(query, ctx):
                return client.post("/api/chat", json={"query": query, "context": ctx})

            result = post("section 40", self.initial).json()
            self.assertEqual(result["language"], "ta-Latn")
            translated = post("Tamil la sollu", result["context"]).json()
            self.assertIn("வயது", translated["cards"][0]["summary"])
            self.assertEqual(translated["citations"], result["citations"])
            for field, value in [
                ("law_id", "not-in-library"),
                ("transcript", "text"),
                ("number", "13/1"),
                ("language", "zz"),
            ]:
                self.assertEqual(
                    post("section 40", {**self.initial, field: value}).status_code, 422
                )
