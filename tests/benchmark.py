"""Repeatable regression tests, not a blind estimate of legal accuracy."""

from collections import Counter
from pathlib import Path

from backend.custom_client import CustomClient
from backend.search_engine import SearchEngine

ROOT = Path(__file__).parent
PREFIX = {
    "osh": "OSH Code section",
    "central": "Central Rules rule",
    "coal": "CMR regulation",
    "mmdr": "MMDR Section",
    "mcdr": "MCDR Rule",
    "metalliferous": "Metalliferous regulation",
}
PREFIX.update({"mines-act": "Mines Act sec.", "mines-rules": "Mines Rules rule"})


def cases():
    for row in (ROOT / "anchors.txt").read_text().splitlines():
        source, *pins = row.split()
        for pin in pins:
            number, page = pin.split("@")
            yield (
                "reference",
                PREFIX[source] + " " + number,
                source + ":" + number,
                int(page),
            )
    for row in (ROOT / "topics.txt").read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        expected, *questions = row.split("|")
        for q in questions:
            category = (
                "overview"
                if expected.startswith("overview/")
                else "topic"
                if ":" in expected
                else "handling"
            )
            yield category, q, expected, None


def run():
    engine = SearchEngine(CustomClient())
    seen, passed, total = set(), Counter(), Counter()
    for category, q, expected, page in cases():
        assert q not in seen, q
        seen.add(q)
        total[category] += 1
        response = engine.chat(q)
        citations = response["citations"]
        ids = [c["law_id"] + ":" + c["number"] for c in citations]
        if category == "overview":
            key = expected.split("/")[1]
            ok = (
                response["intent"] == "overview"
                and len(ids) == 4
                and ids[0] == key + ":1"
                and all(i.startswith(key + ":") for i in ids)
                and bool(response["cards"][0]["summary"])
            )
        elif expected == "none":
            ok = not ids and not response["choices"]
        elif expected in ("clarify", "current_law"):
            ok = (
                not ids
                and response["intent"] == expected
                and (expected != "clarify" or len(response["choices"]) > 1)
            )
        elif "+" in expected:
            ok = set(expected.split("+")) == set(ids) and len(response["cards"]) == len(
                ids
            )
        else:
            ok = bool(
                ids
                and ids[0] == expected
                and (not page or citations[0]["page"] == page)
            )
        for card in response["cards"]:
            linked = engine.lookup[ids[card["citation"]]]
            ok &= card["quote"].strip("… ") in linked.text
        if ok:
            passed[category] += 1
        else:
            print("FAIL", q, expected, ids, response["intent"])
    for k in total:
        print(k, passed[k], "/", total[k])
    print("Total", sum(passed.values()), "/", len(seen))
    assert len(seen) >= 300 and passed == total


if __name__ == "__main__":
    run()
