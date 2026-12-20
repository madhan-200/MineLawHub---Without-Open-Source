"""Source-aware retrieval over the eight research editions. No network calls or database service."""

import re
from collections import Counter
from math import log
from threading import Lock

from .answers import compose, empty
from .library import LAWS, UNIT, load_library
from .topics import NEWS, OFF_TOPIC, TIME, normalize, topic_ids

STOP = {
    "a",
    "an",
    "the",
    "in",
    "at",
    "or",
    "to",
    "from",
    "it",
    "and",
    "for",
    "by",
    "into",
    "under",
    "with",
    "any",
    "who",
    "which",
    "where",
    "how",
    "when",
    "what",
    "this",
    "that",
    "there",
    "me",
    "tell",
    "please",
    "explain",
    "can",
    "could",
    "about",
    "are",
    "were",
    "was",
    "is",
    "should",
    "would",
    "do",
    "does",
    "have",
    "has",
    "on",
    "of",
    "as",
    "may",
    "must",
    "shall",
    "will",
    "be",
    "i",
    "my",
    "give",
    "show",
    "describe",
    "say",
    "says",
    "per",
    "your",
    "all",
    "indian",
    "india",
    "mines",
    "mine",
    "mining",
    "law",
    "laws",
    "rules",
    "rule",
    "regulations",
    "regulation",
    "act",
    "section",
    "provisions",
    "according",
    "requirements",
    "required",
    "allowed",
    "many",
    "much",
    "calculated",
    "minimum",
    "describe",
    "limit",
    "limits",
}
FORMS = {
    "duties": "duty",
    "responsibilities": "responsibility",
    "penalties": "penalty",
    "royalties": "royalty",
    "women": "woman",
    "children": "child",
    "working": "work",
    "workers": "worker",
    "hours": "hour",
    "underground": "belowground",
    "employed": "employment",
    "reports": "report",
    "reporting": "report",
    "licence": "license",
    "licences": "license",
    "leases": "lease",
}
# Query vocabulary only. These terms influence ranking, never the text shown as law.
EXPANSIONS = [
    (
        r"\b(age|old|minor|child\w*|apprentice\w*|who can work)\b",
        "eighteen age employment",
    ),
    (
        r"\b(working hours|hours of work|hours can|weekly hours|work hours)\b",
        "work hour ground",
    ),
    (r"\b(underground|below ground)\b", "below ground belowground"),
    (r"\b(report\w*|notif\w*)\b.*\baccident|\baccident\w*\b", "notice accident"),
    (
        r"\b(punishment|punishable|fine|violation\w*|penalt\w*)\b",
        "penalty contravention",
    ),
    (r"\b(ppe|helmet\w*)\b", "personal protective equipment"),
    (r"\bventilation\b", "standard ventilation"),
    (r"\b(pay|paid)\b", "wage"),
    (r"\b(responsibilit\w*|duties|duty)\b", "duties responsibility"),
]
REFERENCE = re.compile(
    r"\b(section|sec|rule|regulation|reg)[ .-]*(\d{1,3})-?([a-z])?\b", re.IGNORECASE
)
GREETING = re.compile(
    r"(hi|hey|hello|good (morning|afternoon|evening)|help|who are you|is anyone there|thanks?|thank you)[?!. ]*",
    re.IGNORECASE,
)
CURRENT = re.compile(
    r"\b(latest|current(?:ly)?|updated|recent|today|circulars?|in force|still valid|new amendments?|20(?:2\d|3\d))\b",
    re.IGNORECASE,
)


def terms(text):
    words = re.findall(r"[a-z]{2,}", text.lower())
    return [
        FORMS.get(
            w, w.rstrip("s") if len(w) > 4 and not w.endswith(("ss", "is", "us")) else w
        )
        for w in words
        if w not in STOP
    ]


def source_for(query):
    for phrase, law_id in sorted(ALIASES, key=lambda item: -len(item[0])):
        if phrase in (
            "coal mines",
            "coal mine",
            "metal mines",
        ) and not REFERENCE.search(query):
            continue
        if re.search(r"\b" + re.escape(phrase) + r"s?\b", query):
            return law_id
    return None


ALIASES = [(alias, law["id"]) for law in LAWS.values() for alias in law["aliases"]]


def excerpt(text, keywords, limit=850):
    if len(text) <= limit:
        return text
    # Find the closest sentence in long provisions, retaining the surrounding text.
    starts = [0] + [
        m.end() for m in re.finditer(r"(?<=[.;])\s+|\s+(?=\([a-z0-9]+\) )", text)
    ]
    start = max(
        starts, key=lambda pos: len(keywords.intersection(terms(text[pos : pos + 430])))
    )
    if start < 360:
        start = 0
    end = start + limit
    if end >= len(text):
        return ("… " if start else "") + text[start:]
    boundary = max(text.rfind(mark, start + limit // 2, end) for mark in (". ", "; "))
    return (
        ("… " if start else "")
        + text[start : boundary + 1 if boundary >= 0 else text.rfind(" ", start, end)]
        + " …"
    )


class SearchEngine:
    def __init__(self, custom_client=None):
        self.entries = load_library()
        self.lookup = {p.law_id + ":" + p.number: p for p in self.entries}
        self.client = custom_client
        self.inference = Lock()
        self.headings = [set(terms(p.title)) for p in self.entries]
        self.tokens = [Counter(terms(p.text)) for p in self.entries]
        frequencies = Counter(w for row in self.tokens for w in row)
        self.idf = {
            w: log(1 + (len(self.entries) + 1) / (n + 1))
            for w, n in frequencies.items()
        }
        self.avg_size = sum(row.total() for row in self.tokens) / len(self.entries)
        if self.client:
            self.client.index([p.text for p in self.entries])

    def _rank(self, query, top_k=5, law_id=None):
        q = query.lower().replace("&", "and")
        source = source_for(q)
        if law_id and source and source != law_id:
            return []
        source = law_id or source

        ref = REFERENCE.search(q)
        unit = number = None
        if ref:
            unit = {"sec": "Section", "reg": "Regulation"}.get(ref[1], ref[1].title())
            number = ref[2] + (ref[3] or "").upper()
        if source:
            for alias in sorted(LAWS[source]["aliases"], key=len, reverse=True):
                q = re.sub(r"\b" + alias + r"s?\b", "", q)
        words = set(terms(REFERENCE.sub("", q)))
        expand = set()
        for pattern, synonyms in EXPANSIONS:
            if re.search(pattern, q):
                expand.update(terms(synonyms))

        if not number and not (words | expand):
            return []
        weights = {
            w: self.idf.get(w, 0) * (1 if w in words else 0.6)
            for w in sorted(words | expand)
        }
        candidates = []
        for i, p in enumerate(self.entries):
            if not source and LAWS[p.law_id]["status"] in ("Repealed", "Superseded"):
                continue
            if not source and p.law_id == "osh" and 74 <= int(p.number) <= 93:
                continue
            if (
                not source
                and p.law_id == "central"
                and (
                    p.number
                    in {
                        "18",
                        "19",
                        "22",
                        "23",
                        "24",
                        "25",
                        "61",
                        "62",
                        "63",
                        "65",
                        "66",
                    }
                    or 29 <= int(p.number) <= 43
                )
            ):
                continue
            if source and p.law_id != source:
                continue
            if number:
                if p.number == number and (
                    not unit or UNIT[LAWS[p.law_id]["type"]] == unit
                ):
                    candidates.append((i, 100.0))
                continue
            row = self.tokens[i]
            hits = (row.keys() | self.headings[i]) & weights.keys()
            if not hits:
                continue
            if (
                len(words) >= 2
                and not expand
                and len(words.intersection(hits)) <= len(words) / 2
            ):
                continue
            length = 0.35 + 0.65 * row.total() / self.avg_size
            score = sum(
                weight
                * (
                    2.2 * row[w] / (row[w] + 1.2 * length)
                    + (3 if w in self.headings[i] else 0)
                )
                for w, weight in weights.items()
                if w in hits
            )
            if words and words <= self.headings[i]:
                score += 7
            # Prefer a focused heading over a tangential mention or specialised exception.
            heading = self.headings[i]
            score += 5 * len(heading.intersection(hits)) / max(len(heading), 1)
            if (heading & {"assistant", "penalty"}) - (words | expand):
                score *= 0.65
            if score > 0:
                candidates.append((i, score))
        if candidates and self.client and not number:
            # Serialize model work on small hosts. Exact citations cannot be displaced by a model.
            with self.inference:
                semantic = self.client.similarities(query)
                ranked = sorted(
                    ((i, s + 4 * semantic[i]) for i, s in candidates),
                    key=lambda pair: -pair[1],
                )[: max(top_k, 10)]
                scores = self.client.rerank(
                    query, [self.entries[i].text for i, _ in ranked]
                )
            candidates = [(i, s + 2 * r) for (i, s), r in zip(ranked, scores)]
        results = []
        for i, score in sorted(candidates, key=lambda pair: -pair[1])[:top_k]:
            p = self.entries[i]
            results.append(
                {
                    "text": excerpt(p.text, words | expand),
                    "metadata": p.metadata(),
                    "score": round(score, 4),
                }
            )
        return results

    @staticmethod
    def match(p, query):
        return {
            "text": excerpt(p.text, set(terms(query))),
            "metadata": p.metadata(),
            "score": 100.0,
        }

    def resolve(self, query, law_id=None):
        q, lang = normalize(query)
        if GREETING.fullmatch(query):
            return empty(
                "general_query",
                lang,
                "Ask a mining question or enter a reference such as OSH Code Section 70.",
            )
        # An edition year alone isn't a demand for live updates.
        time_query = re.sub(
            r"\b(?:osh|central|rules|code|osh central rules|central rules) (?:2020|2026)\b|\b2026 (?:osh |central )?rules\b",
            "",
            q,
        )
        dated = bool(TIME.search(time_query))
        source = source_for(q)
        if NEWS.search(q) or dated:
            return empty("current_law", lang)
        if OFF_TOPIC.search(q) or (law_id and source and source != law_id):
            return empty("general_query", lang)
        # Split independently scoped references before resolving a document. Avoid
        # applying one law's section numbers to a different edition.
        parts = re.split(r"\s+(?:and|vs\.?|versus|with)\s+", q)
        scoped = [(part, source_for(part)) for part in parts if source_for(part)]
        if len({key for _, key in scoped}) > 1:
            if law_id or len(scoped) != 2:
                return empty("general_query", lang)
            rows = []
            for part, key in scoped:
                ref = REFERENCE.search(part)
                if ref and ref[1].title() == UNIT[LAWS[key]["type"]]:
                    entry = self.lookup.get(key + ":" + ref[2] + (ref[3] or "").upper())
                    if entry:
                        rows.append(self.match(entry, part))
            if len(rows) == 2:
                return compose(rows, lang, True)
            if (
                not REFERENCE.search(q)
                and "ventilation" in q
                and "coal" in q
                and "metal" in q
            ):
                return compose(
                    [
                        self.match(self.lookup[k], q)
                        for k in ("coal:153", "metalliferous:131")
                    ],
                    lang,
                    True,
                )
            return empty("general_query", lang)
        source = law_id or source
        shorthand = re.fullmatch(
            r"(?:mmdr|mcdr|osh|cmr|mmr|osh code|mines act|central rules)\s+(\d{1,3}[a-z]?)\??",
            q,
        )
        if shorthand and source:
            q = UNIT[LAWS[source]["type"]].lower() + " " + shorthand[1]
        refs = list(REFERENCE.finditer(q))
        if not refs and re.search(r"\b(?:section|regulation|rule)\s*\d", q):
            return empty("general_query", lang)
        if not refs and source and re.fullmatch(r"\d{1,3}[a-z]?", q):
            q = UNIT[LAWS[source]["type"]].lower() + " " + q
            refs = list(REFERENCE.finditer(q))
        if refs:
            wanted = []
            for ref in refs:
                unit = {"sec": "Section", "reg": "Regulation"}.get(
                    ref[1], ref[1].title()
                )
                wanted.append((unit, ref[2] + (ref[3] or "").upper()))
                extra = re.match(
                    r"\s+(?:and|vs|or|versus)\s+(\d{1,3}[a-z]?)\b", q[ref.end() :]
                )
                if extra:
                    wanted.append((unit, extra[1].upper()))
            if len(wanted) > 4:
                return empty("general_query", lang)
            rows = []
            for unit, number in wanted:
                found = [
                    p
                    for p in self.entries
                    if p.number == number
                    and (not source or p.law_id == source)
                    and UNIT[LAWS[p.law_id]["type"]] == unit
                ]
                if not found:
                    return empty("general_query", lang)
                if len(found) > 1:
                    return empty("clarify", lang, choices=[p.metadata() for p in found])
                if found[0] not in rows:
                    rows.extend(found)
            return compose([self.match(p, q) for p in rows], lang, True, dated)
        if not law_id and "coal" in q and "metal" in q and "ventilation" in q:
            return compose(
                [
                    self.match(self.lookup[k], q)
                    for k in ("coal:153", "metalliferous:131")
                ],
                lang,
                True,
            )
        ids = topic_ids(q, source)
        if ids:
            matches = [
                self.match(self.lookup[key], q) for key in ids if key in self.lookup
            ]
            if matches:
                return compose(matches, lang, True, dated)
        if not source and re.search(
            r"\b(?:coal|metal mine|metalliferous|noncoal)\b", q
        ):
            source = "coal" if re.search(r"\bcoal\b", q) else "metalliferous"
        matches = self._rank(q, 5, source)
        if not matches:
            intent = "general_query"
            if self.client:
                with self.inference:
                    intent = self.client.classify_intent(query)
            return empty(intent, lang)
        best = matches[0]["score"]
        return compose(
            [m for m in matches[:3] if m["score"] >= 0.65 * best], lang, False, dated
        )

    def chat(self, query, law_id=None, language=None):
        result = self.resolve(query, law_id)
        if language and language != result["language"]:
            if result["cards"]:
                return compose(
                    result["used_chunks"],
                    language,
                    len(result["cards"]) > 1,
                    result["cards"][0]["dated"],
                )
            return empty(result["intent"], language, choices=result["choices"])
        return result

    def search(self, query, top_k=5, law_id=None):
        q, _ = normalize(query)
        result = self.resolve(query, law_id)
        if result["choices"]:
            return [
                self.match(self.lookup[c["law_id"] + ":" + c["number"]], q)
                for c in result["choices"][:top_k]
            ]
        rows = result["used_chunks"]
        if rows and len(rows) < top_k and not REFERENCE.search(q):
            seen = {(m["metadata"]["law_id"], m["metadata"]["number"]) for m in rows}
            rows = rows + [
                m
                for m in self._rank(q, top_k, law_id)
                if (m["metadata"]["law_id"], m["metadata"]["number"]) not in seen
            ]
        return rows[:top_k]
