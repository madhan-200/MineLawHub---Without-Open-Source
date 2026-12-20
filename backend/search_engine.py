"""Source-aware retrieval over the six packaged editions. No network calls or database service."""
from collections import Counter
from math import log
import re
from threading import Lock

from .library import LAWS, UNIT, load_library

STOP = set("""a an the in at or to from it and for by into under with any who which where how when
what this that there me tell please explain can could about are were was is should would do does
have has on of as may must shall will be i my give show describe say says per your all
indian india mines mine mining law laws rules rule regulations regulation act section provisions
according requirements required allowed many much calculated minimum describe limit limits""".split())
FORMS = {
    "duties": "duty", "responsibilities": "responsibility", "penalties": "penalty",
    "royalties": "royalty", "women": "woman", "children": "child", "working": "work",
    "workers": "worker", "hours": "hour", "underground": "belowground",
    "employed": "employment", "reports": "report", "reporting": "report",
    "licence": "license", "licences": "license", "leases": "lease",
}
# Query vocabulary only. These terms influence ranking, never the text shown as law.
EXPANSIONS = [
    (r"\b(age|old|minor|child\w*|apprentice\w*|who can work)\b", "eighteen age employment"),
    (r"\b(working hours|hours of work|hours can|weekly hours|work hours)\b", "work hour ground"),
    (r"\b(underground|below ground)\b", "below ground belowground"),
    (r"\b(report\w*|notif\w*)\b.*\baccident|\baccident\w*\b", "notice accident"),
    (r"\b(punishment|punishable|fine|violation\w*|penalt\w*)\b", "penalty contravention"),
    (r"\b(ppe|helmet\w*)\b", "personal protective equipment"),
    (r"\bventilation\b", "standard ventilation"),
    (r"\b(pay|paid)\b", "wage"),
    (r"\b(responsibilit\w*|duties|duty)\b", "duties responsibility"),
]
REFERENCE = re.compile(r"\b(section|sec|rule|regulation|reg)[ .-]*(\d{1,3})-?([a-z])?\b", re.I)
GREETING = re.compile(r"(hi|hey|hello|good (morning|afternoon|evening)|help|who are you|is anyone there|thanks?|thank you)[?!. ]*", re.I)
CURRENT = re.compile(r"\b(latest|current(?:ly)?|updated|recent|today|circulars?|in force|still valid|new amendments?|20(?:2\d|3\d))\b", re.I)


def terms(text):
    words = re.findall(r"[a-z]{2,}", text.lower())
    return [FORMS.get(w, w.rstrip("s") if len(w) > 4 and not w.endswith(("ss", "is", "us")) else w)
            for w in words if w not in STOP]


def source_for(query):
    for phrase, law_id in sorted(ALIASES, key=lambda item: -len(item[0])):
        if re.search(r"\b" + phrase + r"s?\b", query):
            return law_id
    return None


ALIASES = [(alias, law["id"]) for law in LAWS.values() for alias in law["aliases"]]


def excerpt(text, keywords, limit=850):
    if len(text) <= limit:
        return text
    # Find the closest sentence in long provisions, retaining the surrounding text.
    starts = [0] + [m.end() for m in re.finditer(r"(?<=[.;])\s+|\s+(?=\([a-z0-9]+\) )", text)]
    start = max(starts, key=lambda pos: len(keywords.intersection(terms(text[pos:pos + 430]))))
    if start < 360:
        start = 0
    end = start + limit
    if end >= len(text):
        return ("… " if start else "") + text[start:]
    boundary = max(text.rfind(mark, start + limit // 2, end) for mark in (". ", "; "))
    return ("… " if start else "") + text[start:boundary + 1 if boundary >= 0 else text.rfind(" ", start, end)] + " …"


class SearchEngine:
    def __init__(self, custom_client=None):
        self.entries = load_library()
        self.client = custom_client
        self.inference = Lock()
        self.headings = [set(terms(p.title)) for p in self.entries]
        self.tokens = [Counter(terms(p.text)) for p in self.entries]
        frequencies = Counter(w for row in self.tokens for w in row)
        self.idf = {w: log(1 + (len(self.entries) + 1) / (n + 1)) for w, n in frequencies.items()}
        self.avg_size = sum(row.total() for row in self.tokens) / len(self.entries)
        if self.client:
            self.client.index([p.text for p in self.entries])

    def search(self, query, top_k=5, law_id=None):
        q = query.lower().replace("&", "and")
        source = source_for(q)
        if law_id and source and source != law_id:
            return []
        source = law_id or source
        if not source and re.search(r"\bcoal\b", q):
            source = "coal"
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
        if source and not words and not expand and not ref:
            number = "1"
        if not number and not (words | expand):
            return []
        weights = {w: self.idf.get(w, 0) * (1 if w in words else .6) for w in sorted(words | expand)}
        candidates = []
        for i, p in enumerate(self.entries):
            if source and p.law_id != source:
                continue
            if number:
                if p.number == number and (not unit or UNIT[LAWS[p.law_id]["type"]] == unit):
                    candidates.append((i, 100.0))
                continue
            row = self.tokens[i]
            hits = (row.keys() | self.headings[i]) & weights.keys()
            if not hits:
                continue
            if len(words) >= 2 and not expand and len(words.intersection(hits)) <= len(words) / 2:
                continue
            length = .35 + .65 * row.total() / self.avg_size
            score = sum(weight * (2.2 * row[w] / (row[w] + 1.2 * length)
                                   + (3 if w in self.headings[i] else 0))
                        for w, weight in weights.items() if w in hits)
            if words and words <= self.headings[i]:
                score += 7
            # Prefer a focused heading over a tangential mention or specialised exception.
            heading = self.headings[i]
            score += 5 * len(heading.intersection(hits)) / max(len(heading), 1)
            if (heading & {"assistant", "penalty"}) - (words | expand):
                score *= .65
            if score > 0:
                candidates.append((i, score))
        if candidates and self.client and not number:
            # Serialize model work on small hosts. Exact citations cannot be displaced by a model.
            with self.inference:
                semantic = self.client.similarities(query)
                ranked = sorted(((i, s + 4 * semantic[i]) for i, s in candidates),
                                key=lambda pair: -pair[1])[:max(top_k, 10)]
                scores = self.client.rerank(query, [self.entries[i].text for i, _ in ranked])
            candidates = [(i, s + 2 * r) for (i, s), r in zip(ranked, scores)]
        results = []
        for i, score in sorted(candidates, key=lambda pair: -pair[1])[:top_k]:
            p = self.entries[i]
            results.append(dict(text=excerpt(p.text, words | expand), metadata=p.metadata(),
                                score=round(score, 4)))
        return results

    def chat(self, query, law_id=None):
        if GREETING.fullmatch(query):
            return dict(answer="Hello! Ask me about a topic or a numbered provision, such as Section 40 of the Mines Act.",
                        citations=[], used_chunks=[], intent="general_query")
        if CURRENT.search(query):
            return dict(answer="This collection contains six archived documents. I can’t verify current requirements, amendments or DGMS circulars. Check the official sources linked below.",
                        citations=[], used_chunks=[], intent="current_law")
        matches = self.search(query, 3, law_id)
        if not matches:
            intent = "general_query"
            if self.client:
                with self.inference:
                    intent = self.client.classify_intent(query)
            return dict(answer="I couldn’t find a matching provision in the selected documents. Try a law name and section number, or change the document filter.",
                        citations=[], used_chunks=[], intent=intent)
        best = matches[0]
        meta = best["metadata"]
        citations = [dict(type="document", source=m["metadata"]["source_file"], **m["metadata"])
                     for m in matches if m["score"] >= .47 * best["score"]]
        return dict(answer=f"{meta['name']} · {meta['section']}\n\n{best['text']}",
                    citations=citations, used_chunks=matches, intent="static_law")
