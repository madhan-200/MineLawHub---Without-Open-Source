"""Read numbered provisions from the page-marked English text supplied with each PDF."""

import gzip
import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
LAWS = {
    law["id"]: law
    for law in json.loads((DATA / "laws.json").read_text(encoding="utf-8"))
}
SOURCES = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
UNIT = {"Act": "Section", "Rules": "Rule", "Regulations": "Regulation"}

# The extracts contain editorial footnotes, e.g. "7[5. Remuneration ...".
HEADER = re.compile(
    r"^(?:\d+ *\[|\[)?(\d{1,3})(?:[ -]?([A-Z])(?= *[.]| [A-Z]))? *(?:[.] *|(?<=[A-Z]) +)(?=[A-Z(*\[]|\d+\[)"
)
NOTE = re.compile(
    r"^\d+\. *(?:Ins\.|Subs\.|Subst|Inserted|Added|Deleted|Omitted|Renumbered|Relettered|Published|The words?|The figures|The letters|Repealed|Amended|Sub-rule|Section \d+ re-numbered)",
    re.IGNORECASE,
)
MARGINAL = re.compile(r"^(?:\d+$|\d+ THE GAZETTE|¹Hkkx|CHAPTER\b|Chapter [IVX]+\b)")
PAGE = re.compile(r"(?m)^--- Page (\d+) ---[ \t]*$")


@dataclass(frozen=True)
class Provision:
    law_id: str
    number: str
    title: str
    page: int
    text: str

    @property
    def label(self):
        return f"{UNIT[LAWS[self.law_id]['type']]} {self.number}"

    def metadata(self):
        law = LAWS[self.law_id]
        return {
            "law_id": self.law_id,
            "source_file": law["file"],
            "name": law["name"],
            "section": self.label,
            "title": self.title,
            "page": self.page,
            "number": self.number,
            "status": law["status"],
            "effective_from": law["effective_from"],
            "effective_until": law["effective_until"],
            "checked": law["checked"],
            "source_url": law["source"],
            "edition": law["edition"],
            "source_kind": law["source_kind"],
        }


def make_provision(law_id, number, page, lines):
    text = " ".join(" ".join(lines).split())
    if not text.strip("* ]"):
        return None
    title = re.sub(r"^\([a-z0-9]+\) *", "", text)
    title = re.split(r"\s*[:―–—_]|\s+-|-\s+|[.]\s|\s*\(1\)|\.\-", title, maxsplit=1)[0]
    if law_id == "mines-act" and number == "30":
        title = "Hours of work above ground"
    if len(title) > 86:
        title = title[:85].rsplit(" ", 1)[0] + "…"
    return Provision(law_id, number, title.strip(" .-"), page, text)


def read_law(law):
    """Keep the printed number and PDF start page. Skip tables of contents and form pages."""
    if law.get("external"):
        key = law["id"]
        approval = SOURCES["approved"].get(key)
        if not approval or approval["pdf_sha256"] != law["sha256"]:
            raise ValueError("Edition has no matching research approval")
        packed = (DATA / (key + ".json.gz")).read_bytes()
        if sha256(packed).hexdigest() != approval["index_sha256"]:
            raise ValueError("Source index changed after review")
        for record in json.loads(gzip.decompress(packed)):
            yield Provision(law_id=key, **record)
        return
    raw = (DATA / "text" / (law["file"] + ".txt")).read_text(encoding="utf-8")
    parts = PAGE.split(raw)
    number, start, lines, previous = None, 0, [], (0, "")
    for page_no, page in zip(parts[1::2], parts[2::2]):
        if not law["pages"][0] <= int(page_no) <= law["pages"][1]:
            continue
        for line in page.splitlines():
            line = line.strip()
            if not line or NOTE.match(line) or MARGINAL.match(line):
                continue
            if line in {
                "FIRST SCHEDULE",
                "THE FIRST SCHEDULE",
                "SCHEDULE",
                "Transitory provision –",
            }:
                break
            # A few headings have missing or repeated numbers in these extracts.
            # Stop the preceding provision instead of silently attaching unrelated text.
            if law["id"] == "mines-act" and line in {"41. ***", "42. ***", "44."}:
                continue
            if (
                law["id"] == "mines-act"
                and line.startswith(
                    "(1) The owner, agent or manager of a mine may, and shall"
                )
            ) or (
                law["id"] == "metalliferous"
                and line.startswith(
                    (
                        "43. Duties and responsibilities of mine –",
                        "66. Outlets from a mine",
                        "78 Winding of material",
                        "114. Avoidance of dangers",
                        "1124. Precautions against dust",
                    )
                )
            ):
                if number and (
                    entry := make_provision(law["id"], number, start, lines)
                ):
                    yield entry
                number = None
                continue
            if law["id"] == "mines-rules":
                line = line.replace("1[45.A Medical", "1[45A. Medical")
            if law["id"] == "mines-act" and line.startswith(
                "(4) Reference to time of day"
            ):
                line = "4. " + line[4:]
            if law["id"] == "metalliferous":
                line = re.sub(r"^(1\[21|107|161) (?=[A-Z])", r"\1. ", line)
            match = HEADER.match(line)
            if match:
                key = (int(match[1]), match[2] or "")
                # Ignore footnotes, schedules and numbering inside clauses.
                if previous < key and key[0] <= previous[0] + 6:
                    if number and (
                        entry := make_provision(law["id"], number, start, lines)
                    ):
                        yield entry
                    previous = key
                    number, start, lines = str(key[0]) + key[1], int(page_no), []
                    line = line[match.end() :]
            if number:
                lines.append(line)
    if number and (entry := make_provision(law["id"], number, start, lines)):
        yield entry


def load_library():
    return tuple(entry for law in LAWS.values() for entry in read_law(law))
