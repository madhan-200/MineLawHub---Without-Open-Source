"""Import the two owner-reviewed PDFs, without adding any automatic update to search."""

import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import fitz

DATA = Path(__file__).resolve().parents[1] / "data"
APPROVED = {
    "osh": "9ce8f68b88f725fbce4fadfb45d9ddc3ed7a5f59d92a2ebd3d5bd7ebb1c83891",
    "central": "4a18cf54880519e51a1b602de58c8cb7bcd82d81873ae7fa799d08b64f0ae97a",
}


def extract(file, key):
    if hashlib.sha256(file.read_bytes()).hexdigest() != APPROVED[key]:
        raise ValueError("Only reviewed editions can be imported")
    doc = fitz.open(file, filetype="pdf")
    code = key == "osh"
    raw = (
        subprocess.check_output(["pdftotext", "-layout", str(file), "-"])
        .decode()
        .split("\f")
    )
    rows = []
    for page in range(1, 78) if code else range(140, 245):
        p = doc[page - 1]
        margins = []
        if code:
            # Separate the side captions and amending Act numbers from the body.
            s = p.get_text(clip=fitz.Rect(111, 86, 483, 825), sort=True)
            margins = [
                b
                for b in p.get_text("blocks", sort=True)
                if (b[0] < 109 if page % 2 == 0 else b[0] > 480)
                and b[1] > 85
                and b[4].strip()
            ]
        else:
            s = raw[page - 1]
        for line in s.splitlines():
            t = line.strip()
            if not code and t.startswith("ANNEXURE- I") and len(rows) == 186:
                return rows
            if (
                not t
                or "THE GAZETTE OF INDIA" in t
                or "भारत का राजपत्र" in t
                or "भारत का रािपत्र" in t
                or t.startswith(("[भाग", "CHAPTER"))
            ):
                continue
            m = re.match(r"^(\d{1,3})\s*\.\s*(.*)", t)
            if m and int(m[1]) == len(rows) + 1:
                t = m[2]
                title = ""
                if code and margins:
                    title = " ".join(margins.pop(0)[4].split()).strip(".")
                rows.append({"number": m[1], "page": page, "title": title, "text": ""})
            if rows:
                rows[-1]["text"] += " " + t
    return rows


def run(folder):
    for key, count in [("osh", 143), ("central", 186)]:
        rows = extract(Path(folder) / key, key)
        assert len(rows) == count, (key, len(rows))
        for r in rows:
            s = r["text"] = " ".join(r["text"].split())
            if key == "central":
                r["title"] = re.split(r"\.\s*[-–—( ]|\s+[-–—]|[—–]|\(\d\)", s)[0][
                    :92
                ].strip(" -.:")
            if key == "osh":
                corrections = {
                    "114": "Composition of certain offences",
                    "130": "Persons required to give notice, etc., legally bound to do so",
                    "131": "Power of Central Government to amend Schedule",
                    "132": "Power to remove difficulties",
                    "133": "Power of appropriate Government to make rules",
                }
                r["title"] = corrections.get(r["number"], r["title"]).replace(
                    "- cum- ", "-cum-"
                )
            if not r["title"] or r["title"][0].isdigit():
                print("Check title", key, r["number"], r["title"], s[:48])
        payload = json.dumps(rows, ensure_ascii=False).encode()
        (DATA / f"{key}.json.gz").write_bytes(gzip.compress(payload, mtime=0))
        print(key, len(rows), len(payload), rows[-1]["page"], rows[-1]["text"][-78:])


if __name__ == "__main__":
    run(sys.argv[1])
