"""Verify provision page links against a fresh Poppler text extraction."""
import re
import subprocess

from backend.library import DATA, LAWS, read_law


def plain(text):
    return re.sub("[^a-z0-9]", "", text.lower())


if __name__ == "__main__":
    for law in LAWS.values():
        path = DATA / "pdfs" / (law["file"] + ".pdf")
        output = subprocess.check_output(["pdftotext", "-layout", str(path), "-"])
        pages = [plain(p) for p in output.decode("utf-8").split("\f")]
        entries = list(read_law(law))
        for provision in entries:
            beginning = plain(provision.text)[:16]
            if not beginning or beginning not in pages[provision.page - 1]:
                raise AssertionError(f"Check {law['name']} {provision.label} p. {provision.page}")
        print(f"{law['name']} · {len(entries)} provision openings matched")
