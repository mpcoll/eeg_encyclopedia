"""Check every DOI in src/data/references.ts against Crossref.

Run from the repository root (needs internet access to api.crossref.org):
    python data/scripts/verify_references.py

For each entry, compares title, year, first author, volume and pages with the
Crossref record and prints MATCH / CHECK / FAIL. Exits non-zero on FAIL.
"""

import difflib
import json
import re
import unicodedata
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

SRC = Path("src/data/references.ts").read_text(encoding="utf-8")


def field(block, name):
    m = re.search(rf"\b{name}: '((?:[^'\\]|\\.)*)'", block)
    if m:
        return m.group(1).replace("\\'", "'")
    m = re.search(rf"\b{name}: (\d+)", block)
    return m.group(1) if m else None


def norm(s):
    s = re.sub(r"<[^>]+>", "", s or "")
    # Ignore accents, so that Hyvärinen and Hyvarinen compare equal.
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def pages_norm(p):
    return re.sub(r"[–—-]+", "-", p or "").replace("e", "") if p else ""


entries = re.findall(r"\n  (\w+): \{\n(.*?)\n  \},", SRC, flags=re.S)
failed = 0
for key, block in entries:
    doi = field(block, "doi")
    if not doi:
        print(f"SKIP   {key}: no DOI")
        continue
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/()")
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-encyclopedia-reference-check/1.0"})
    msg = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                msg = json.load(resp)["message"]
            break
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(2 ** attempt)
    if msg is None:
        print(f"FAIL   {key}: {doi} not resolved ({err})")
        failed += 1
        continue

    issues = []
    cr_title = (msg.get("title") or [""])[0]
    ours_title = norm(field(block, "title"))
    ratio = difflib.SequenceMatcher(None, ours_title, norm(cr_title)).ratio()
    # Crossref often omits subtitles: accept our title starting with theirs.
    if ratio < 0.9 and not (norm(cr_title) and ours_title.startswith(norm(cr_title))):
        issues.append(f"title differs ({ratio:.2f}): Crossref = {cr_title!r}")
    # Accept either the print (issue) year or the first online year.
    years = {
        (msg.get(k) or {}).get("date-parts", [[None]])[0][0]
        for k in ("published-print", "issued", "published-online")
    } - {None}
    if years and int(field(block, "year")) not in years:
        issues.append(f"year {field(block, 'year')} vs Crossref {sorted(years)}")
    authors = msg.get("author") or msg.get("editor") or []
    first = norm(authors[0].get("family", authors[0].get("name", ""))) if authors else ""
    ours_first = norm(field(block, "authors").split(",")[0])
    if first and first != ours_first:
        issues.append(f"first author {ours_first!r} vs Crossref {first!r}")
    for ours, theirs, label in [
        (field(block, "volume"), msg.get("volume"), "volume"),
        (pages_norm(field(block, "pages")), pages_norm(msg.get("page") or msg.get("article-number")), "pages"),
    ]:
        if ours and theirs and ours != theirs:
            issues.append(f"{label} {ours!r} vs Crossref {theirs!r}")

    status = "MATCH " if not issues else "CHECK "
    print(f"{status} {key}: {doi}" + "".join(f"\n         - {i}" for i in issues))
    time.sleep(1.0)

sys.exit(1 if failed else 0)
