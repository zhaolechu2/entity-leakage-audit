from __future__ import annotations

import re
import sys
import urllib.parse
from pathlib import Path

import requests


SUBMISSION = Path(__file__).resolve().parents[1]
MANUSCRIPT = SUBMISSION / "MANUSCRIPT_FINAL.md"
USER_AGENT = "reference-audit/1.0 (mailto:corresponding.author@example.com)"


def reference_lines() -> list[str]:
    text = MANUSCRIPT.read_text(encoding="utf-8")
    section = text.split("## References", 1)[1]
    return [line.strip() for line in section.splitlines() if re.match(r"^\d+\.", line)]


def crossref_by_doi(doi: str) -> tuple[int, str, str, str, str, str]:
    encoded = urllib.parse.quote(doi, safe="")
    response = requests.get(
        f"https://api.crossref.org/works/{encoded}",
        timeout=30,
        headers={"User-Agent": USER_AGENT},
    )
    if response.status_code != 200:
        return response.status_code, "", "", "", "", ""
    item = response.json()["message"]
    title = (item.get("title") or [""])[0]
    container = (item.get("container-title") or [""])[0]
    date = item.get("published-print") or item.get("published-online") or {}
    parts = date.get("date-parts") or [[""]]
    year = str(parts[0][0])
    volume = str(item.get("volume", ""))
    pages = str(item.get("page") or item.get("article-number") or "")
    return response.status_code, year, volume, pages, container, title


def main() -> int:
    print("number\tstatus\tdoi\tyear\tvolume\tpages_or_article\tcontainer\ttitle")
    for line in reference_lines():
        number = int(line.split(".", 1)[0])
        match = re.search(r"doi:([^\s]+)", line, flags=re.I)
        if not match:
            print(f"{number}\tNO_DOI\t\t\t\t\t\t{line}")
            continue
        doi = match.group(1).rstrip(".")
        try:
            status, year, volume, pages, container, title = crossref_by_doi(doi)
            print(f"{number}\t{status}\t{doi}\t{year}\t{volume}\t{pages}\t{container}\t{title}")
        except Exception as exc:
            print(f"{number}\tERROR\t{doi}\t\t\t\t\t{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
