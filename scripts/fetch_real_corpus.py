"""Download the real corpus: the TTS handbook (CC0) and the FY2027 federal travel rates.

Writes data/real/handbook/*.md and data/real/per_diem_fy2027.csv. Both sources are fixed:
one handbook commit and one rates file.
"""

import io
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

import openpyxl
import pandas as pd

COMMIT = "c220f93896b39e9e4ab0f486a1d5bf346ac06e3e"
HANDBOOK = f"https://codeload.github.com/GSA-TTS/handbook/tar.gz/{COMMIT}"
RATES = "https://www.gsa.gov/system/files/FY2027_PerDiemRates_Validated090126.xlsx"
OUT = Path(__file__).resolve().parent.parent / "data" / "real"
MIN_WORDS = 100


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def clean_page(text: str) -> tuple[str, str]:
    """Return the title and the text of a handbook page without template tags."""
    front, body = "", text
    if text.startswith("---"):
        _, front, body = text.split("---", 2)
    found = re.search(r"^title:\s*(.+)$", front, re.MULTILINE)
    title = found[1].strip().strip("\"'") if found else ""
    body = re.sub(r"\{%\s*comment.*?endcomment\s*%\}", " ", body, flags=re.DOTALL)
    body = re.sub(r"\{%\s*slack_channel\s+\"([^\"]+)\"\s*%\}", r"#\1", body)
    body = re.sub(r"!?\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)", r"\1", body)  # links: keep the text
    body = re.sub(r"\{%.*?%\}|\{\{.*?\}\}|<[^>]+>", " ", body, flags=re.DOTALL)
    return title, body.strip()


def fetch_handbook(folder: Path) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(fileobj=io.BytesIO(download(HANDBOOK))) as archive:
        for member in archive:
            path = member.name.split("/", 1)[-1]
            if not (member.isfile() and path.startswith("pages/") and path.endswith(".md")):
                continue
            title, body = clean_page(archive.extractfile(member).read().decode("utf-8"))
            if len(body.split()) < MIN_WORDS:
                continue
            page = path[len("pages/") : -len(".md")]
            title = (title or page.split("/")[-1].replace("-", " ").capitalize()).replace('"', "'")
            header = f'---\ntitle: "{title}"\ncategory: "{page.split("/")[0]}"\n---\n\n'
            (folder / f"{page.replace('/', '__')}.md").write_text(header + body + "\n", "utf-8")
            count += 1
    return count


def fetch_rates(path: Path) -> int:
    book = openpyxl.load_workbook(io.BytesIO(download(RATES)), read_only=True)
    rows, seen = [], {}
    for state, place, county, begin, end, lodging, meals in list(
        book.worksheets[0].iter_rows(values_only=True)
    )[2:]:
        if lodging is None:
            continue
        if state is None:
            state, place, county = "", "Standard rate", "All counties not listed"
        key = re.sub(r"[^A-Z0-9]+", "-", f"{state} {place}".upper()).strip("-")
        seen[key] = seen.get(key, 0) + 1
        rows.append(
            {
                "rate_id": f"RATE-{key}-{seen[key]}",
                "state": state,
                "destination": place,
                "county": county,
                "season_begin": pd.to_datetime(begin).date(),
                "season_end": pd.to_datetime(end).date(),
                "lodging_usd": int(lodging),
                "meals_usd": int(meals),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return len(rows)


if __name__ == "__main__":
    print(fetch_handbook(OUT / "handbook"), "handbook pages")
    if "--handbook-only" not in sys.argv:  # the rates file is committed
        print(fetch_rates(OUT / "per_diem_fy2027.csv"), "travel rates")
