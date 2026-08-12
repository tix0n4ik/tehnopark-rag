import json
import time
from pathlib import Path

import requests

WIKI_API = "https://ru.wikipedia.org/w/api.php"
# TextExtracts only returns a full (non-truncated) extract for ONE page per
# request when explaintext is used without exintro/exsentences/exchars -
# exlimit does not override this. So we fetch one title per request.
BATCH_SIZE = 1
HEADERS = {
    "User-Agent": "TehnoparkRAGProject/0.1 (school research project; contact via project owner)"
}

DATA_DIR = Path(__file__).parent.parent / "data"
TITLES_FILE = DATA_DIR / "wikipedia_titles.txt"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_FILE = DATA_DIR / "raw_manifest.json"


def read_titles() -> list[str]:
    return [
        line.strip()
        for line in TITLES_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def slugify(title: str) -> str:
    return title.replace(" ", "_").replace("/", "_")


def fetch_batch(titles: list[str], max_retries: int = 5) -> dict:
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": "|".join(titles),
    }
    for attempt in range(max_retries):
        resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=30)
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 10 * (attempt + 1)))
            print(f"  rate limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()["query"]
    raise RuntimeError(f"Gave up after {max_retries} retries: {titles}")


def fetch_articles(titles: list[str]) -> dict:
    """Returns {requested_title: {"status": "ok"|"missing", "resolved_title": str, "text": str}}"""
    results: dict[str, dict] = {}

    for i in range(0, len(titles), BATCH_SIZE):
        batch = titles[i : i + BATCH_SIZE]
        if i > 0:
            time.sleep(2)
        query = fetch_batch(batch)

        redirects = {r["from"]: r["to"] for r in query.get("redirects", [])}
        pages = query.get("pages", {})

        resolved_by_title = {p.get("title"): p for p in pages.values()}

        for requested in batch:
            resolved_title = redirects.get(requested, requested)
            page = resolved_by_title.get(resolved_title)

            if page is None or "missing" in page:
                results[requested] = {
                    "status": "missing",
                    "resolved_title": resolved_title,
                    "text": "",
                }
                continue

            results[requested] = {
                "status": "ok",
                "resolved_title": resolved_title,
                "text": page.get("extract", ""),
            }

    return results


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    titles = read_titles()
    print(f"Loading {len(titles)} titles...")

    results = fetch_articles(titles)

    manifest = {}
    ok_count = 0
    for requested, info in results.items():
        if info["status"] != "ok":
            print(f"  MISSING: {requested}")
            manifest[requested] = info
            continue

        slug = slugify(info["resolved_title"])
        out_path = RAW_DIR / f"{slug}.txt"
        out_path.write_text(info["text"], encoding="utf-8")
        manifest[requested] = {**info, "file": out_path.name}
        ok_count += 1

    MANIFEST_FILE.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done: {ok_count}/{len(titles)} articles saved to {RAW_DIR}")


if __name__ == "__main__":
    main()
