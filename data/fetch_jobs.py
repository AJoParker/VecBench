"""
data/fetch_jobs.py
-------------------
Fetches job postings from the USAJobs public API and saves them as JSON.

USAJobs API docs: https://developer.usajobs.gov/
No API key required for basic keyword search.
Only requires Host and User-Agent headers.

Usage:
    python data/fetch_jobs.py
    python data/fetch_jobs.py --results-per-keyword 50
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fetch_jobs")

ROOT        = Path(__file__).parent.parent
OUTPUT_PATH = ROOT / "data" / "jobs.json"

BASE_URL = "https://data.usajobs.gov/api/search"
HEADERS  = {
    "Host":            "data.usajobs.gov",
    "User-Agent":      "vecbench-portfolio",
    "Authorization-Key": os.environ.get("USAJOBS_API_KEY", ""),
}

SEARCH_KEYWORDS = [
    "software engineer",
    "machine learning",
    "data engineer",
    "cloud engineer",
    "devops",
    "artificial intelligence",
    "platform engineer",
    "systems engineer",
]


def fetch_keyword(keyword: str, results_per_page: int) -> list[dict]:
    try:
        resp = requests.get(
            BASE_URL,
            headers=HEADERS,
            params={"Keyword": keyword, "ResultsPerPage": results_per_page, "Fields": "Min"},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json().get("SearchResult", {}).get("SearchResultItems", [])
    except requests.Timeout:
        logger.warning("Timeout fetching '%s' — skipping", keyword)
        return []
    except requests.HTTPError as e:
        logger.warning("HTTP error for '%s': %s — skipping", keyword, e)
        return []
    except Exception:
        logger.exception("Unexpected error fetching '%s'", keyword)
        return []


def normalize(item: dict) -> dict | None:
    ann = item.get("MatchedObjectDescriptor", {})
    if not ann:
        return None

    position_id = ann.get("PositionID", "")
    if not position_id:
        return None

    locations = ", ".join(
        loc.get("LocationName", "") for loc in ann.get("PositionLocation", [])
    )
    remuneration = ann.get("PositionRemuneration", [{}])
    min_sal = remuneration[0].get("MinimumRange", "") if remuneration else ""
    max_sal = remuneration[0].get("MaximumRange", "") if remuneration else ""

    title = ann.get("PositionTitle", "")
    org   = ann.get("OrganizationName", "")
    quals = ann.get("QualificationSummary", "")

    return {
        "id":             position_id,
        "title":          title,
        "organization":   org,
        "department":     ann.get("DepartmentName", ""),
        "location":       locations,
        "qualifications": quals,
        "min_salary":     min_sal,
        "max_salary":     max_sal,
        "url":            ann.get("PositionURI", ""),
        "search_text":    f"{title} at {org}. {quals}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch federal job postings from USAJobs API")
    parser.add_argument(
        "--results-per-keyword", type=int, default=25,
        help="Results to fetch per keyword (default: 25)",
    )
    args = parser.parse_args()

    all_jobs: dict[str, dict] = {}

    for keyword in SEARCH_KEYWORDS:
        logger.info("Fetching: %r", keyword)
        items = fetch_keyword(keyword, args.results_per_keyword)
        new_count = 0
        for item in items:
            job = normalize(item)
            if job and job["id"] not in all_jobs:
                all_jobs[job["id"]] = job
                new_count += 1
        logger.info("  → %d returned, %d new unique (total: %d)", len(items), new_count, len(all_jobs))

    jobs_list = list(all_jobs.values())

    if not jobs_list:
        logger.error("No jobs fetched — check network connection or USAJobs API status")
        sys.exit(1)

    OUTPUT_PATH.write_text(json.dumps(jobs_list, indent=2))
    logger.info("Saved %d unique jobs → %s  (%.1f KB)", len(jobs_list), OUTPUT_PATH, OUTPUT_PATH.stat().st_size / 1024)


if __name__ == "__main__":
    main()
