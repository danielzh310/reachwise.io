from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from bs4.element import Tag


DEFAULT_USER_AGENT = "ReachwiseEducationMatcher/0.1 (+internal data review)"
DEFAULT_OUTPUT_PATH = Path("data") / "public_page_import.csv"
DEFAULT_CACHE_DIR = Path("data") / "page_cache"

APP_COLUMNS = [
    "school_id",
    "name",
    "school_type",
    "state",
    "city",
    "environment",
    "budget_min",
    "budget_max",
    "tuition",
    "median_family_income",
    "programs",
    "safety_score",
    "student_teacher_ratio",
    "diversity_index",
    "graduation_rate",
    "acceptance_rate",
    "avg_gpa",
    "avg_sat",
    "avg_act",
    "majors",
    "website",
    "email",
    "phone",
    "address",
    "ranking_history",
    "score_history",
    "category_metrics_history",
]


@dataclass(frozen=True)
class ImportConfig:
    urls: list[str]
    school_type: str
    state: str
    output_path: Path = DEFAULT_OUTPUT_PATH
    cache_dir: Path = DEFAULT_CACHE_DIR
    user_agent: str = DEFAULT_USER_AGENT
    delay_seconds: float = 3.0
    use_cache: bool = True


def import_public_pages(config: ImportConfig) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    session = requests.Session()
    session.headers.update({"User-Agent": config.user_agent, "Accept": "text/html"})

    for index, url in enumerate(config.urls):
        ensure_allowed(url, config.user_agent, session)
        html = load_html(url, config, session)
        rows.extend(extract_school_rows(html, url, config.school_type, config.state))

        if index < len(config.urls) - 1:
            time.sleep(config.delay_seconds)

    write_csv(rows, config.output_path)
    return rows


def ensure_allowed(url: str, user_agent: str, session: requests.Session) -> None:
    parsed = urlparse(url)
    robots_url = urljoin(f"{parsed.scheme}://{parsed.netloc}", "/robots.txt")
    parser = RobotFileParser()

    response = session.get(robots_url, timeout=20)
    response.raise_for_status()
    parser.parse(response.text.splitlines())

    if not parser.can_fetch(user_agent, url):
        raise PermissionError(f"robots.txt does not allow fetching {url}")


def load_html(url: str, config: ImportConfig, session: requests.Session) -> str:
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = config.cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()}.html"

    if config.use_cache and cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    response = session.get(url, timeout=30)
    response.raise_for_status()
    html = response.text
    cache_path.write_text(html, encoding="utf-8")
    return html


def extract_school_rows(html: str, source_url: str, school_type: str, state: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict[str, Any]] = []

    rows.extend(extract_school_card_rows(soup, source_url, school_type, state))

    for table_node in soup.find_all("table"):
        if not isinstance(table_node, Tag):
            continue

        headers = [text.lower() for text in child_text(table_node, "th")]
        if not looks_like_ranking_table(headers):
            continue

        for row_node in table_node.find_all("tr"):
            if not isinstance(row_node, Tag):
                continue

            cells = child_text(row_node, ["td", "th"])
            if len(cells) < 2 or cells[0].lower() in headers:
                continue
            record = normalize_table_row(cells, headers, source_url, school_type, state)
            if record:
                rows.append(record)

    return rows


def extract_school_card_rows(
    soup: BeautifulSoup,
    source_url: str,
    school_type: str,
    state: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for card_node in soup.select("div.info-div"):
        if not isinstance(card_node, Tag):
            continue

        record = normalize_card_row(card_node, source_url, school_type, state)
        if record:
            rows.append(record)

    return rows


def normalize_card_row(
    card_node: Tag,
    source_url: str,
    school_type: str,
    state: str,
) -> dict[str, Any] | None:
    name = tag_text(card_node.find("h3"))
    if not name:
        return None

    link = card_node.find("a", href=True)
    website = str(link["href"]) if isinstance(link, Tag) and link.has_attr("href") else source_url

    location_parts = [tag.get_text(" ", strip=True) for tag in card_node.find_all("p", class_="dQpau")]
    city = ""
    district = ""
    if location_parts:
        city = location_parts[0].split(",")[0].strip()
    if len(location_parts) > 1:
        district = location_parts[1].strip()

    card_text = card_node.get_text(" ", strip=True)
    rank = parse_rank(card_text)
    ratio = parse_student_teacher_ratio(card_text)
    enrollment = parse_labeled_number(card_text, "Enrollment")
    setting = parse_setting(card_text)

    category_metrics: dict[str, Any] = {}
    if enrollment is not None:
        category_metrics["enrollment"] = enrollment

    record = {column: "" for column in APP_COLUMNS}
    record.update(
        {
            "school_id": slugify(f"{school_type}-{state}-{name}"),
            "name": name,
            "school_type": school_type,
            "state": state,
            "city": city,
            "environment": setting,
            "programs": district,
            "student_teacher_ratio": ratio if ratio is not None else "",
            "website": website,
            "ranking_history": json.dumps([rank] if rank is not None else []),
            "score_history": "[]",
            "category_metrics_history": json.dumps([category_metrics] if category_metrics else []),
        }
    )
    return record


def tag_text(node: Tag | Any) -> str:
    if isinstance(node, Tag):
        return node.get_text(" ", strip=True)
    return ""


def child_text(parent: Tag, names: str | list[str]) -> list[str]:
    values: list[str] = []
    for node in parent.find_all(names):
        if isinstance(node, Tag):
            values.append(node.get_text(" ", strip=True))
    return values


def looks_like_ranking_table(headers: list[str]) -> bool:
    header_text = " ".join(headers)
    return bool(headers) and any(term in header_text for term in ("rank", "school", "name"))


def normalize_table_row(
    cells: list[str],
    headers: list[str],
    source_url: str,
    school_type: str,
    state: str,
) -> dict[str, Any] | None:
    header_map = {header: index for index, header in enumerate(headers)}
    name = first_present(cells, header_map, ["school", "school name", "name"])
    rank = first_present(cells, header_map, ["rank", "ranking"])
    score = first_present(cells, header_map, ["score", "overall score"])

    if not name:
        return None

    ranking_history = [parse_number(rank)] if parse_number(rank) is not None else []
    score_history = [parse_number(score)] if parse_number(score) is not None else []

    record = {column: "" for column in APP_COLUMNS}
    record.update(
        {
            "school_id": slugify(f"{school_type}-{state}-{name}"),
            "name": name,
            "school_type": school_type,
            "state": state,
            "website": source_url,
            "ranking_history": json.dumps(ranking_history),
            "score_history": json.dumps(score_history),
            "category_metrics_history": "[]",
        }
    )
    return record


def first_present(cells: list[str], header_map: dict[str, int], candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate in header_map and header_map[candidate] < len(cells):
            return cells[header_map[candidate]].strip()
    return ""


def parse_number(value: str) -> float | None:
    clean = value.replace("#", "").replace(",", "").strip()
    try:
        return float(clean)
    except ValueError:
        return None


def parse_rank(value: str) -> float | None:
    match = re.search(r"#\s*([0-9,]+)\s+in\s+", value)
    if not match:
        return None
    return parse_number(match.group(1))


def parse_labeled_number(value: str, label: str) -> int | None:
    match = re.search(rf"{re.escape(label)}\s+([0-9,]+)", value)
    if not match:
        return None
    number = parse_number(match.group(1))
    return int(number) if number is not None else None


def parse_student_teacher_ratio(value: str) -> float | None:
    match = re.search(r"Student-Teacher Ratio\s+([0-9.]+)\s*:\s*1", value)
    if not match:
        return None
    return parse_number(match.group(1))


def parse_setting(value: str) -> str:
    match = re.search(r"in a ([^.]+?) setting", value)
    if not match:
        return ""
    setting = match.group(1).strip().lower()
    if "city" in setting:
        return "urban"
    if "suburb" in setting:
        return "suburban"
    if "rural" in setting:
        return "rural"
    return setting


def slugify(value: str) -> str:
    return "-".join("".join(char.lower() if char.isalnum() else " " for char in value).split())


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=APP_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import public school ranking pages into reviewable CSV.")
    parser.add_argument("urls", nargs="+", help="Public pages to import.")
    parser.add_argument("--school-type", required=True, choices=["elementary", "middle", "high", "college"])
    parser.add_argument("--state", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ImportConfig(
        urls=args.urls,
        school_type=args.school_type,
        state=args.state.upper(),
        output_path=args.output,
        delay_seconds=args.delay,
        use_cache=not args.no_cache,
    )
    rows = import_public_pages(config)
    print(f"Wrote {len(rows)} rows to {config.output_path}")


if __name__ == "__main__":
    main()
