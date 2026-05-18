from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests


SAMPLE_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_schools.csv"


def load_school_data(
    school_type: str | None = None,
    state: str | None = None,
    force_sample: bool = False,
) -> pd.DataFrame:
    """Load school records from a configured API endpoint or the bundled sample CSV."""
    api_url = os.getenv("USNEWS_API_URL")
    api_key = os.getenv("USNEWS_API_KEY")

    if api_url and not force_sample:
        try:
            records = fetch_usnews_records(api_url, api_key, school_type, state)
            if records:
                return pd.DataFrame([normalize_api_school(record) for record in records])
        except requests.RequestException:
            pass

    return load_sample_data()


def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DATA_PATH)


def fetch_usnews_records(
    api_url: str,
    api_key: str | None,
    school_type: str | None,
    state: str | None,
) -> list[dict[str, Any]]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    params: dict[str, str] = {}
    if school_type:
        params["school_type"] = school_type
    if state:
        params["state"] = state

    response = requests.get(api_url, headers=headers, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "schools", "data", "items"):
            if isinstance(payload.get(key), list):
                return payload[key]
    return []


def normalize_api_school(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize a likely U.S. News-style school record into the app schema."""
    history = record.get("history", {})
    contact = record.get("contact", {})
    academics = record.get("academics", {})
    admissions = record.get("admissions", {})

    return {
        "school_id": record.get("id") or record.get("school_id") or record.get("slug"),
        "name": record.get("name") or record.get("school_name"),
        "school_type": record.get("school_type") or record.get("level"),
        "state": record.get("state") or record.get("state_code"),
        "city": record.get("city"),
        "environment": record.get("environment") or record.get("setting"),
        "budget_min": record.get("budget_min"),
        "budget_max": record.get("budget_max"),
        "tuition": record.get("tuition") or record.get("cost"),
        "median_family_income": record.get("median_family_income"),
        "programs": ";".join(record.get("programs", []))
        if isinstance(record.get("programs"), list)
        else record.get("programs"),
        "safety_score": record.get("safety_score"),
        "student_teacher_ratio": record.get("student_teacher_ratio"),
        "diversity_index": record.get("diversity_index"),
        "graduation_rate": academics.get("graduation_rate") or record.get("graduation_rate"),
        "acceptance_rate": admissions.get("acceptance_rate") or record.get("acceptance_rate"),
        "avg_gpa": admissions.get("avg_gpa") or record.get("avg_gpa"),
        "avg_sat": admissions.get("avg_sat") or record.get("avg_sat"),
        "avg_act": admissions.get("avg_act") or record.get("avg_act"),
        "majors": ";".join(record.get("majors", []))
        if isinstance(record.get("majors"), list)
        else record.get("majors"),
        "website": contact.get("website") or record.get("website"),
        "email": contact.get("email") or record.get("email"),
        "phone": contact.get("phone") or record.get("phone"),
        "address": contact.get("address") or record.get("address"),
        "ranking_history": json.dumps(history.get("rankings") or record.get("ranking_history") or []),
        "score_history": json.dumps(history.get("scores") or record.get("score_history") or []),
        "category_metrics_history": json.dumps(
            history.get("category_metrics") or record.get("category_metrics_history") or []
        ),
    }
