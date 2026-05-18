from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class UserProfile:
    school_type: str
    state: str
    city: str
    budget: float
    income: float
    environment: str
    quality_priority: str
    preferred_programs: list[str]
    max_student_teacher_ratio: float | None = None
    min_safety_score: float | None = None
    min_diversity_index: float | None = None
    gpa: float | None = None
    sat: float | None = None
    act: float | None = None
    intended_major: str | None = None
    admissions_preference: str | None = None


def parse_history(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def five_year_trend_score(row: pd.Series) -> dict[str, Any]:
    rankings = [float(v) for v in parse_history(row.get("ranking_history"))[-5:] if v is not None]
    scores = [float(v) for v in parse_history(row.get("score_history"))[-5:] if v is not None]
    category_history = parse_history(row.get("category_metrics_history"))[-5:]

    current_score = scores[-1] if scores else 50.0
    score_avg = float(np.mean(scores)) if scores else current_score
    score_stability = _stability_score(scores, scale=12)
    score_trend = _linear_trend(scores)

    rank_score = 50.0
    rank_stability = 50.0
    rank_trend = 0.0
    if rankings:
        current_rank = rankings[-1]
        rank_score = max(0.0, min(100.0, 100.0 - (current_rank - 1.0) / 2.0))
        rank_stability = _stability_score(rankings, scale=25)
        rank_trend = -_linear_trend(rankings)

    category_score = _category_history_score(category_history)
    consistency = (score_stability * 0.6) + (rank_stability * 0.4)
    trend_bonus = max(-8.0, min(8.0, (score_trend * 1.4) + (rank_trend * 0.35)))

    trend_adjusted = (
        current_score * 0.35
        + score_avg * 0.20
        + rank_score * 0.15
        + consistency * 0.15
        + category_score * 0.10
        + 50.0 * 0.05
        + trend_bonus
    )

    label = trend_label(score_trend, rank_trend, consistency)
    return {
        "trend_adjusted_score": round(max(0.0, min(100.0, trend_adjusted)), 1),
        "current_score": round(current_score, 1),
        "five_year_average": round(score_avg, 1),
        "consistency_score": round(consistency, 1),
        "score_trend": round(score_trend, 2),
        "rank_trend": round(rank_trend, 2),
        "trend_label": label,
    }


def score_matches(df: pd.DataFrame, profile: UserProfile) -> pd.DataFrame:
    records: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        trend = five_year_trend_score(row)
        fit_score, reasons = fit_component(row, profile)
        admissions_label, admissions_points = college_admissions_fit(row, profile)

        final_score = trend["trend_adjusted_score"] * 0.62 + fit_score * 0.30 + admissions_points * 0.08
        if profile.school_type == "college":
            reasons.append(f"college admissions profile is a {admissions_label} match")

        trend_reason = trend_reason_text(trend)
        if trend_reason:
            reasons.insert(0, trend_reason)

        record: dict[str, Any] = series_to_string_key_dict(row)
        record.update(trend)
        record["fit_score"] = round(fit_score, 1)
        record["match_score"] = round(final_score, 1)
        record["admissions_match"] = admissions_label if profile.school_type == "college" else ""
        record["match_reasons"] = reasons
        records.append(record)

    return pd.DataFrame(records).sort_values("match_score", ascending=False)


def series_to_string_key_dict(row: pd.Series) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key, value in row.items():
        record[str(key)] = value
    return record


def fit_component(row: pd.Series, profile: UserProfile) -> tuple[float, list[str]]:
    score = 50.0
    reasons: list[str] = []

    if row.get("state") == profile.state:
        score += 12
        reasons.append("good state fit")
    if profile.city and str(row.get("city", "")).lower() == profile.city.lower():
        score += 8
        reasons.append("good geographic fit")
    if profile.environment != "Any" and row.get("environment") == profile.environment:
        score += 10
        reasons.append(f"matches desired {profile.environment} environment")

    relevant_cost = row.get("tuition") if profile.school_type == "college" else row.get("median_family_income")
    if not pd.isna(relevant_cost):
        if float(relevant_cost) <= profile.budget:
            score += 10
            reasons.append("fits stated budget range")
        elif float(relevant_cost) <= profile.budget * 1.15:
            score += 4
            reasons.append("near stated budget range")

    programs = _split_semicolon(row.get("programs"))
    if profile.school_type == "college":
        programs += _split_semicolon(row.get("majors"))
    matched_programs = sorted(set(p.lower() for p in profile.preferred_programs) & set(p.lower() for p in programs))
    if matched_programs:
        score += min(12, 4 * len(matched_programs))
        reasons.append("program fit: " + ", ".join(matched_programs[:3]))

    if profile.max_student_teacher_ratio and not pd.isna(row.get("student_teacher_ratio")):
        if float(row["student_teacher_ratio"]) <= profile.max_student_teacher_ratio:
            score += 6
            reasons.append("student-teacher ratio fit")
    if profile.min_safety_score and not pd.isna(row.get("safety_score")):
        if float(row["safety_score"]) >= profile.min_safety_score:
            score += 6
            reasons.append("meets safety preference")
    if profile.min_diversity_index and not pd.isna(row.get("diversity_index")):
        if float(row["diversity_index"]) >= profile.min_diversity_index:
            score += 5
            reasons.append("demographic diversity fit")

    if profile.quality_priority == "Highest current quality":
        score += min(8, max(0, (float(row.get("current_score", 75) or 75) - 80) / 2))
    elif profile.quality_priority == "Long-term stability":
        score += min(8, max(0, (float(row.get("consistency_score", 75) or 75) - 75) / 3))
    elif profile.quality_priority == "Improving schools":
        score += min(8, max(0, float(row.get("score_trend", 0) or 0) * 2))

    return max(0.0, min(100.0, score)), reasons


def college_admissions_fit(row: pd.Series, profile: UserProfile) -> tuple[str, float]:
    if profile.school_type != "college":
        return "", 50.0

    deltas = []
    if profile.gpa and not pd.isna(row.get("avg_gpa")):
        deltas.append((profile.gpa - float(row["avg_gpa"])) / 0.35)
    if profile.sat and not pd.isna(row.get("avg_sat")):
        deltas.append((profile.sat - float(row["avg_sat"])) / 120)
    if profile.act and not pd.isna(row.get("avg_act")):
        deltas.append((profile.act - float(row["avg_act"])) / 3)

    academic_delta = float(np.mean(deltas)) if deltas else 0.0
    acceptance_rate = row.get("acceptance_rate")
    selectivity = 0.0 if pd.isna(acceptance_rate) else 0.5 - float(acceptance_rate)
    fit_index = academic_delta - selectivity

    if fit_index >= 0.8:
        return "safety", 92.0
    if fit_index >= -0.25:
        return "target", 78.0
    return "reach", 58.0


def trend_label(score_trend: float, rank_trend: float, consistency: float) -> str:
    if consistency >= 84 and score_trend >= -0.2:
        return "stable high performer"
    if score_trend >= 1.2 or rank_trend >= 4:
        return "improving"
    if score_trend <= -1.2 or rank_trend <= -4:
        return "declining"
    return "steady"


def trend_reason_text(trend: dict[str, Any]) -> str:
    if trend["trend_label"] == "stable high performer":
        return "strong long-term ranking stability"
    if trend["trend_label"] == "improving":
        return "improving over the last five years"
    if trend["trend_label"] == "declining":
        return "recent trend needs review"
    return "steady five-year performance"


def _linear_trend(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values))
    return float(np.polyfit(x, values, 1)[0])


def _stability_score(values: list[float], scale: float) -> float:
    if len(values) < 2:
        return 70.0
    std = float(np.std(values))
    return max(0.0, min(100.0, 100.0 - std * scale))


def _category_history_score(history: list[Any]) -> float:
    values: list[float] = []
    for year in history:
        if isinstance(year, dict):
            values.extend(float(v) for v in year.values() if _is_number(v))
    return float(np.mean(values)) if values else 70.0


def _split_semicolon(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def _is_number(value: Any) -> bool:
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False
