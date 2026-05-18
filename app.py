from __future__ import annotations

import math
from typing import Any, cast

import pandas as pd
import streamlit as st

from services.scoring import UserProfile, parse_history, score_matches
from services.usnews_client import load_school_data


SCHOOL_TYPES: dict[str, str] = {
    "Elementary school": "elementary",
    "Middle school": "middle",
    "High school": "high",
    "College": "college",
}

STATES: list[str] = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS",
    "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK",
    "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV",
    "WI", "WY",
]


st.set_page_config(page_title="Education Matcher", page_icon="ED", layout="wide")


@st.cache_data(ttl=60 * 60)
def cached_school_data(school_type: str, state: str, force_sample: bool) -> pd.DataFrame:
    return load_school_data(school_type=school_type, state=state, force_sample=force_sample)


def main() -> None:
    st.title("Education Matching & Ranking")
    st.caption("Internal MVP using U.S. News-style data, five-year trends, and fit-based explanations.")

    with st.sidebar:
        st.header("Search Profile")
        selected_label = cast(str, st.selectbox("School level", list(SCHOOL_TYPES.keys())))
        school_type = SCHOOL_TYPES[selected_label]
        state = cast(str, st.selectbox("State", STATES, index=STATES.index("CA")))
        city = cast(str, st.text_input("Preferred city", placeholder="Optional"))
        environment = cast(str, st.selectbox("Desired environment", ["Any", "urban", "suburban", "rural"]))
        quality_priority = cast(
            str,
            st.radio(
                "School quality priority",
                ["Balanced", "Highest current quality", "Long-term stability", "Improving schools"],
            ),
        )

        if school_type == "college":
            budget = cast(int, st.slider("Annual tuition budget", 0, 90000, 55000, step=1000))
            income = cast(int, st.slider("Household income range", 0, 350000, 120000, step=5000))
        else:
            budget = cast(int, st.slider("Target family income / cost-of-living fit", 0, 300000, 120000, step=5000))
            income = budget

        st.subheader("Fit Preferences")
        program_options = program_choices(school_type)
        preferred_programs = cast(list[str], st.multiselect("Programs or interests", program_options))

        max_ratio = cast(int, st.slider("Maximum student-teacher ratio", 8, 30, 20))
        min_safety = cast(int, st.slider("Minimum safety score", 0, 100, 75))
        min_diversity = cast(float, st.slider("Minimum diversity index", 0.0, 1.0, 0.45, step=0.05))

        gpa: float | None = None
        sat: int | None = None
        act: int | None = None
        intended_major: str | None = None
        admissions_preference: str | None = None
        if school_type == "college":
            st.subheader("College Admissions")
            gpa = cast(float, st.number_input("GPA", min_value=0.0, max_value=4.5, value=3.5, step=0.05))
            sat = cast(int, st.number_input("SAT", min_value=400, max_value=1600, value=1250, step=10))
            act = cast(int, st.number_input("ACT", min_value=1, max_value=36, value=27, step=1))
            intended_major = cast(str, st.selectbox("Intended major", program_options))
            admissions_preference = cast(
                str,
                st.radio("Admissions probability", ["Balanced", "More safety schools", "More reaches"]),
            )
            if intended_major and intended_major not in preferred_programs:
                preferred_programs.append(intended_major)

        force_sample = cast(bool, st.toggle("Use sample data only", value=True))

    profile = UserProfile(
        school_type=school_type,
        state=state,
        city=city.strip(),
        budget=float(budget),
        income=float(income),
        environment=environment,
        quality_priority=quality_priority,
        preferred_programs=preferred_programs,
        max_student_teacher_ratio=float(max_ratio),
        min_safety_score=float(min_safety),
        min_diversity_index=float(min_diversity),
        gpa=float(gpa) if gpa is not None else None,
        sat=float(sat) if sat is not None else None,
        act=float(act) if act is not None else None,
        intended_major=intended_major,
        admissions_preference=admissions_preference,
    )

    df = cached_school_data(school_type, state, force_sample)
    df = normalize_dataframe(df)
    filtered = df[(df["school_type"] == school_type) & (df["state"] == state)].copy()

    if filtered.empty:
        st.warning("No schools matched the selected level and state in the current data source.")
        st.stop()

    ranked = score_matches(filtered, profile)
    show_results(ranked, school_type)


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    for column in ["school_type", "state", "city", "environment"]:
        if column in df:
            df[column] = df[column].fillna("").astype(str)
    return df


def show_results(ranked: pd.DataFrame, school_type: str) -> None:
    st.subheader(f"{len(ranked)} Ranked Matches")

    table_columns = [
        "name", "city", "environment", "match_score", "trend_adjusted_score",
        "current_score", "trend_label", "fit_score",
    ]
    if school_type == "college":
        table_columns.append("admissions_match")
    st.dataframe(
        ranked[table_columns].rename(columns=display_name),
        hide_index=True,
        use_container_width=True,
    )

    st.divider()
    for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
        with st.expander(f"#{rank} {cell_text(row, 'name')} - Match score {cell_text(row, 'match_score')}"):
            render_school_detail(row, school_type)


def render_school_detail(row: pd.Series, school_type: str) -> None:
    overview_cols = st.columns(4)
    overview_cols[0].metric("Trend-adjusted score", cell_text(row, "trend_adjusted_score"))
    overview_cols[1].metric("Current score", cell_text(row, "current_score"))
    overview_cols[2].metric("Five-year average", cell_text(row, "five_year_average"))
    overview_cols[3].metric("Consistency", cell_text(row, "consistency_score"))

    st.write("**Why this matched**")
    for reason in row_reasons(row):
        st.write(f"- {reason}")

    ranking_history = parse_history(row.get("ranking_history"))
    score_history = parse_history(row.get("score_history"))
    history_df = make_history_dataframe(ranking_history, score_history)

    chart_col, profile_col = st.columns([2, 1])
    with chart_col:
        st.write("**Recent ranking and score history**")
        st.line_chart(history_df.set_index("Year")[["Score"]], use_container_width=True)
        st.dataframe(history_df, hide_index=True, use_container_width=True)
    with profile_col:
        st.write("**School profile**")
        st.write(f"Level: {cell_text(row, 'school_type').title()}")
        st.write(f"Location: {cell_text(row, 'city')}, {cell_text(row, 'state')}")
        st.write(f"Environment: {cell_text(row, 'environment')}")
        st.write(f"Safety score: {cell_text(row, 'safety_score')}")
        st.write(f"Student-teacher ratio: {cell_text(row, 'student_teacher_ratio')}")
        st.write(f"Diversity index: {cell_text(row, 'diversity_index')}")
        if school_type == "college":
            st.write(f"Acceptance rate: {format_percent(row.get('acceptance_rate'))}")
            st.write(f"Average GPA: {cell_text(row, 'avg_gpa')}")
            st.write(f"Average SAT/ACT: {cell_text(row, 'avg_sat')} / {cell_text(row, 'avg_act')}")

    st.write("**Contact**")
    st.write(f"Website: {cell_text(row, 'website')}")
    st.write(f"Best email: {cell_text(row, 'email')}")
    st.write(f"Phone: {cell_text(row, 'phone')}")
    st.write(f"Address: {cell_text(row, 'address')}")


def program_choices(school_type: str) -> list[str]:
    if school_type == "college":
        return [
            "Business", "Biology", "Computer Science", "Data Science", "Economics",
            "Education", "Engineering", "Nursing",
        ]
    if school_type == "high":
        return ["AP", "IB", "STEM", "Arts", "Athletics", "Internships", "Health Sciences"]
    if school_type == "middle":
        return ["Robotics", "Band", "Honors", "Arts", "Debate", "Counseling"]
    return ["STEM", "Arts", "Gifted", "Dual Language", "After School", "Special Education"]


def make_history_dataframe(ranking_history: list[Any], score_history: list[Any]) -> pd.DataFrame:
    count = max(len(ranking_history), len(score_history), 1)
    return pd.DataFrame(
        {
            "Year": recent_year_labels(count),
            "Ranking": pad_history(ranking_history, count),
            "Score": pad_history(score_history, count),
        }
    )


def recent_year_labels(count: int) -> list[int]:
    years = list(range(2022, 2027))
    if count <= len(years):
        return years[-count:]
    return list(range(2027 - count, 2027))


def pad_history(values: list[Any], count: int) -> list[Any]:
    recent_values = values[-count:]
    return [None] * (count - len(recent_values)) + recent_values


def row_reasons(row: pd.Series) -> list[str]:
    reasons = row.get("match_reasons", [])
    if isinstance(reasons, list):
        return [str(reason) for reason in reasons]
    if is_missing(reasons):
        return []
    return [str(reasons)]


def cell_text(row: pd.Series, column: str, default: str = "N/A") -> str:
    value = row.get(column, default)
    if is_missing(value):
        return default
    return str(value)


def display_name(column: str) -> str:
    return column.replace("_", " ").title()


def format_percent(value: object) -> str:
    if is_missing(value):
        return "N/A"
    if not isinstance(value, (str, int, float)):
        return "N/A"
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return "N/A"


def is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return value.strip() == ""
    return False


if __name__ == "__main__":
    main()
