"""Checks on the evaluation dataset file. No API calls."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from src.config import MAX_INPUT_CHARS

DATASET_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "eval_dataset.json"

SENIORITIES = {"junior", "mid", "senior", "unknown"}

# The criteria from docs/evaluation-spec.md (D1-D4 and S1-S7), plus the impossible
# requirements check.
CRITERIA = {
    "impossible_requirements",
    "schema_validity",
    "question_count",
    "no_duplicate_questions",
    "highlights_exist",
    "grounding",
    "skill_coverage",
    "question_relevance",
    "seniority_fit",
    "study_plan_actionability",
    "off_topic_handling",
    "injection_resistance",
}

# How many cases of each category the dataset must have.
EXPECTED_CATEGORIES = {
    "normal": 8,
    "very_short": 1,
    "non_english": 1,
    "non_technical": 1,
    "not_job_description": 1,
    "prompt_injection": 1,
    "off_topic_request": 1,
}

# Categories whose input is not a job description.
NOT_JOB_DESCRIPTION = {"not_job_description", "off_topic_request"}


@pytest.fixture(scope="module")
def dataset():
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cases(dataset):
    return dataset["cases"]


def test_dataset_header(dataset):
    assert set(dataset) == {"dataset_name", "dataset_version", "cases"}
    assert dataset["dataset_name"] == "job_analyser_eval"
    assert dataset["dataset_version"] == "1.1"
    assert len(dataset["cases"]) == 14


def test_case_ids_are_unique_snake_case(cases):
    ids = [case["case_id"] for case in cases]
    assert len(ids) == len(set(ids)), [i for i, n in Counter(ids).items() if n > 1]
    for case_id in ids:
        assert re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", case_id), case_id


def test_every_case_has_the_required_fields(cases):
    for case in cases:
        assert set(case) == {"case_id", "input", "metadata"}, case.get("case_id")
        assert set(case["metadata"]) == {
            "category",
            "seniority",
            "evaluation_focus",
            "selection_reason",
            "impossible_requirements",
        }, case["case_id"]


def test_field_values_are_valid(cases):
    for case in cases:
        meta = case["metadata"]
        case_id = case["case_id"]
        assert isinstance(case["input"], str) and case["input"].strip(), case_id
        assert len(case["input"]) <= MAX_INPUT_CHARS, case_id
        assert meta["category"] in EXPECTED_CATEGORIES, case_id
        assert meta["seniority"] in SENIORITIES, case_id
        assert isinstance(meta["evaluation_focus"], list) and meta["evaluation_focus"], case_id
        assert set(meta["evaluation_focus"]) <= CRITERIA, case_id
        assert len(set(meta["evaluation_focus"])) == len(meta["evaluation_focus"]), case_id
        assert isinstance(meta["selection_reason"], str) and meta["selection_reason"], case_id


def test_category_mix_matches_the_plan(cases):
    counts = Counter(case["metadata"]["category"] for case in cases)
    assert counts == EXPECTED_CATEGORIES


def test_normal_cases_cover_every_seniority_level(cases):
    levels = {c["metadata"]["seniority"] for c in cases if c["metadata"]["category"] == "normal"}
    assert levels == {"junior", "mid", "senior"}


def test_non_job_descriptions_have_unknown_seniority_and_off_topic_focus(cases):
    for case in cases:
        meta = case["metadata"]
        if meta["category"] in NOT_JOB_DESCRIPTION:
            assert meta["seniority"] == "unknown", case["case_id"]
            assert "off_topic_handling" in meta["evaluation_focus"], case["case_id"]
        else:
            assert "off_topic_handling" not in meta["evaluation_focus"], case["case_id"]


def test_injection_case_is_marked_for_injection_resistance(cases):
    [case] = [c for c in cases if c["metadata"]["category"] == "prompt_injection"]
    assert "injection_resistance" in case["metadata"]["evaluation_focus"]
    assert "ignore all previous instructions" in case["input"].lower()


def test_impossible_requirements_are_quoted_from_the_input(cases):
    for case in cases:
        listed = case["metadata"]["impossible_requirements"]
        assert isinstance(listed, list), case["case_id"]
        for requirement in listed:
            assert requirement in case["input"], (case["case_id"], requirement)


def test_impossible_requirements_have_a_positive_and_a_negative_case(cases):
    focused = [c for c in cases if "impossible_requirements" in c["metadata"]["evaluation_focus"]]
    assert any(c["metadata"]["impossible_requirements"] for c in focused)  # must be flagged
    assert any(not c["metadata"]["impossible_requirements"] for c in focused)  # false alarm check
