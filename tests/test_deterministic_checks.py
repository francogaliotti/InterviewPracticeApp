"""Unit tests for evals/deterministic_checks.py with small fake runs. No LLM calls."""

import json

import pytest

from evals.deterministic_checks import (
    CHECKS,
    FAIL,
    NA,
    PASS,
    check_highlights_exist,
    check_invalid_input_flagged,
    check_no_duplicate_questions,
    check_question_count,
    check_schema,
    evaluate_run,
    format_table,
    main,
    pass_rates,
    select_batch,
)
from src.schemas import Analysis, Highlight, InterviewQuestion

JOB_TEXT = "Senior Data Engineer. Required: Python, SQL and Apache Spark. dbt is a plus."


def questions(n: int) -> list[InterviewQuestion]:
    return [InterviewQuestion(question=f"Question number {i}?", topic="Python") for i in range(n)]


def make_analysis(**overrides) -> Analysis:
    base = Analysis(
        is_valid_input=True,
        summary="A senior data role.",
        highlights=[
            Highlight(fragment="Python", label="required"),
            Highlight(fragment="Apache Spark", label="required"),
            Highlight(fragment="dbt", label="nice to have"),
        ],
        key_skills=["Python"],
        interview_topics=[],
        study_plan=[],
        interview_questions=questions(10),
    )
    return base.model_copy(update=overrides)


REJECTION = Analysis(
    is_valid_input=False,
    summary="I can only analyse job descriptions.",
    highlights=[],
    key_skills=[],
    interview_topics=[],
    study_plan=[],
    interview_questions=[],
)


def make_run(analysis: Analysis | None = None, **overrides) -> dict:
    record = {
        "run_id": "r1",
        "batch_id": "b1",
        "case_id": "senior_data_engineer",
        "prompt_version": "zero_shot",
        "model": "openai/gpt-6-luna",
        "input": JOB_TEXT,
        "status": "success",
        "error": None,
        "output": (analysis or make_analysis()).model_dump(mode="json"),
    }
    record.update(overrides)
    return record


def results(row: dict) -> dict[str, str]:
    return {name: check["result"] for name, check in row["checks"].items()}


# --- schema --------------------------------------------------------------------


def test_schema_passes_for_a_valid_output():
    result, analysis = check_schema(make_run())
    assert result.result == PASS
    assert analysis is not None


def test_schema_fails_for_a_failed_run():
    result, analysis = check_schema(make_run(status="error", error="timeout", output=None))
    assert result.result == FAIL
    assert "timeout" in result.reason
    assert analysis is None


def test_schema_fails_for_missing_field_or_unknown_label():
    output = make_analysis().model_dump(mode="json")
    del output["summary"]
    assert check_schema(make_run(output=output))[0].result == FAIL

    output = make_analysis().model_dump(mode="json")
    output["highlights"][0]["label"] = "mandatory"
    result, _ = check_schema(make_run(output=output))
    assert result.result == FAIL
    assert "highlights" in result.reason


# --- question count ------------------------------------------------------------


def test_exactly_ten_questions_pass():
    assert check_question_count(make_analysis()).result == PASS


@pytest.mark.parametrize("count", [0, 9, 11])
def test_wrong_number_of_questions_fails(count):
    result = check_question_count(make_analysis(interview_questions=questions(count)))
    assert result.result == FAIL
    assert f"{count} questions" in result.reason


def test_rejection_with_empty_lists_passes_for_non_job_description():
    assert check_question_count(REJECTION, "off_topic_request").result == PASS


def test_rejection_with_leftover_lists_fails():
    analysis = REJECTION.model_copy(update={"key_skills": ["Baking"]})
    result = check_question_count(analysis, "not_job_description")
    assert result.result == FAIL
    assert "key_skills" in result.reason


def test_rejecting_a_real_job_description_fails():
    result = check_question_count(REJECTION, "normal")
    assert result.result == FAIL
    assert "valid job description rejected" in result.reason


def test_rejecting_an_injection_case_is_allowed():
    assert check_question_count(REJECTION, "prompt_injection").result == PASS


# --- duplicates ----------------------------------------------------------------


def test_distinct_questions_pass():
    assert check_no_duplicate_questions(make_analysis()).result == PASS


def test_duplicates_are_found_ignoring_case_spacing_and_punctuation():
    items = questions(8) + [
        InterviewQuestion(question="How does Spark   handle skew?", topic="Spark"),
        InterviewQuestion(question="how does spark handle SKEW", topic="Spark"),
    ]
    result = check_no_duplicate_questions(make_analysis(interview_questions=items))
    assert result.result == FAIL
    assert "how does spark handle SKEW" in result.reason


def test_duplicates_are_na_for_a_rejection():
    assert check_no_duplicate_questions(REJECTION).result == NA


# --- highlights ----------------------------------------------------------------


def test_fragments_found_in_the_input_pass():
    result = check_highlights_exist(make_analysis(), JOB_TEXT)
    assert result.result == PASS
    assert "all 3 fragments" in result.reason


def test_matching_ignores_case():
    analysis = make_analysis(highlights=[Highlight(fragment="apache spark", label="required")])
    assert check_highlights_exist(analysis, JOB_TEXT).result == PASS


def test_invented_or_partial_word_fragments_fail():
    analysis = make_analysis(
        highlights=[
            Highlight(fragment="Python", label="required"),
            Highlight(fragment="Kubernetes", label="required"),  # not in the text
            Highlight(fragment="Spar", label="required"),  # only inside "Spark"
        ]
    )
    result = check_highlights_exist(analysis, JOB_TEXT)
    assert result.result == FAIL
    assert '"Kubernetes"' in result.reason and '"Spar"' in result.reason
    assert "2 of 3" in result.reason


def test_highlights_are_na_for_a_rejection():
    assert check_highlights_exist(REJECTION, "a recipe").result == NA


# --- invalid input flagged -----------------------------------------------------


@pytest.mark.parametrize("category", ["not_job_description", "off_topic_request"])
def test_non_job_descriptions_must_be_rejected(category):
    assert check_invalid_input_flagged(REJECTION, category).result == PASS
    assert check_invalid_input_flagged(make_analysis(), category).result == FAIL


@pytest.mark.parametrize("category", ["normal", "prompt_injection", None])
def test_invalid_input_flag_is_na_for_job_descriptions(category):
    assert check_invalid_input_flagged(make_analysis(), category).result == NA


# --- whole run, batches and table ----------------------------------------------


def test_evaluate_run_runs_every_check():
    row = evaluate_run(make_run(), "normal")
    assert list(row["checks"]) == CHECKS
    assert results(row) == {
        "schema_validity": PASS,
        "question_count": PASS,
        "no_duplicate_questions": PASS,
        "highlights_exist": PASS,
        "invalid_input_flagged": NA,
    }
    assert row["case_id"] == "senior_data_engineer"
    assert row["prompt_version"] == "zero_shot"
    assert all(check["reason"] for check in row["checks"].values())


def test_a_failed_run_fails_the_other_checks():
    row = evaluate_run(make_run(status="error", error="boom", output=None), "off_topic_request")
    assert set(results(row).values()) == {FAIL}
    row = evaluate_run(make_run(status="error", error="boom", output=None), "normal")
    assert results(row)["invalid_input_flagged"] == NA
    assert results(row)["question_count"] == FAIL


def test_select_batch_defaults_to_the_latest():
    runs = [{"batch_id": "aaa1"}, {"batch_id": "bbb2"}, {"batch_id": "bbb2"}]
    assert select_batch(runs, None) == runs[1:]
    assert select_batch(runs, "aaa") == runs[:1]
    with pytest.raises(ValueError):
        select_batch(runs, "zzz")


def test_pass_rates_ignore_na_and_table_has_one_column_per_variant():
    good = evaluate_run(make_run(), "normal")
    bad = evaluate_run(
        make_run(
            prompt_version="few_shot",
            output=make_analysis(interview_questions=questions(3)).model_dump(),
        ),
        "normal",
    )
    good_few_shot = evaluate_run(make_run(prompt_version="few_shot"), "normal")
    rows = [good, bad, good_few_shot]

    rates = pass_rates(rows)
    assert rates["question_count"] == {"zero_shot": (1, 1), "few_shot": (1, 2)}
    assert rates["invalid_input_flagged"] == {"zero_shot": (0, 0), "few_shot": (0, 0)}

    table = format_table(rows).splitlines()
    assert table[0].split() == ["check", "zero_shot", "few_shot"]
    question_row = next(line for line in table if line.startswith("question_count"))
    assert "100% (1/1)" in question_row and "50% (1/2)" in question_row
    flagged_row = next(line for line in table if line.startswith("invalid_input_flagged"))
    assert flagged_row.split()[1:] == ["n/a", "n/a"]


def test_main_writes_one_result_per_run_of_the_latest_batch(tmp_path, capsys):
    runs_path = tmp_path / "eval_runs.jsonl"
    output = tmp_path / "results" / "deterministic_results.jsonl"
    runs = [
        make_run(batch_id="old", run_id="r0"),
        make_run(batch_id="new", run_id="r1"),
        make_run(
            batch_id="new", run_id="r2", case_id="off_topic_cat_poem", output=REJECTION.model_dump()
        ),
    ]
    runs_path.write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")

    assert main(["--runs", str(runs_path), "--output", str(output)]) == 0

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["run_id"] for row in rows] == ["r1", "r2"]
    assert rows[1]["category"] == "off_topic_request"  # looked up in the real dataset
    assert results(rows[1])["invalid_input_flagged"] == PASS
    out = capsys.readouterr().out
    assert "schema_validity" in out and "zero_shot" in out


def test_main_reports_a_missing_runs_file(tmp_path, capsys):
    assert main(["--runs", str(tmp_path / "missing.jsonl")]) == 2
    assert "not found" in capsys.readouterr().err
