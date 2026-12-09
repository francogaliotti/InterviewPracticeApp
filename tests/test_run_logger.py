"""Tests for the JSONL run logger. Writes only to pytest's temporary folder."""

import json
from datetime import datetime, timedelta

import pytest

from src.llm import AnalysisRun, GenerationSettings, TokenUsage
from src.run_logger import log_run
from src.schemas import Analysis, Highlight

ANALYSIS = Analysis(
    is_valid_input=True,
    summary="A backend role.",
    highlights=[Highlight(fragment="Python", label="required")],
    key_skills=["Python"],
    interview_topics=[],
    study_plan=[],
    interview_questions=[],
)
SETTINGS = GenerationSettings(temperature=0.4, max_tokens=3000, prompt_version="few_shot")
USAGE = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
TEXT = "We are hiring a backend engineer with Python — café included."


def write(path, *, run=None, error=None):
    """Call log_run with the settings the app would pass for SETTINGS."""
    return log_run(
        text=TEXT,
        model=SETTINGS.model,
        prompt_version=SETTINGS.prompt_version,
        temperature=SETTINGS.temperature,
        max_tokens=SETTINGS.max_tokens,
        run=run,
        error=error,
        path=path,
    )


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_success_is_logged_with_settings_output_and_usage(tmp_path):
    path = tmp_path / "runs" / "app_runs.jsonl"  # folder does not exist yet
    run = AnalysisRun(analysis=ANALYSIS, settings=SETTINGS, usage=USAGE)

    write(path, run=run)

    [record] = read_lines(path)
    assert record["status"] == "success"
    assert record["error"] is None
    assert record["model"] == SETTINGS.model
    assert record["prompt_version"] == "few_shot"
    assert record["temperature"] == 0.4
    assert record["max_tokens"] == 3000
    assert record["input"] == TEXT
    assert record["output"] == ANALYSIS.model_dump(mode="json")
    assert record["usage"] == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    assert len(record["run_id"]) == 32
    assert datetime.fromisoformat(record["timestamp"]).utcoffset() == timedelta(0)


def test_missing_usage_is_logged_as_null(tmp_path):
    path = tmp_path / "app_runs.jsonl"
    run = AnalysisRun(analysis=ANALYSIS, settings=SETTINGS, usage=None)
    write(path, run=run)
    assert read_lines(path)[0]["usage"] is None


def test_error_is_logged_with_its_message(tmp_path):
    path = tmp_path / "app_runs.jsonl"
    write(path, error=ValueError("The answer was cut off"))

    [record] = read_lines(path)
    assert record["status"] == "error"
    assert record["error"] == "The answer was cut off"
    assert record["output"] is None
    assert record["usage"] is None
    assert record["prompt_version"] == "few_shot"
    assert record["input"] == TEXT


def test_each_call_appends_one_line_with_a_new_run_id(tmp_path):
    path = tmp_path / "app_runs.jsonl"
    run = AnalysisRun(analysis=ANALYSIS, settings=SETTINGS, usage=USAGE)
    write(path, run=run)
    write(path, error="boom")

    records = read_lines(path)
    assert [r["status"] for r in records] == ["success", "error"]
    assert records[0]["run_id"] != records[1]["run_id"]


def test_needs_exactly_one_of_run_or_error(tmp_path):
    path = tmp_path / "app_runs.jsonl"
    with pytest.raises(ValueError):
        write(path)
    run = AnalysisRun(analysis=ANALYSIS, settings=SETTINGS, usage=USAGE)
    with pytest.raises(ValueError):
        write(path, run=run, error="boom")
    assert not path.exists()
