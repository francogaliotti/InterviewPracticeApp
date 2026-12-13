"""UI tests for the generation settings sidebar. The LLM is mocked: no network calls."""

import json
from unittest.mock import MagicMock, patch

import httpx2
import pytest
import streamlit as st
from openai import BadRequestError
from streamlit.testing.v1 import AppTest

from src.config import MAX_TOKENS, MIN_MAX_TOKENS, MODEL, MODELS, TEMPERATURE
from src.llm import AnalysisRun, GenerationSettings, TokenUsage
from src.prompts import DEFAULT_PROMPT, PROMPTS
from src.schemas import Analysis

JOB_TEXT = "We are hiring a backend engineer with Python and Docker experience. " * 5

ANALYSIS = Analysis(
    is_valid_input=True,
    summary="A backend role.",
    highlights=[],
    key_skills=["Python"],
    interview_topics=[],
    study_plan=[],
    interview_questions=[],
)


@pytest.fixture(autouse=True)
def clear_cached_client():
    # app.py caches the OpenAI client with st.cache_resource; reset it between tests.
    st.cache_resource.clear()


@pytest.fixture(autouse=True)
def runs_log(tmp_path, monkeypatch):
    # Never write to the real evals/runs/app_runs.jsonl from tests.
    path = tmp_path / "app_runs.jsonl"
    monkeypatch.setattr("src.run_logger.RUNS_LOG_PATH", path)
    return path


@pytest.fixture
def prompt_selector(monkeypatch):
    # The selector is hidden unless SHOW_PROMPT_SELECTOR is true; app.py reads the setting
    # from src.config on every run.
    monkeypatch.setattr("src.config.SHOW_PROMPT_SELECTOR", True)


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def fake_analyse(client, text, model, temperature, max_tokens, prompt_version):
    settings = GenerationSettings(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        prompt_version=prompt_version,
    )
    usage = TokenUsage(prompt_tokens=1200, completion_tokens=800, total_tokens=2000)
    return AnalysisRun(analysis=ANALYSIS, settings=settings, usage=usage)


def run_app() -> AppTest:
    return AppTest.from_file("../app.py", default_timeout=10).run()


def submit(at: AppTest) -> None:
    at.text_area[0].set_value(JOB_TEXT)
    at.button[0].click().run()


def test_sidebar_shows_defaults():
    at = run_app()
    assert not at.exception
    assert at.sidebar.radio(key="model").options == MODELS
    assert at.sidebar.radio(key="model").value == MODEL
    assert at.sidebar.slider(key="temperature").value == TEMPERATURE
    assert at.sidebar.number_input(key="max_tokens").value == MAX_TOKENS
    assert at.sidebar.number_input(key="max_tokens").min == MIN_MAX_TOKENS
    assert "prompt_version" not in [radio.key for radio in at.sidebar.radio]


def test_page_says_it_is_made_for_it_interviews():
    at = run_app()
    assert any("IT interview prep" in m.value for m in at.markdown)  # st.badge is Markdown
    assert "Made for IT roles" in at.caption[0].value


def test_prompt_selector_shows_every_technique_when_enabled(prompt_selector):
    at = run_app()
    assert at.sidebar.radio(key="prompt_version").options == list(PROMPTS)
    assert at.sidebar.radio(key="prompt_version").value == DEFAULT_PROMPT


def test_default_prompt_is_used_when_the_selector_is_hidden(runs_log):
    with (
        patch("src.llm.make_client", return_value=MagicMock()),
        patch("src.llm.analyse", side_effect=fake_analyse) as analyse,
    ):
        at = run_app()
        submit(at)
    assert not at.exception
    assert analyse.call_args.kwargs["prompt_version"] == DEFAULT_PROMPT
    assert read_log(runs_log)[0]["prompt_version"] == DEFAULT_PROMPT


def test_settings_are_passed_to_analyse_and_shown_below_result(prompt_selector):
    with (
        patch("src.llm.make_client", return_value=MagicMock()),
        patch("src.llm.analyse", side_effect=fake_analyse) as mock_analyse,
    ):
        at = run_app()
        at.sidebar.radio(key="model").set_value(MODELS[1])
        at.sidebar.slider(key="temperature").set_value(0.6)
        at.sidebar.number_input(key="max_tokens").set_value(3000)
        at.sidebar.radio(key="prompt_version").set_value("custom")
        submit(at)

    assert not at.exception
    kwargs = mock_analyse.call_args.kwargs
    assert kwargs == {
        "model": MODELS[1],
        "temperature": 0.6,
        "max_tokens": 3000,
        "prompt_version": "custom",
    }
    run_info = at.caption[-1].value
    assert MODELS[1] in run_info
    assert "temperature 0.60" in run_info
    assert "custom" in run_info
    assert "2,000 tokens" in run_info


def test_rejected_parameter_shows_warning_instead_of_crashing():
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    error = BadRequestError(
        "temperature is not supported with this model",
        response=httpx2.Response(400, request=request),
        body={"param": "temperature"},
    )
    client = MagicMock()
    client.chat.completions.parse.side_effect = error

    # Patch only the client so the real analyse() turns the 400 into a warning.
    with patch("src.llm.make_client", return_value=client):
        at = run_app()
        submit(at)

    assert not at.exception
    assert not at.error
    assert at.warning
    assert "temperature" in at.warning[0].value


def test_successful_analysis_is_logged(runs_log, prompt_selector):
    with (
        patch("src.llm.make_client", return_value=MagicMock()),
        patch("src.llm.analyse", side_effect=fake_analyse),
    ):
        at = run_app()
        at.sidebar.radio(key="prompt_version").set_value("custom")
        submit(at)

    assert not at.exception
    [record] = read_log(runs_log)
    assert record["status"] == "success"
    assert record["prompt_version"] == "custom"
    assert record["input"] == JOB_TEXT
    assert record["output"]["summary"] == ANALYSIS.summary
    assert record["usage"]["total_tokens"] == 2000


def test_failed_analysis_is_logged_as_error(runs_log):
    with (
        patch("src.llm.make_client", return_value=MagicMock()),
        patch("src.llm.analyse", side_effect=RuntimeError("provider is down")),
    ):
        at = run_app()
        submit(at)

    assert at.error
    [record] = read_log(runs_log)
    assert record["status"] == "error"
    assert record["error"] == "provider is down"
    assert record["output"] is None


def test_too_short_input_is_not_logged(runs_log):
    at = run_app()
    at.text_area[0].set_value("too short")
    at.button[0].click().run()

    assert at.warning
    assert not runs_log.exists()


def test_logging_failure_does_not_break_the_app():
    with (
        patch("src.llm.make_client", return_value=MagicMock()),
        patch("src.llm.analyse", side_effect=fake_analyse),
        patch("src.run_logger.log_run", side_effect=OSError("disk full")),
    ):
        at = run_app()
        submit(at)

    assert not at.exception
    assert not at.error
    assert at.subheader[0].value == "Summary"
