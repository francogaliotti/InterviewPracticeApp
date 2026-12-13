from datetime import date
from types import SimpleNamespace
from typing import cast

import httpx2
import pytest
from openai import BadRequestError, LengthFinishReasonError, OpenAI
from openai.types.chat import ChatCompletion

from src.config import MAX_MAX_TOKENS, MIN_MAX_TOKENS, MODELS
from src.llm import (
    GenerationSettings,
    ParameterRejectedError,
    TokenUsage,
    analyse,
    rejected_parameter,
)
from src.prompts import DEFAULT_PROMPT, PROMPTS
from src.schemas import Analysis

ANALYSIS = Analysis(
    is_valid_input=True,
    summary="A backend role.",
    highlights=[],
    key_skills=["Python"],
    interview_topics=[],
    study_plan=[],
    interview_questions=[],
)


def make_response(parsed=ANALYSIS, usage=(100, 50, 150), refusal=None):
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    usage_obj = None
    if usage is not None:
        usage_obj = SimpleNamespace(
            prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=usage[2]
        )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage_obj)


class FakeClient:
    """Records the kwargs passed to chat.completions.parse and returns/raises a canned value."""

    def __init__(self, result=None, error=None):
        self.calls = []
        self._result = result if result is not None else make_response()
        self._error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._result


def as_openai(client: FakeClient) -> OpenAI:
    return cast(OpenAI, client)


def bad_request(message, param=None):
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx2.Response(400, request=request)
    body = {"message": message, "param": param, "type": "invalid_request_error"}
    return BadRequestError(message, response=response, body=body)


# --- settings validation ---------------------------------------------------


def test_default_settings_are_valid():
    settings = GenerationSettings()
    assert settings.model in MODELS
    assert settings.temperature == 0.2
    assert settings.prompt_version == DEFAULT_PROMPT


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "some/other-model"},
        {"temperature": -0.1},
        {"temperature": 1.1},
        {"max_tokens": MIN_MAX_TOKENS - 1},
        {"max_tokens": MAX_MAX_TOKENS + 1},
        {"prompt_version": "unknown_technique"},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        GenerationSettings(**kwargs)


def test_invalid_settings_fail_before_calling_the_api():
    client = FakeClient()
    with pytest.raises(ValueError):
        analyse(as_openai(client), "text", max_tokens=100)
    assert client.calls == []


# --- analyse ---------------------------------------------------------------


def test_analyse_passes_settings_to_the_api():
    client = FakeClient()
    analyse(as_openai(client), "text", model=MODELS[1], temperature=0.7, max_tokens=3000)
    call = client.calls[0]
    assert call["model"] == MODELS[1]
    assert call["temperature"] == 0.7
    assert call["max_tokens"] == 3000
    assert call["response_format"] is Analysis


def test_analyse_returns_result_settings_and_usage():
    run = analyse(
        as_openai(FakeClient()), "text", model=MODELS[2], temperature=0.5, max_tokens=2500
    )
    assert run.analysis == ANALYSIS
    assert run.settings == GenerationSettings(model=MODELS[2], temperature=0.5, max_tokens=2500)
    assert run.usage == TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)


def test_analyse_handles_missing_usage():
    run = analyse(as_openai(FakeClient(result=make_response(usage=None))), "text")
    assert run.usage is None


def test_rejected_temperature_raises_parameter_rejected_error():
    error = bad_request("Unsupported value: 'temperature' does not support 0.2", "temperature")
    with pytest.raises(ParameterRejectedError) as info:
        analyse(as_openai(FakeClient(error=error)), "text", model=MODELS[0])
    assert info.value.parameter == "temperature"
    assert info.value.model == MODELS[0]


def test_other_bad_requests_are_not_reported_as_parameter_errors():
    error = bad_request("Input is too long for this model.")
    with pytest.raises(BadRequestError):
        analyse(as_openai(FakeClient(error=error)), "text")


def test_truncated_answer_asks_for_more_tokens():
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=2000, total_tokens=2001)
    error = LengthFinishReasonError(completion=cast(ChatCompletion, SimpleNamespace(usage=usage)))
    with pytest.raises(ValueError, match="Increase max tokens"):
        analyse(as_openai(FakeClient(error=error)), "text", max_tokens=2000)


def test_analyse_uses_default_prompt_when_no_version_given():
    client = FakeClient()
    analyse(as_openai(client), "text")
    messages = client.calls[0]["messages"]
    assert messages[0] == {"role": "system", "content": PROMPTS[DEFAULT_PROMPT]}
    today = date.today().isoformat()
    assert messages[1]["content"] == f"Today's date: {today}\n\n<user_text>\ntext\n</user_text>"


@pytest.mark.parametrize("version", list(PROMPTS))
def test_analyse_sends_the_chosen_prompt_version(version):
    client = FakeClient()
    run = analyse(as_openai(client), "text", prompt_version=version)
    assert client.calls[0]["messages"][0]["content"] == PROMPTS[version]
    assert run.settings.prompt_version == version


# --- rejected_parameter ----------------------------------------------------


@pytest.mark.parametrize(
    ("message", "param", "expected"),
    [
        ("bad value", "temperature", "temperature"),
        ("bad value", "max_completion_tokens", "max_tokens"),
        ("'temperature' is not supported with this model.", None, "temperature"),
        ("Unsupported parameter: 'max_tokens'. Use max_completion_tokens.", None, "max_tokens"),
        ("max_output_tokens is too large", None, "max_tokens"),
        ("Invalid API key format", None, None),
        ("Invalid messages", "messages", None),
    ],
)
def test_rejected_parameter(message, param, expected):
    assert rejected_parameter(bad_request(message, param)) == expected
