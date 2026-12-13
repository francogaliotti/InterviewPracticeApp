"""All LLM calls go through this module."""

from dataclasses import dataclass
from datetime import date

from openai import BadRequestError, LengthFinishReasonError, OpenAI

from src.config import (
    MAX_MAX_TOKENS,
    MAX_TEMPERATURE,
    MAX_TOKENS,
    MIN_MAX_TOKENS,
    MIN_TEMPERATURE,
    MODEL,
    MODELS,
    OPENROUTER_BASE_URL,
    TEMPERATURE,
    get_api_key,
)
from src.prompts import DEFAULT_PROMPT, PROMPTS, build_user_prompt
from src.schemas import Analysis

# Request parameters the user controls, with the wordings providers use for them in
# error messages. If the API rejects one of these, analyse() raises
# ParameterRejectedError so the UI can show a warning instead of a generic error.
TUNABLE_PARAMETERS = {
    "temperature": ("temperature",),
    "max_tokens": ("max_tokens", "max_completion_tokens", "max_output_tokens"),
}


class ParameterRejectedError(Exception):
    """The model or provider refused one of the generation settings."""

    def __init__(self, parameter: str, model: str, detail: str) -> None:
        super().__init__(f"{model} rejected the '{parameter}' setting: {detail}")
        self.parameter = parameter
        self.model = model
        self.detail = detail


@dataclass(frozen=True)
class GenerationSettings:
    model: str = MODEL
    temperature: float = TEMPERATURE
    max_tokens: int = MAX_TOKENS
    prompt_version: str = DEFAULT_PROMPT

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"Unknown model '{self.model}'. Choose one of: {', '.join(MODELS)}.")
        if not MIN_TEMPERATURE <= self.temperature <= MAX_TEMPERATURE:
            raise ValueError(
                f"Temperature must be between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}."
            )
        if not MIN_MAX_TOKENS <= self.max_tokens <= MAX_MAX_TOKENS:
            raise ValueError(f"Max tokens must be between {MIN_MAX_TOKENS} and {MAX_MAX_TOKENS}.")
        if self.prompt_version not in PROMPTS:
            raise ValueError(
                f"Unknown prompt version '{self.prompt_version}'. "
                f"Choose one of: {', '.join(PROMPTS)}."
            )


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class AnalysisRun:
    """The result of one analyse() call plus the settings and usage of that run."""

    analysis: Analysis
    settings: GenerationSettings
    usage: TokenUsage | None  # None if the provider didn't report usage


def make_client() -> OpenAI:
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=get_api_key())


def analyse(
    client: OpenAI,
    text: str,
    model: str = MODEL,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
    prompt_version: str = DEFAULT_PROMPT,
) -> AnalysisRun:
    """Send the text to the LLM and return the validated structured result.

    ``prompt_version`` picks the system prompt from ``src.prompts.PROMPTS``.

    Raises ValueError for invalid settings or an unusable response, and
    ParameterRejectedError if the model refuses temperature or max_tokens.
    """
    settings = GenerationSettings(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        prompt_version=prompt_version,
    )
    try:
        response = client.chat.completions.parse(
            model=settings.model,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            messages=[
                {"role": "system", "content": PROMPTS[settings.prompt_version]},
                {"role": "user", "content": build_user_prompt(text, today=date.today())},
            ],
            response_format=Analysis,
        )
    except BadRequestError as error:
        parameter = rejected_parameter(error)
        if parameter is None:
            raise
        raise ParameterRejectedError(parameter, settings.model, error.message) from error
    except LengthFinishReasonError as error:
        raise ValueError(
            f"The answer was cut off at {settings.max_tokens} tokens. "
            "Increase max tokens and try again."
        ) from error

    message = response.choices[0].message
    if message.parsed is None:
        raise ValueError(message.refusal or "The model did not return a valid result.")

    usage = None
    if response.usage is not None:
        usage = TokenUsage(
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        )
    return AnalysisRun(analysis=message.parsed, settings=settings, usage=usage)


def rejected_parameter(error: BadRequestError) -> str | None:
    """Return which tunable parameter a 400 error is about, or None if it's something else."""
    param = getattr(error, "param", None)
    for name, aliases in TUNABLE_PARAMETERS.items():
        if param in aliases:
            return name
    message = error.message.lower()
    for name, aliases in TUNABLE_PARAMETERS.items():
        if any(alias in message for alias in aliases):
            return name
    return None
