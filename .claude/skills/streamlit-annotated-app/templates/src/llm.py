"""All LLM calls go through this module."""

from openai import OpenAI

from src.config import MODEL, OPENROUTER_BASE_URL, TEMPERATURE, get_api_key
from src.prompts import SYSTEM_PROMPT, build_user_prompt
from src.schemas import Analysis


def make_client() -> OpenAI:
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=get_api_key())


def analyse(client: OpenAI, text: str, model: str = MODEL) -> Analysis:
    """Send the text to the LLM and return the validated structured result."""
    response = client.chat.completions.parse(
        model=model,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(text)},
        ],
        response_format=Analysis,
    )
    message = response.choices[0].message
    if message.parsed is None:
        raise ValueError(message.refusal or "The model did not return a valid result.")
    return message.parsed
