"""App settings. Change labels, colours and model here, not in the UI code."""

import os

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# The models the user can pick in the sidebar (all served through OpenRouter).
MODELS = [
    "openai/gpt-6-luna",
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6.1-sol",
]
MODEL = os.getenv("MODEL", "openai/gpt-6-luna")

MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 1.0
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

# The structured result (summary, highlights, topics, plan, 10 questions) needs
# roughly 1.5-3k output tokens, so a lower limit would cut the JSON and fail parsing.
MIN_MAX_TOKENS = 2_000
MAX_MAX_TOKENS = 16_000
MAX_TOKENS = 4_000

MIN_INPUT_CHARS = 200
MAX_INPUT_CHARS = 15_000

NUM_INTERVIEW_QUESTIONS = 10

# label -> background colour used by annotated_text
LABEL_COLOURS = {
    "required": "#8ef",
    "nice to have": "#faa",
}


def get_api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to your .env file.")
    return key
