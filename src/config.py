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

# Show the prompt-technique selector in the sidebar (off by default: the app then
# uses DEFAULT_PROMPT from src/prompts.py). Set SHOW_PROMPT_SELECTOR=true to show it.
SHOW_PROMPT_SELECTOR = os.getenv("SHOW_PROMPT_SELECTOR", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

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

# label -> background colour used by annotated_text (light theme)
LABEL_COLOURS = {
    "required": "#8ef",
    "nice to have": "#faa",
}
# Dark theme: the text is light there, so the chips need dark backgrounds to stay readable.
LABEL_COLOURS_DARK = {
    "required": "#1f5f73",
    "nice to have": "#7a2e2e",
}
DEFAULT_LABEL_COLOUR = "#ddd"
DEFAULT_LABEL_COLOUR_DARK = "#4a4a4a"


def label_colours(theme_type: str | None) -> tuple[dict[str, str], str]:
    """Return (label -> colour, fallback colour) for the active theme ("light" or "dark")."""
    if theme_type == "dark":
        return LABEL_COLOURS_DARK, DEFAULT_LABEL_COLOUR_DARK
    return LABEL_COLOURS, DEFAULT_LABEL_COLOUR


def get_api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to your .env file.")
    return key
