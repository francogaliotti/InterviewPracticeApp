"""App settings. Change labels, colours and model here, not in the UI code."""

import os

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL = os.getenv("MODEL", "openai/gpt-6-luna")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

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
