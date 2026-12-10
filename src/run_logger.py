"""Append one JSON line per analysis to a local log, for later evaluation.

Each line records the settings, the input, the parsed output and the outcome of
one call to analyse(). The logs are local only: evals/runs/ is git-ignored.
The app writes to RUNS_LOG_PATH; evals/generate_runs.py reuses build_record()
and append_record() for its own log.
"""

import json
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.llm import AnalysisRun

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "evals" / "runs"
RUNS_LOG_PATH = RUNS_DIR / "app_runs.jsonl"


def build_record(
    *,
    text: str,
    model: str,
    prompt_version: str,
    temperature: float,
    max_tokens: int,
    run: AnalysisRun | None = None,
    error: BaseException | str | None = None,
) -> dict[str, Any]:
    """Return one log record for a successful ``run`` or a failed call (``error``).

    Pass exactly one of ``run`` and ``error``. The settings come from ``run``
    when given, so they match what was sent to the API.
    """
    if (run is None) == (error is None):
        raise ValueError("Pass exactly one of 'run' or 'error'.")

    if run is not None:
        model = run.settings.model
        prompt_version = run.settings.prompt_version
        temperature = run.settings.temperature
        max_tokens = run.settings.max_tokens

    return {
        "run_id": uuid.uuid4().hex,
        "timestamp": datetime.now(UTC).isoformat(),
        "model": model,
        "prompt_version": prompt_version,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "input": text,
        "output": run.analysis.model_dump(mode="json") if run is not None else None,
        "usage": asdict(run.usage) if run is not None and run.usage is not None else None,
        "status": "success" if run is not None else "error",
        "error": None if error is None else str(error),
    }


def append_record(record: dict[str, Any], path: Path) -> None:
    """Append ``record`` as one JSON line to ``path``, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_run(
    *,
    text: str,
    model: str,
    prompt_version: str,
    temperature: float,
    max_tokens: int,
    run: AnalysisRun | None = None,
    error: BaseException | str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Append one record to the app's runs log and return it.

    ``path`` defaults to ``RUNS_LOG_PATH``; its folder is created if needed.
    """
    record = build_record(
        text=text,
        model=model,
        prompt_version=prompt_version,
        temperature=temperature,
        max_tokens=max_tokens,
        run=run,
        error=error,
    )
    append_record(record, path if path is not None else RUNS_LOG_PATH)
    return record
