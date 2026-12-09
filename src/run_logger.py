"""Append one JSON line per analysis to a local log, for later evaluation.

Each line records the settings, the input, the parsed output and the outcome of
one call to analyse(). The log is local only: evals/runs/ is git-ignored.
"""

import json
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.llm import AnalysisRun

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_LOG_PATH = PROJECT_ROOT / "evals" / "runs" / "app_runs.jsonl"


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
    """Append one record to the runs log and return it.

    Pass ``run`` for a successful analysis or ``error`` for a failed one. The
    settings come from ``run`` when given, so they match what was sent to the API.
    ``path`` defaults to ``RUNS_LOG_PATH``; its folder is created if needed.
    """
    if (run is None) == (error is None):
        raise ValueError("Pass exactly one of 'run' or 'error'.")

    if run is not None:
        model = run.settings.model
        prompt_version = run.settings.prompt_version
        temperature = run.settings.temperature
        max_tokens = run.settings.max_tokens

    record: dict[str, Any] = {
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

    target = path if path is not None else RUNS_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
