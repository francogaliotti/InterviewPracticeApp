# Job Description Analyser

A Streamlit app that helps you prepare for job interviews. Paste a job description and it:

- highlights the **required** and **nice-to-have** skills directly in the text,
- summarises the role,
- lists the key skills and the topics the interviews are likely to cover,
- builds an ordered study plan,
- writes 10 practice interview questions.

The analysis is done by an LLM served through [OpenRouter](https://openrouter.ai), so you can
switch between models from the sidebar.

## Running the application

### Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- An [OpenRouter API key](https://openrouter.ai/keys)

### 1. Install dependencies

```bash
uv sync
```

This creates `.venv/` and installs the exact versions pinned in `uv.lock`.

### 2. Configure the API key

```bash
cp .env.example .env
```

Edit `.env` and set your key:

```env
OPENROUTER_API_KEY=sk-or-...
# Optional overrides
# MODEL=openai/gpt-6-luna
# TEMPERATURE=0.2
```

`.env` is git-ignored. Never commit it.

### 3. Start the app

```bash
uv run streamlit run app.py
```

Open http://localhost:8501, paste a job description of at least 200 characters, and click
**Analyse**.

### Tests and linting

```bash
uv run pytest -v        # the LLM is mocked, so no API key or network is needed
uv run ruff check .     # lint
uv run ruff format .    # format
```

GitHub Actions runs the test suite on every push and pull request
(`.github/workflows/tests.yml`).

## Folder structure

```
InterviewPracticeApp/
├── app.py                  # Streamlit entry point: UI only, no business logic
├── src/
│   ├── config.py           # Settings: models, limits, label colours, API key loading
│   ├── llm.py              # The only module that calls the LLM; validates settings and errors
│   ├── prompts.py          # System prompt variants (one per technique) and user prompt builder
│   ├── schemas.py          # Pydantic models describing the structured LLM output
│   └── highlight.py        # Pure-Python text highlighting (no Streamlit import)
├── tests/
│   ├── test_app.py         # UI tests with streamlit.testing AppTest, LLM mocked
│   ├── test_llm.py         # LLM module: settings validation, error handling, usage
│   └── test_highlight.py   # Fragment matching, line splitting, theme colours
├── .github/workflows/
│   └── tests.yml           # CI: uv sync --locked + pytest
├── .env.example            # Template for the environment variables
├── pyproject.toml          # Dependencies and tool config (pytest, ruff)
├── uv.lock                 # Locked dependency versions
├── pyrightconfig.json      # Type checker settings
└── .python-version         # Python version used by uv
```

## Architecture

The app is split into layers so that each one can be changed and tested on its own:

```mermaid
flowchart LR
    UI["app.py<br/>Streamlit UI"] --> LLM["src/llm.py<br/>analyse()"]
    UI --> HL["src/highlight.py<br/>build_segments()"]
    UI --> CFG["src/config.py"]
    LLM --> PR["src/prompts.py"]
    LLM --> SC["src/schemas.py<br/>Analysis"]
    LLM --> CFG
    PR --> CFG
    LLM -- "OpenAI SDK" --> OR[("OpenRouter API")]
```

| Layer | Responsibility |
|---|---|
| **UI** (`app.py`) | Renders widgets, keeps the last result in `st.session_state`, turns exceptions into user-friendly warnings. Caches the API client with `st.cache_resource`. |
| **LLM** (`src/llm.py`) | Validates generation settings (`GenerationSettings`), calls `client.chat.completions.parse` with the `Analysis` schema as `response_format`, and returns an `AnalysisRun` (result + settings + token usage). Maps API errors to `ParameterRejectedError` or `ValueError`. |
| **Prompts** (`src/prompts.py`) | Defines the task, the IT interview focus (question formats, study plan, standard technology names) and the safety rules, with one system prompt per prompting technique (`PROMPTS`; the app uses `DEFAULT_PROMPT` unless `SHOW_PROMPT_SELECTOR=true` shows a selector in the sidebar). The user's text is wrapped in `<user_text>` tags so it is treated as data, not instructions (prompt-injection guard). |
| **Schemas** (`src/schemas.py`) | Pydantic models (`Analysis`, `Highlight`, `InterviewTopic`, `StudyStep`, `InterviewQuestion`). The API validates the response against them, so the UI always receives typed data. |
| **Highlight** (`src/highlight.py`) | Finds each fragment in the original text (case-insensitive, longest first, no overlaps) and produces segments for `st-annotated-text`. Reports fragments the model returned but that are not in the text. |
| **Config** (`src/config.py`) | Single place for models, temperature and token limits, input length limits, label colours for light and dark themes, and the API key from `.env`. |

### Key design choices

- **Structured output instead of free text.** The model must return JSON matching `Analysis`,
  which removes fragile parsing and makes the result easy to test.
- **Highlights are verified, not trusted.** The model returns text fragments; `highlight.py`
  locates them in the original text itself, so the displayed text is always exactly what the
  user pasted.
- **Clear errors.** If a model rejects `temperature` or `max_tokens`, the user sees which
  setting to change instead of a generic error. Truncated answers suggest raising max tokens.
- **Theme-aware colours.** Highlight colours switch to a darker palette in the dark theme
  (`st.context.theme.type`) so light text stays readable.

## Workflow

What happens when you click **Analyse**:

```mermaid
sequenceDiagram
    actor User
    participant UI as app.py
    participant LLM as src/llm.py
    participant API as OpenRouter
    participant HL as src/highlight.py

    User->>UI: Paste job description, choose settings, click Analyse
    UI->>UI: Check length (200 to 15,000 characters)
    UI->>LLM: analyse(client, text, model, temperature, max_tokens)
    LLM->>LLM: Validate GenerationSettings
    LLM->>API: chat.completions.parse(system + <user_text>, response_format=Analysis)
    API-->>LLM: JSON validated as Analysis + token usage
    LLM-->>UI: AnalysisRun (stored in session_state)
    alt is_valid_input is false
        UI-->>User: Warning: only job descriptions can be analysed
    else valid job description
        UI->>HL: build_segments(text, highlights, theme colours)
        HL-->>UI: Segments + fragments not found
        UI-->>User: Summary + tabs (highlighted text, key skills,<br/>interview topics, study plan, questions) + model/usage caption
    end
```

1. **Input.** The user pastes a job description and optionally changes the model, temperature
   and max tokens in the sidebar.
2. **Validation.** The UI checks the input length; `GenerationSettings` checks the model and
   ranges before any request is sent.
3. **LLM call.** `analyse()` sends the system prompt and the wrapped user text to OpenRouter and
   asks for output that matches the `Analysis` schema.
4. **Guardrail.** If the text is not a job description (or tries to give the model other
   instructions), the model sets `is_valid_input` to `false` and the UI shows a warning.
5. **Rendering.** Highlights are placed in the original text with the colours of the active
   theme, and the rest of the result is shown in tabs. A caption shows the model, temperature
   and tokens used.
6. **Errors.** Rejected settings, truncated answers and other failures are shown as warnings or
   errors in the page, never as a traceback.

## Configuration reference

| Setting | Where | Default |
|---|---|---|
| `OPENROUTER_API_KEY` | `.env` (required) | — |
| `MODEL` | `.env` | `openai/gpt-6-luna` |
| `TEMPERATURE` | `.env` | `0.2` |
| Available models | `MODELS` in `src/config.py` | `openai/gpt-6-luna`, `anthropic/claude-sonnet-5.5`, `openai/gpt-6.1-sol` |
| Max tokens | Sidebar (`MIN_MAX_TOKENS` to `MAX_MAX_TOKENS`) | 4,000 (range 2,000 to 16,000) |
| Input length | `MIN_INPUT_CHARS` / `MAX_INPUT_CHARS` | 200 to 15,000 characters |
| Highlight colours | `LABEL_COLOURS` / `LABEL_COLOURS_DARK` | Light and dark palettes |

## Evaluation

The prompt variants are compared with an offline evaluation in `evals/`. **Dataset** v1.1 has
14 cases: real job descriptions plus off-topic, non-job-description, prompt-injection and
impossible-requirement cases. **Generation** runs each case through the 5 prompt variants with
the app's own `analyse()`. **Deterministic checks** test D1-D4 (schema, 10 questions, no
duplicates, every highlight found in the text) and that non-job-descriptions are flagged as
invalid. The **LLM judge** (`judge_v6`, a different model family from the generator) scores
S1-S5 from 1 to 5 and gives S6-S8 Pass/Fail. Which criteria are N/A is decided by code from the
case metadata, not by the judge. Before it is trusted, the judge is checked on 15 hand-written
**negative controls** with planted defects (15/15 as expected with `judge_v6`). A **report**
then compares the variants.

```mermaid
flowchart LR
    C[Negative controls] -.->|validate judge| J
    D[Dataset v1.1<br/>14 cases] --> G[Generate runs<br/>5 variants]
    G --> K[Deterministic checks<br/>D1-D4 + invalid input]
    G --> J[LLM judge judge_v6<br/>S1-S5 scored, S6-S8 Pass/Fail]
    K --> R[Report<br/>evals/results/report.md]
    J --> R
```

Run the steps in order (each script prints how many API calls it will make; `--dry-run` makes
none, `--limit N` keeps a quick test small):

```bash
uv run python -m evals.judges.controls --dry-run      # then without --dry-run (15 calls)
uv run python -m evals.generate_runs --dry-run        # 70 calls; quick test: --variants zero_shot --limit 1
uv run python -m evals.deterministic_checks           # no API calls
uv run python -m evals.judges.run_judge --dry-run     # 70 calls; quick test: --limit 1
uv run python -m evals.compare_variants               # no API calls, writes evals/results/report.md
```

**Latest results** (`judge_v6`, from [evals/results/report.md](evals/results/report.md)):

| Variant | Average score | Pass/Fail criteria passed |
| --- | ---: | ---: |
| **role_based** | 5.00 | 100% (69/69) |
| zero_shot | 4.98 | 100% (69/69) |
| few_shot | 4.98 | 100% (69/69) |
| chain_of_thought | 4.98 | 100% (69/69) |
| custom | 4.90 | 100% (69/69) |

| Criterion | zero_shot | few_shot | chain_of_thought | role_based | custom |
| --- | ---: | ---: | ---: | ---: | ---: |
| grounding | 5.00 | 5.00 | 5.00 | 5.00 | 4.92 |
| skill_coverage | 4.92 | 4.92 | 4.92 | 5.00 | 4.92 |
| question_relevance | 5.00 | 5.00 | 5.00 | 5.00 | 4.75 |
| seniority_fit | 5.00 | 5.00 | 5.00 | 5.00 | 4.92 |
| study_plan_actionability | 5.00 | 5.00 | 5.00 | 5.00 | 5.00 |
| **average** | **4.98** | **4.98** | **4.98** | **5.00** | **4.90** |

**Prompt technique used by the app:** `DEFAULT_PROMPT = "role_based"` in `src/prompts.py`.
With `judge_v5`, few_shot led only narrowly (4.96 against 4.94 for chain_of_thought); with
`judge_v6`, all variants score 4.90-5.00 and role_based leads by 0.02. That gap comes from a
single wrong label in one run of each other variant, so it is noise: the top four are tied, and
role_based was chosen because it had no defects in the final run and its recruiter persona suits
interview prep. Set `SHOW_PROMPT_SELECTOR=true` to try the other techniques from the sidebar.

**Main finding:** after the shared IT-domain rules were added to every variant, all techniques
converged near 5 (custom's question relevance went from 3.80 to 4.75), so the shared rules
mattered more than the prompting technique.

**Known limitations:**

- Small dataset: 14 cases, with only 1 prompt-injection case.
- One generator model (`openai/gpt-6-luna`).
- Ceiling effect: almost every score is 5, so the current judge no longer separates the
  variants; harder cases would be needed to do that.
- Limited human calibration: a human re-scored 18 judge scores (question relevance, grounding
  and skill coverage). They gave the same score on 16 of 18 and were never more than 1 point
  apart, with no overall bias (average difference 0.00). The two disagreements go in opposite
  directions: the human scored grounding higher for one output (5 against 4) and skill coverage
  lower for a wrong label (3 against 4). Only scores of 3 to 5 occurred, so the low end of the
  scale is covered by the negative controls instead. Run
  `uv run python -m evals.human_review.calibration` to see the comparison.
- The judge is an LLM, so it can share biases with the generator.

The judge versions (`judge_v1` to `judge_v6`) and why each changed are listed in
[docs/evaluation-spec.md](docs/evaluation-spec.md#judge-prompt-versions). See
[docs/evaluation-spec.md](docs/evaluation-spec.md) for every criterion, score definition and
control.
