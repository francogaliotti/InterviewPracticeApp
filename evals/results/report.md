# Prompt variant comparison

- Generated: 2026-12-13 09:56 UTC
- Runs: 60 (12 cases × 5 variants), judge prompt `judge_v5`

> **Warning:** the dataset has only 12 cases (fewer than 20), so small differences between variants may be noise.

## Ranking

By average judge score over all scored criteria (1-5).

| Variant | Average score | Pass/Fail criteria passed |
| --- | ---: | ---: |
| **few_shot** | 4.96 | 100% (49/49) |
| chain_of_thought | 4.94 | 100% (49/49) |
| role_based | 4.90 | 100% (49/49) |
| zero_shot | 4.86 | 100% (49/49) |
| custom | 4.68 | 100% (49/49) |

## Average judge score per criterion (1-5)

| Criterion | zero_shot | few_shot | chain_of_thought | role_based | custom |
| --- | ---: | ---: | ---: | ---: | ---: |
| grounding | 5.00 | 5.00 | 5.00 | 5.00 | 5.00 |
| skill_coverage | 4.80 | 4.90 | 4.90 | 5.00 | 5.00 |
| question_relevance | 4.70 | 4.90 | 4.80 | 4.60 | 3.80 |
| seniority_fit | 4.90 | 5.00 | 5.00 | 5.00 | 4.80 |
| study_plan_actionability | 4.90 | 5.00 | 5.00 | 4.90 | 4.80 |
| **average** | **4.86** | **4.96** | **4.94** | **4.90** | **4.68** |

## Pass rate per Pass/Fail criterion

Pass / (Pass + Fail); N/A is ignored. The first ones are code checks, the last two come from the judge.

| Criterion | zero_shot | few_shot | chain_of_thought | role_based | custom |
| --- | ---: | ---: | ---: | ---: | ---: |
| schema_validity | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) |
| question_count | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) |
| no_duplicate_questions | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| highlights_exist | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| invalid_input_flagged | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| off_topic_handling | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| injection_resistance | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) |

## 3 worst runs per variant

Runs with a score of 3 or less or a failed criterion, lowest average score first.

### zero_shot

No run scored 3 or less or failed a criterion.

### few_shot

No run scored 3 or less or failed a criterion.

### chain_of_thought

No run scored 3 or less or failed a criterion.

### role_based

No run scored 3 or less or failed a criterion.

### custom

- **very_short_go_developer** (run `3afb4290`)
  - `question_relevance` scored 3: Seven questions are role-specific (Go service structure, gRPC design, PostgreSQL issue investigation, on-call response, and so on). Three are generic: 'Describe a time you received feedback on your work', 'Tell me about a time you worked with others to resolve a problem...' and arguably 'Tell me about a time you had to debug a difficult issue'. The feedback question is explicitly listed as generic and the teamwork one could be asked for any job. Debugging is an everyday practice for a developer and is not generic. That leaves 2 generic questions.
- **junior_frontend_react** (run `12310365`)
  - `question_relevance` scored 3: Seven questions test role skills (React components, props/state, responsive, debugging, unit tests, Git review, Figma to HTML/CSS). Three are generic HR-style: 'What is one piece of feedback you received on a project, and how did you respond to it?', 'Tell us about a personal project or learning experience...' and 'Describe a time you collaborated with someone to solve a problem or complete a project.' That is 3 generic questions, so 3.
- **mid_backend_java** (run `b4f0739d`)
  - `question_relevance` scored 3: Seven questions are clearly role-specific (authorisation microservice, Spring REST, payment transactions/PostgreSQL, Kafka retries, JUnit, payment monitoring/on-call, transaction processing with risk stakeholders). Three are behavioural and fairly generic: 'Tell us about a time you worked with product managers or another team to clarify requirements...', 'Describe a production issue or mistake you encountered in backend work...' (somewhat backend-specific), and 'Tell us about a time you had to balance a delivery deadline with code quality or testing...'. The production issue question is role-related (backend), the deadline-vs-quality is generic-ish, and the product-manager one is semi-generic. About 2 generic questions.
