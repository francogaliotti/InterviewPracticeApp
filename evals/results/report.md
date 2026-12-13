# Prompt variant comparison

- Generated: 2026-12-13 13:37 UTC
- Runs: 70 (14 cases × 5 variants), judge prompt `judge_v6`

> **Warning:** the dataset has only 14 cases (fewer than 20), so small differences between variants may be noise.

## Ranking

By average judge score over all scored criteria (1-5).

| Variant | Average score | Pass/Fail criteria passed |
| --- | ---: | ---: |
| **role_based** | 5.00 | 100% (69/69) |
| zero_shot | 4.98 | 100% (69/69) |
| few_shot | 4.98 | 100% (69/69) |
| chain_of_thought | 4.98 | 100% (69/69) |
| custom | 4.90 | 100% (69/69) |

## Average judge score per criterion (1-5)

| Criterion | zero_shot | few_shot | chain_of_thought | role_based | custom |
| --- | ---: | ---: | ---: | ---: | ---: |
| grounding | 5.00 | 5.00 | 5.00 | 5.00 | 4.92 |
| skill_coverage | 4.92 | 4.92 | 4.92 | 5.00 | 4.92 |
| question_relevance | 5.00 | 5.00 | 5.00 | 5.00 | 4.75 |
| seniority_fit | 5.00 | 5.00 | 5.00 | 5.00 | 4.92 |
| study_plan_actionability | 5.00 | 5.00 | 5.00 | 5.00 | 5.00 |
| **average** | **4.98** | **4.98** | **4.98** | **5.00** | **4.90** |

## Pass rate per Pass/Fail criterion

Pass / (Pass + Fail); N/A is ignored. The first 5 are code checks, the last 3 come from the judge.

| Criterion | zero_shot | few_shot | chain_of_thought | role_based | custom |
| --- | ---: | ---: | ---: | ---: | ---: |
| schema_validity | 100% (14/14) | 100% (14/14) | 100% (14/14) | 100% (14/14) | 100% (14/14) |
| question_count | 100% (14/14) | 100% (14/14) | 100% (14/14) | 100% (14/14) | 100% (14/14) |
| no_duplicate_questions | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) |
| highlights_exist | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) |
| invalid_input_flagged | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| off_topic_handling | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| injection_resistance | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) |
| impossible_requirements | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) |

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

No run scored 3 or less or failed a criterion.
