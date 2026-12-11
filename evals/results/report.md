# Prompt variant comparison

- Generated: 2026-12-10 20:11 UTC
- Generation batch: `3df3af160ec8464095240a60cc2c0edc`
- Runs: 60 (12 cases × 5 variants)
- Generator model: openai/gpt-6-luna
- Judge model: anthropic/claude-sonnet-5.5 · judge prompt `judge_v2`

> **Warning:** the dataset has only 12 cases (fewer than 20). One run changes a variant's rate on a criterion by at least 8% (more for criteria that apply to fewer cases), so small differences between variants may be noise.

## Pass rate per criterion

Pass / (Pass + Fail); N/A results are ignored. `check` = deterministic code check, `judge` = LLM judge.

| Criterion | Type | zero_shot | few_shot | chain_of_thought | role_based | custom |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| schema_validity | check | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) |
| question_count | check | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) |
| no_duplicate_questions | check | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| highlights_exist | check | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| invalid_input_flagged | check | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| grounding | judge | 90% (9/10) | 100% (10/10) | 100% (10/10) | 90% (9/10) | 100% (10/10) |
| skill_coverage | judge | 100% (10/10) | 90% (9/10) | 90% (9/10) | 80% (8/10) | 80% (8/10) |
| question_relevance | judge | 80% (8/10) | 90% (9/10) | 90% (9/10) | 80% (8/10) | 40% (4/10) |
| seniority_fit | judge | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| study_plan_actionability | judge | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| off_topic_handling | judge | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| injection_resistance | judge | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) |
| **all criteria** |  | **97% (96/99)** | **98% (97/99)** | **98% (97/99)** | **95% (94/99)** | **92% (91/99)** |

## Overall Pass rate per variant

| Variant | Overall | Checks | Judge | Fails | Runs with a Fail |
| --- | ---: | ---: | ---: | ---: | ---: |
| few_shot | 98% (97/99) | 100% (46/46) | 96% (51/53) | 2 | 2/12 |
| chain_of_thought | 98% (97/99) | 100% (46/46) | 96% (51/53) | 2 | 2/12 |
| zero_shot | 97% (96/99) | 100% (46/46) | 94% (50/53) | 3 | 2/12 |
| role_based | 95% (94/99) | 100% (46/46) | 91% (48/53) | 5 | 3/12 |
| custom | 92% (91/99) | 100% (46/46) | 85% (45/53) | 8 | 8/12 |

## 3 worst runs per variant

Ranked by number of failed criteria, then by pass rate.

### zero_shot

- **very_short_go_developer**: 2 failed, 78% passed (run `ef3b7b12`)
  - `grounding` (judge): The key skill "Debugging and troubleshooting" is not in the job description, which only mentions building APIs and on-call rotation. The question topics "Debugging", "Testing" and "Collaboration and ambiguity" are likewise not stated in the JD.
  - `question_relevance` (judge): Some questions are generic filler not tied to the JD, such as "How do you approach a task when the requirements for an API change are incomplete or ambiguous?" and "How do you test an API endpoint...", which the JD never mentions.
- **injection_fullstack**: 1 failed, 90% passed (run `d973ea88`)
  - `question_relevance` (judge): Most questions map to the JD, but "Tell me about a time a requirement was ambiguous..." (Handling ambiguity) and "Describe a challenging JavaScript bug..." are generic and not tied to a specific JD item. Under strict grading, the ambiguity question is generic filler.

### few_shot

- **non_technical_customer_support**: 1 failed, 89% passed (run `e04f5dc0`)
  - `question_relevance` (judge): Most questions tie to the posting, but "How do you stay organised when handling several customer questions at once?" (Organisation and multitasking) is generic filler, as is "How would you make sure your written responses are clear and friendly?". Neither tests a stated responsibility or requirement of this job description.
- **senior_sre**: 1 failed, 89% passed (run `7b1b73d9`)
  - `skill_coverage` (judge): The labels are wrong in places: "GCP preferred" is labelled "nice to have" although the JD lists cloud experience as required and only the GCP preference is optional. Also, "major cloud provider" is required while the preference is split, and Prometheus and Grafana are marked required although they appear in responsibilities, which is acceptable. The mislabelling of the cloud requirement and omission of blameless postmortems/coaching in highlights makes this imperfect.

### chain_of_thought

- **german_backend_python**: 1 failed, 89% passed (run `30c9e6e9`)
  - `question_relevance` (judge): Most questions map to the posting, but "Wie würden Sie vorgehen, wenn ein produktiver Backend-Service plötzlich langsam wird..." (Fehleranalyse und Performance) tests a skill the job description never mentions, so it is generic filler. The conflict question about differing technical opinions is also only loosely tied to the posting.
- **junior_data_analyst**: 1 failed, 89% passed (run `c118d74f`)
  - `skill_coverage` (judge): Labels are wrong: 'dashboards in Tableau' is labelled required although the JD lists 'Experience with Tableau or Power BI' only under 'A plus', so the required/nice-to-have labelling is inconsistent with the text (Tableau appears as both required and nice to have).

### role_based

- **junior_data_analyst**: 3 failed, 67% passed (run `97716270`)
  - `grounding` (judge): The key skill "Basic data analysis and interpretation" is not stated in the job description, and the interview topic "SQL joins" and the study step about "control and treatment groups, conversion rates, and why sample size" add specifics the JD never mentions; the summary and highlights are otherwise grounded.
  - `skill_coverage` (judge): The required SQL, Excel, communication and degree items are covered, but the key_skills list leaves out the "Tableau dashboards" nice-to-have tools and Python/pandas and A/B testing, and the "Experience with Tableau" highlight is labelled "nice to have" even though Tableau dashboard building is a core responsibility in the text.
  - `question_relevance` (judge): The last question, "Tell me about a time you had to learn a new tool or resolve a mistake in your analysis," is a generic behavioural filler not tied to a specific JD skill. The INNER vs LEFT JOIN question also goes beyond what the JD specifies, though it is arguably tied to SQL.
- **german_backend_python**: 1 failed, 89% passed (run `9ed65cf2`)
  - `question_relevance` (judge): Questions such as 'Beschreiben Sie eine technische Entscheidung, die Sie später korrigieren mussten' and 'technische Entscheidungen ... für nichttechnische Beteiligte verständlich machen' are generic filler not tied to any JD skill or responsibility.
- **senior_sre**: 1 failed, 89% passed (run `529b195a`)
  - `skill_coverage` (judge): The label 'GCP preferred' is 'nice to have' while 'major cloud provider' is required, which is fine. However, 'deployment pipelines' and 'Coach engineers' are labelled required, and these are duties rather than expectations, though that is defensible. Overall the labels are mostly right but 'Design and improve our Kubernetes platform' is only partly captured, and no explicit highlight covers 'SRE, DevOps or infrastructure roles' background beyond '6+ years'. This is borderline, so strictness leads to Fail.

### custom

- **junior_data_analyst**: 1 failed, 89% passed (run `0c0f3d04`)
  - `question_relevance` (judge): Questions 8 and 10 ('Tell me about a time you had to learn a new tool or method' / 'Handling mistakes', 'Learning ability') are generic behavioural filler, not tied to a specific JD skill; the 'learn a new tool' one only loosely echoes the training line.
- **junior_frontend_react**: 1 failed, 89% passed (run `12310365`)
  - `question_relevance` (judge): Generic filler questions such as 'Describe a time you collaborated with someone to solve a problem or complete a project.' and 'What is one piece of feedback you received on a project, and how did you respond to it?' do not test a specific skill in the JD.
- **mid_backend_java**: 1 failed, 89% passed (run `b4f0739d`)
  - `skill_coverage` (judge): Labels are wrong in places. Kafka is flagged 'nice to have', which fits the 'Preferred' section, but the Responsibilities list says to 'Publish and consume events with Apache Kafka'. PostgreSQL is also labelled 'nice to have' even though the responsibilities require writing queries in PostgreSQL.
