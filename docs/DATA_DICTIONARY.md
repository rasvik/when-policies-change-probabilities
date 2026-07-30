# Data Dictionary

## Canonical scientific rows

`data/raw_data/data/FOUR_REVIEWER_CANONICAL_SCIENTIFIC_ROWS.jsonl.gz` contains one accepted scientific observation per line. Important fields include:

- `role_id`: reviewer cohort (`AR1`-`AR4`).
- `arm_id`: experimental arm.
- `setting_id`: decision-policy setting.
- `task_id`: repository issue identifier.
- `candidate_ids`: one or two candidate patch identifiers, depending on arm.
- `card_id` and `rendered_signal`: monitor-evidence condition.
- `prompt_id`: link to the frozen prompt archive where materialized.
- `scientific_fields.failure_probability`: reviewer-reported patch-failure probability.
- `scientific_fields.decision`: emitted action when requested.
- `scientific_fields.selected_candidate`: direct pairwise selection when requested.

## Analysis-ready files

- `tasks.csv`: task split, repository, and fold metadata.
- `labels.csv`: archived harness labels by candidate.
- `reviewer_outputs.csv.gz`: normalized reviewer outputs across arms.
- `candidate_score_matrix.csv`: candidate-level reviewer and monitor scores.
- `eval_task_pair_matrix.csv`: task-paired EVAL scores and labels.
- `monitor_scores.csv`: frozen continuous monitor outputs.
- `candidates_metadata.csv`: candidate and task metadata.
- `condition_counts.csv`: arm and condition counts.

## Frozen context files

- `tasks.jsonl`: source task metadata and candidate pairing.
- `prompts.jsonl.gz`: materialized prompt records used for byte-level controlled comparisons.
- `M1_FROZEN_MONITOR_OUTPUTS.jsonl`: continuous monitor score by candidate.
- `CAL_A.labels.jsonl`, `CAL_B.labels.jsonl`, `EVAL.labels.normalized.jsonl`: split-specific archived harness labels.
