# Data layout

- `analysis_ready/` contains compact tables used by most analyses.
- `raw_data/data/` contains the canonical accepted reviewer observations.
- `raw_data/context/` contains labels, task metadata, monitor outputs, logical
  calls, and materialized prompts used for text-sensitive audits.

The two largest context files are gzip-compressed for ordinary Git hosting:

- `raw_data/context/freeze/prompts.jsonl.gz`
- `raw_data/context/freeze/logical_calls.jsonl.gz`

The analysis code reads gzip-compressed JSONL directly. Team-authored data is
licensed under `../LICENSE-DATA`; third-party material remains under its
upstream terms as described in `../THIRD_PARTY_NOTICES.md`.
