# When Policies Change Probabilities

Code and data for **When Policies Change Probabilities: Modular Decision-Making for LLM Code Review**.

**Authors:** Rasvik Kudum, Max Corbett, Hitansh Paliwal, Romaisa Fatima,
Thomas Jiralerspong, and Sneheel Sarangi.

The paper studies whether an LLM code reviewer's reported failure probability
remains stable when the downstream decision policy changes. The release
contains the accepted model outputs, task and prompt metadata, analysis code,
expected results, and verification checks used for the paper and technical
appendix.

> **Paper link:** add the public arXiv URL here after the identifier is assigned.

## Quick verification

The fastest integrity and scientific check is:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python verify_release.py
```

The verifier checks file hashes, split integrity, row counts, primary point
estimates, uncertainty-direction claims, threshold handling, monitor results,
and the main secondary analyses.

## Full analysis reproduction

```bash
./run_all.sh
```

By default, the full analysis uses 20,000 repository-cluster bootstrap draws
and a nested calibration/test bootstrap. It is CPU-only but can take several
hours. All random seeds are fixed. Outputs are written to
`reproduced_results/`.

The release was tested with Python 3.13.5 and the pinned packages in
`requirements.txt`. No GPU is required.

## Repository structure

```text
data/analysis_ready/   Compact analysis tables
data/raw_data/        Canonical rows, prompts, labels, and monitor outputs
scripts/               Analysis entry points
expected_results/      Paper- and appendix-facing machine-readable results
docs/                  Data dictionary, provenance, scope, and code map
verify_release.py      Integrity and scientific-invariant checks
run_all.sh             End-to-end reproduction
```

See `docs/CODE_TO_PAPER_MAP.md` for the mapping from scripts to paper sections
and `docs/DATA_DICTIONARY.md` for field definitions.

## What has been verified

- `python verify_release.py` passes on a clean extraction.
- Every Python entry point compiles under Python 3.13.
- The full default analysis runner completed successfully from this GitHub-ready tree.
- All scientific entry points were also smoke-tested with reduced bootstrap counts.
- The released expected results match the paper-facing values.

This release reproduces the analyses from the accepted model outputs. It does not rerun the historical hosted-model calls, which require provider credentials and can be affected by service drift. Exact prompts, call plans, deployment identifiers, accepted outputs, and retry provenance are included.

The full default analysis runner is intentionally compute-intensive. A failed or
interrupted long bootstrap should not be confused with an integrity failure;
run `python verify_release.py` first to distinguish the two.

## Scope

The target is archived executable-harness outcome, not complete semantic
correctness, security, or maintainability. The benchmark retains one passing
and one failing candidate per task, so absolute decision metrics describe this
controlled design rather than natural pull-request prevalence.

## Citation

GitHub will render citation information from `CITATION.cff`. After the arXiv
identifier is assigned, update the preferred citation with its URL or DOI.

## Licenses

- Team-authored code: MIT (`LICENSE`).
- Team-authored model outputs, annotations, derived tables, and experimental
  metadata: CC BY 4.0 (`LICENSE-DATA`).
- Third-party benchmark, repository, issue, and trajectory material remains
  under upstream licenses (`THIRD_PARTY_NOTICES.md`).
