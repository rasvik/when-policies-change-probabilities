# Reproducibility Checklist Notes

## Public release and licensing

- Team-authored analysis and verification code will be released under the MIT
  License (`LICENSE`).
- Team-authored model outputs, annotations, derived tables, and experimental
  metadata will be released under CC BY 4.0
  (`LICENSE-DATA`).
- Third-party benchmark, repository, issue, and trajectory material remains
  under upstream licenses (`THIRD_PARTY_NOTICES.md`).

## Computing infrastructure

The released analyses were independently verified in a CPU-only x86_64
environment with:

- 5 virtual CPUs exposed as AMD EPYC 9V74;
- 6 GB RAM;
- Debian GNU/Linux 13 (trixie);
- Python 3.13.5;
- NumPy 2.3.5;
- pandas 2.2.3;
- SciPy 1.17.0;
- scikit-learn 1.8.0;
- Matplotlib 3.10.8.

No GPU is required to reproduce the analyses. Reviewer and monitor inference
used managed model services. The release records all provider-visible model
identifiers, deployment versions, serving surfaces, available decoding
settings, collection order, and retry provenance. Physical provider hardware
is not exposed to callers and is not an author-controlled experimental
parameter.

## Randomness and run counts

Every analysis script fixes its random seed. The main uncertainty calculations
use 20,000 repository-cluster bootstrap draws. A nested sensitivity analysis
also resamples calibration repositories, refits the calibration/fusion models,
and independently resamples evaluation repositories. The exact run counts,
model-selection grids, criteria, and final settings are recorded in the scripts,
expected-results tables, and technical-context documents.

## Code documentation

Every analysis entry point contains a module comment that identifies the paper
sections it implements and the role of CAL and EVAL. A complete mapping appears
in `CODE_TO_PAPER_MAP.md`.
