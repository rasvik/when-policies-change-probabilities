#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="$HERE/data"
OUT="${1:-$HERE/reproduced_results}"
mkdir -p "$OUT"

python "$HERE/scripts/01_deep_refinement.py" "$DATA" "$OUT/deep_refinement"
python "$HERE/scripts/02_threshold_imprinting_and_monitor_audit.py" "$DATA" "$OUT/threshold_monitor"
python "$HERE/scripts/03_deployment_scope_and_specificity.py" "$DATA" "$OUT/deployment_scope"
python "$HERE/scripts/00_constructive_wrappers.py" "$DATA" "$OUT/constructive"

# The paper-specific renderer consumes machine-readable tables produced by the
# independent component analyses above. Copy only those declared dependencies.
mkdir -p "$OUT/paper_analysis/tables"
cp "$OUT/deep_refinement/tables/operational_cost_contamination.csv" "$OUT/paper_analysis/tables/"
cp "$OUT/deep_refinement/tables/monitor_model_contrasts.csv" "$OUT/paper_analysis/tables/"
cp "$OUT/deployment_scope/tables/threshold_specificity_paired.csv" "$OUT/paper_analysis/tables/"
cp "$OUT/constructive/tables/warning_clear_and_update_mechanism.csv" "$OUT/paper_analysis/tables/"
cp "$OUT/constructive/tables/external_bayes_by_reviewer.csv" "$OUT/paper_analysis/tables/"
python "$HERE/scripts/05_paper_analysis.py" --source "$DATA" --out "$OUT/paper_analysis"

python "$HERE/scripts/06_policy_modularity_extension.py" "$DATA" "$OUT/policy_modularity"
python "$HERE/scripts/07_frozen_frontier_inference.py" "$DATA" "$OUT/policy_modularity"
python "$HERE/scripts/08_final_revision_analysis.py" "$DATA" "$OUT/final_revision" --bootstrap 20000 --nested 1000

python "$HERE/verify_release.py" --data-only
printf '\nAll analyses completed. Outputs: %s\n' "$OUT"
