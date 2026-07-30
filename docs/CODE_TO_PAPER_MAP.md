# Code-to-paper map

Each analysis entry point begins with a module comment naming the paper or
supplement sections it supports. The main mapping is:

| Script | Paper material |
|---|---|
| `01_deep_refinement.py` | Main Sections 5.1-5.3; Supplement Sections 5-7 |
| `02_threshold_imprinting_and_monitor_audit.py` | Threshold reproduction and monitor composition |
| `03_deployment_scope_and_specificity.py` | Deployment scope and negative results |
| `05_paper_analysis.py` | Same-rule stage intervention |
| `06_policy_modularity_extension.py` | Prior control and call accounting |
| `07_frozen_frontier_inference.py` | Cost-coverage frontier |
| `08_final_revision_analysis.py` | Exact-decimal intervention, direct modular controller, nested refit |
| `00_constructive_wrappers.py` | Reliability-card update and best-of-two cascade |

`run_all.sh` executes the scientific scripts in dependency order. Each script
fixes its seed and writes machine-readable output under `expected_results/`.
