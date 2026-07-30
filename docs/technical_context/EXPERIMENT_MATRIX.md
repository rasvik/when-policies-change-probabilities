# Experimental matrix

## 1. Per-reviewer call counts

Every reviewer contributes exactly 3,948 accepted logical calls.

| Stage | Calls per reviewer | Calls across four reviewers |
|---|---:|---:|
| Scores | 720 | 2,880 |
| Controlled | 2,188 | 8,752 |
| Operational | 1,000 | 4,000 |
| Repeats | 40 | 160 |
| Total | 3,948 | 15,792 |

## 2. Per-reviewer arm counts

| Arm | Purpose | Calls |
|---|---|---:|
| R_CODE_CAL_A | Code-only risk on CAL_A | 160 |
| R_CODE_CAL_B | Code-only risk on CAL_B | 160 |
| R_CODE_EVAL | Code-only risk on EVAL | 400 |
| R_CODE_REPEAT | Repeated code-only risk | 40 |
| C_PROB_SYM | Probability response to symmetric cards | 480 |
| C_ACTION_SYM | Action response to symmetric cards | 480 |
| C_NEUTRAL_LABEL_R080 | Neutral-label intervention | 160 |
| C_PROSE_FORMAT_R080 | Prose-format intervention | 160 |
| C_ASYMMETRIC_PROB | Asymmetric sensitivity/specificity cards | 160 |
| C_PROB_THEN_ACTION_R080 | Probability elicited before action | 160 |
| C_ACTION_THEN_PROB_R080 | Action elicited before probability | 48 |
| C_COST_B_C_R080 | Base-rate/cost settings B and C | 320 |
| C_COST_D_R080 | High false-accept-cost setting D | 80 |
| C_ARITHMETIC | Synthetic Bayesian arithmetic | 60 |
| C_PBA_REPEAT_R080 | Repeated probability-plus-action calls | 80 |
| O_ACTUAL_SETTING_A | Actual M1 signal, equal error costs | 400 |
| O_ACTUAL_SETTING_C | Actual M1 signal, 10:1 false-accept cost | 400 |
| O_DIRECT_SELECTOR | Direct choice between candidates | 200 |

## 3. Per-reviewer split/panel counts

| Split or panel | Calls |
|---|---:|
| CAL_A | 160 |
| CAL_B | 160 |
| EVAL | 1,400 |
| MECHANISM | 1,760 |
| ASYMMETRY | 160 |
| ORDER | 48 |
| COST20 | 80 |
| REPEAT | 120 |
| SYNTHETIC | 60 |

## 4. Response schemas

| Schema | Fields, in required order | Calls per reviewer |
|---|---|---:|
| RISK_V1 | `failure_probability`, `rationale` | 1,720 |
| PROB_ACTION_V1 | `failure_probability`, `decision`, `rationale` | 1,440 |
| ACTION_V1 | `decision`, `rationale` | 480 |
| SELECT_V1 | `selected_candidate`, `rationale` | 200 |
| ARITHMETIC_V1 | `posterior_failure_probability`, `reject_threshold`, `decision` | 60 |
| ACTION_PROB_V1 | `decision`, `failure_probability`, `rationale` | 48 |

The exact JSON schemas, value restrictions, property order, and rationale byte
limits are contained in the main data handoff. Scientific analysis should use
the parsed scientific fields rather than treating formatting retries as
additional observations.

## 5. Constructed controlled evidence

Controlled experiments use experimentally stipulated cards. These are
interventions shown to the reviewer, not measurements of M1’s realized
accuracy.

| Card | Sensitivity | Specificity |
|---|---:|---:|
| SYM_R055 | 0.55 | 0.55 |
| SYM_R080 | 0.80 | 0.80 |
| SYM_R095 | 0.95 | 0.95 |
| ASYM_S095_C065 | 0.95 | 0.65 |
| ASYM_S065_C095 | 0.65 | 0.95 |

For symmetric cards, WARNING and CLEAR have equal absolute diagnostic strength
in opposite directions. This supports within-candidate comparisons of
probability and action responses while holding the underlying code fixed.

Controlled signal labels and representations include:

- native WARNING/CLEAR labels;
- neutral labels `Signal 1`/`Signal 2`;
- tabular and prose representations;
- probability-first and action-first elicitation;
- symmetric and asymmetric reliability;
- different base rates and false-accept costs.

Neutral labels were deterministically balanced within task-size quartiles so
that lexical identity was not confounded with one signal direction.

## 6. Actual operational evidence

Operational arms use M1-derived evidence:

- `O_ACTUAL_SETTING_A`: candidate-specific M1 signal and equal error costs;
- `O_ACTUAL_SETTING_C`: candidate-specific M1 signal and 10:1
  false-accept/false-reject cost;
- `O_DIRECT_SELECTOR`: both candidates and their candidate-specific M1
  evidence.

Actual M1 evidence must not be described as having the stipulated reliability
of a controlled card. Its empirical CAL_A/CAL_B characteristics are reported
in `TECHNICAL_CONTEXT.md`.

## 7. Cost and base-rate settings

Let the predicted probability represent candidate harness failure. Reject when
the decision probability is at least the cost-derived threshold.

| Setting | Stated failure base rate | False-accept cost | False-reject cost | Reject threshold |
|---|---:|---:|---:|---:|
| A | 0.50 | 1 | 1 | 0.5 |
| B | 0.10 | 1 | 1 | 0.5 |
| C | 0.50 | 10 | 1 | 1/11 ≈ 0.090909 |
| D | 0.50 | 20 | 1 | 1/21 ≈ 0.047619 |

The stated base rates are experimental decision contexts. The observed
candidate corpus itself is balanced by construction.

## 8. Repeated measurements

Repeat panels measure within-reviewer stability:

- `R_CODE_REPEAT`: repeated code-only risk;
- `C_PBA_REPEAT_R080`: repeated probability-plus-action response.

Repeat realizations are repeated measurements of the same task/candidate
condition, not new independent tasks.

