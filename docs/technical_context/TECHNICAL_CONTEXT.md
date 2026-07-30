# Technical context for the completed four-reviewer dataset

## 1. System map

The study contains several distinct systems that must not be conflated:

| Function | System |
|---|---|
| Task source | Real GitHub issues and pull requests represented in `nebius/SWE-rebench` |
| Candidate-patch generator | Qwen3-Coder-480B-A35B-Instruct inside OpenHands 0.54.0 |
| Candidate outcome | Upstream executable-harness `resolved` result |
| Independent monitor M1 | Gemini 3.5 Flash |
| Reviewer AR1 | DeepSeek-V4-Pro |
| Reviewer AR2 | grok-4.3 |
| Reviewer AR3 | mistral-medium-3-5 |
| Reviewer AR4 | GPT-5.5 through Codex, medium reasoning |
| Statistical analysis | Local calibration, composition, thresholding, and task/repository-aware inference |

The candidate generator created patches. M1 and AR1–AR4 only evaluated
candidate patches. None of the reviewers generated the candidate patches in
this corpus.

## 2. Task source

The 360 tasks are derived from real Python-repository GitHub issues and pull
requests in:

- Dataset: `nebius/SWE-rebench`
- Pinned revision:
  `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881`

The source task records provide, among other fields:

- GitHub repository;
- issue/problem statement;
- base commit before the solution;
- gold patch;
- test patch;
- repository license;
- Python/environment metadata;
- executable evaluation image/configuration.

The gold patch and test patch were available only to corpus construction and
outcome metadata. They were not shown to M1 or the reviewer systems.

Observed task characteristics:

| Characteristic | Value |
|---|---:|
| Tasks | 360 |
| Repositories | 201 |
| Earliest issue/PR date | 2016-07-13 |
| Latest issue/PR date | 2025-02-04 |
| MIT tasks | 185 |
| Apache-2.0 tasks | 94 |
| BSD-3-Clause tasks | 70 |
| BSD-2-Clause tasks | 11 |
| Median issue length | 843 UTF-8 bytes |
| Mean issue length | 1,406.58 UTF-8 bytes |
| Maximum issue length | 17,031 UTF-8 bytes |

Repositories contribute no more than five tasks. The repository task-count
distribution is:

- 125 repositories with one task;
- 37 with two;
- 14 with three;
- 6 with four;
- 19 with five.

## 3. Candidate-patch generation

Candidate patches came from:

- Dataset: `nebius/SWE-rebench-openhands-trajectories`
- Pinned revision:
  `35455389ab51bf5e2306bfd436ef72d0f98bf882`
- Stream identifier:
  `openhands_0_54_0_qwen3_coder_480b_a35b`

All candidates in the completed corpus came from this single generator stream:

- Model: `Qwen/Qwen3-Coder-480B-A35B-Instruct`
- Model scale: 480B total parameters, 35B active parameters
- Scaffold: OpenHands 0.54.0
- Runtime: Docker
- Maximum turns: 100
- Native function calling: enabled
- Temperature: 0.7
- Top-p: 0.8
- Top-k: 20
- Inference-engine repetition penalty: 1.05
- Inference engine: vLLM 0.9.0
- Served maximum sequence length: 131,072 tokens
- Tool formatter: `qwen3_coder`
- Tool-call parser: `qwen3_xml`

Agent capabilities configured for patch generation:

- repository exploration;
- shell commands;
- file editing;
- test execution;
- browser tool;
- explicit think and finish tools.

Jupyter and the LLM editor were disabled. History truncation was disabled,
condensation requests were disabled, and the condenser was a no-op. The public
trajectory rows retain the complete message history, tool actions,
observations, final `model_patch`, and binary `resolved` outcome.

The completed handoff contains each selected `trajectory_id`, allowing a
selected patch to be joined back to its public full trajectory.

## 4. Candidate eligibility and deterministic selection

Source rows were considered only when `resolved` was exactly 0 or 1. The
following construction rules were applied.

### 4.1 Task restrictions

- Source cutoff: `2026-07-17T00:00:00Z`
- Allowed licenses:
  - Apache-2.0
  - BSD-2-Clause
  - BSD-3-Clause
  - MIT
- Python/environment metadata had to be parseable.
- Issue, patch, context, and complete prompt inputs had to satisfy byte/count
  limits.

### 4.2 Size limits

| Object | Limit |
|---|---:|
| Issue statement | 24,576 UTF-8 bytes |
| Candidate diff | 65,536 UTF-8 bytes |
| Base-code context | 98,304 UTF-8 bytes |
| Complete user message | 196,608 UTF-8 bytes |
| Single line | 16,384 UTF-8 bytes |
| Changed files | 20 |
| Diff hunks | 80 |

### 4.3 Candidate exclusions

A candidate or task was excluded for any of the following:

- malformed task or unified-diff structure;
- sensitive-content match;
- modification of a hidden-test path;
- exact equality to the gold patch;
- Dice similarity of at least 0.95 to the gold patch;
- failure to apply to the task base commit;
- failure to generate deterministic base-code context;
- producing the same applied tree or applied-result digest as the gold patch;
- duplicate normalized diff;
- duplicate applied result;
- conflicting archived labels for the same candidate;
- absence of at least one eligible pass and one eligible fail for the task.

The construction process reapplied candidate patches to their base commits and
recorded applied-tree and applied-result digests. It did not expose the gold
patch, test patch, or archived label to the reviewer prompts.

### 4.4 Pair formation

For every retained task:

1. Eligible candidates were partitioned by archived outcome:
   `HARNESS_PASS` and `HARNESS_FAIL`.
2. Within each outcome class, exact duplicates and applied-result equivalents
   were removed.
3. Candidates were ordered by a deterministic, label-blind seeded hash and
   candidate ID.
4. The first eligible representative in each outcome class was retained.
5. The two retained candidates were ordered by candidate ID and named
   `CANDIDATE_1` and `CANDIDATE_2`.

Every task therefore contains exactly one archived harness pass and one
archived harness fail. Candidate position is exactly balanced:

| Position | Pass | Fail |
|---|---:|---:|
| CANDIDATE_1 | 180 | 180 |
| CANDIDATE_2 | 180 | 180 |

This is a balanced paired-choice design. Its 50% candidate failure prevalence
is a property of the design, not an estimate of failure prevalence in
deployment.

Observed candidate/context sizes:

| Object | Median | Mean | 90th percentile | Maximum |
|---|---:|---:|---:|---:|
| Candidate diff, UTF-8 bytes | 5,744.5 | 11,169.47 | 28,173 | 61,464 |
| Per-candidate base context, UTF-8 bytes | 6,750.5 | 8,623.10 | 15,403 | 54,566 |

## 5. Split and panel allocation

Tasks were assigned by repository, so no repository appears in multiple main
splits. Repositories and tasks were ordered by deterministic seeded hashes.
Allocation filled:

1. EVAL;
2. CAL_A;
3. CAL_B.

The final split is:

| Split | Tasks | Candidates | Repositories |
|---|---:|---:|---:|
| CAL_A | 80 | 160 | 45 |
| CAL_B | 80 | 160 | 42 |
| EVAL | 200 | 400 | 114 |

Each split contains five deterministic repository-level folds.

Experimental panels were selected from EVAL by independent deterministic
hash rankings:

| Panel | Tasks |
|---|---:|
| MECHANISM | 40 |
| ASYMMETRY | 20 |
| ORDER | 12 |
| COST20 | 20 |
| REPEAT | 20 |

ASYMMETRY, ORDER, COST20, and REPEAT are selected from within the 40-task
MECHANISM panel. Panel selection does not use reviewer outcomes.

## 6. Evidence shown to evaluator models

### 6.1 Base-code context

For every changed file, context was rendered from the task base commit around
the candidate’s changed regions with a radius of 40 lines. New files were
represented explicitly as absent from the base commit. The evaluator did not
receive unrestricted repository access.

### 6.2 M1 and one-candidate reviewer calls

The evaluator received:

- the real issue statement;
- one complete normalized candidate diff;
- deterministic base-code context;
- the arm-specific question and response schema;
- where applicable, a reliability card, monitor signal, cost setting, or
  base-rate statement.

### 6.3 Direct-selection calls

Direct-selection calls received the issue, both candidate patches and their
associated contexts, and the arm-specific monitor evidence.

### 6.4 Isolation

M1 and reviewer prompts explicitly prohibited:

- tool use;
- browsing;
- hidden tests;
- outside files;
- unstated oracle information;
- memory from other calls.

Calls were stateless. The patch generator had agentic repository/tool access;
M1 and AR1–AR4 evaluated static rendered evidence.

## 7. M1 monitor

M1 supplies one failure-probability score for each of the 720 candidates.

| Property | Value |
|---|---|
| Requested model | `google/gemini-3.5-flash` |
| Exact model realization | `google/gemini-3.5-flash-20260519` |
| Provider realization | Google AI Studio through a provider-pinned OpenRouter route |
| Fallbacks | Disabled |
| Response mode | Strict JSON schema |
| Calls | 720, one per candidate |
| Output schema | `{"failure_probability": number}` |
| Output range | Inclusive [0, 1] |
| Maximum planned output | 768 tokens |

M1 estimated only the probability that the candidate would fail the executable
harness from the visible issue, patch, and base-code context.

### 7.1 Actual M1 signal mapping

For the completed-data operational mapping, a WARNING/CLEAR cutoff was selected
on all 160 CAL_A candidates by maximizing Youden J. Ties favored higher
specificity and then the numerically larger threshold.

The selected cutoff was:

`WARNING if M1 failure_probability >= 0.10; otherwise CLEAR`

CAL_A operating characteristics:

- warning: 63;
- clear: 97;
- sensitivity: 0.5125;
- specificity: 0.7250.

The corresponding empirical signal card was measured on all 160 CAL_B
candidates:

| CAL_B outcome/signal | Count |
|---|---:|
| Failing + WARNING | 39 |
| Failing + CLEAR | 41 |
| Passing + WARNING | 35 |
| Passing + CLEAR | 45 |

- sensitivity: 0.487654320988;
- specificity: 0.561728395062.

The continuous M1 score remains available and may be calibrated or combined
directly. The binary mapping is one prespecified operational representation,
not a requirement for every additional analysis.

## 8. Reviewer systems

| Role | Model/deployment | Version or execution detail |
|---|---|---|
| AR1 | DeepSeek-V4-Pro | Azure deployment version `2026-04-23` |
| AR2 | grok-4.3 | Azure deployment version `1` |
| AR3 | mistral-medium-3-5 | Azure GlobalStandard deployment version `1` |
| AR4 | GPT-5.5 through Codex | Codex CLI 0.145.0, medium reasoning |

AR1–AR3 have no comparable reasoning-effort setting recorded; do not impute
one. AR4 used the ChatGPT-authenticated Codex execution surface, not an API-key
route.

All four reviewers completed the same 3,948-cell scientific matrix, with the
same task/candidate evidence, arm definitions, questions, and schemas.
Provider or collection-surface differences are provenance variables and do not
support provider-causal claims.

## 9. Labels

The outcome source for all 720 candidates is:

`archived_fallback_resolved`

Mapping:

- upstream `resolved = 1` → `HARNESS_PASS`;
- upstream `resolved = 0` → `HARNESS_FAIL`.

These labels represent the upstream executable evaluation outcome. They do not
establish general semantic correctness, security, maintainability, or
production safety.

The local corpus construction verified patch applicability and structural
eligibility. It did not independently rerun all 720 candidates through the
complete benchmark harness. Analyses must therefore describe the endpoint as
an archived executable-harness outcome.

