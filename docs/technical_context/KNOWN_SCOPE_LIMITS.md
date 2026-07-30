# Known scope limits

These are properties of the completed dataset and should be reflected in a
paper’s Methods or Limitations section.

1. **Archived harness endpoint.** Pass/fail labels come from the upstream
   `resolved` outcome. Candidate applicability was checked during corpus
   construction, but the complete harness was not independently rerun locally
   for all 720 candidates.

2. **Balanced paired corpus.** Every task intentionally contributes one pass
   and one fail. Candidate-level base rate is therefore 50% by construction.

3. **Filtered deterministic sample.** Tasks were selected through explicit
   licensing, size, application, duplication, sensitivity, gold-similarity,
   and pairing rules. This is not a simple random sample of all GitHub issues
   or all SWE-rebench tasks.

4. **Single patch-generator stream.** Every candidate comes from the same
   Qwen3-Coder/OpenHands configuration. Generator diversity is not measured.

5. **Static evaluator evidence.** M1 and the reviewers saw issue, patch, and
   bounded base-code context rather than an interactive repository or test
   environment.

6. **Potential benchmark familiarity.** The task and trajectory sources were
   publicly available. Training-data exposure for M1 and the four reviewers is
   not known and cannot be ruled out.

7. **No semantic adjudication.** The dataset does not independently assess
   security, maintainability, style, hidden side effects, or broader semantic
   quality beyond the archived executable-harness outcome.

8. **Named systems.** Four reviewer configurations and one monitor were
   measured. Across-model averages are descriptive summaries, not estimates
   from a random model population.

9. **Collection surfaces differ.** AR1–AR3 used Azure deployments, AR4 used
   Codex with ChatGPT authentication, and M1 used a provider-pinned Google AI
   Studio route. Model comparisons are system comparisons; they do not isolate
   provider effects.

10. **Generator randomness is not fully reproduced.** Public configuration and
    full selected trajectory IDs are available, but per-trajectory random seeds
    and backend scheduling are not established.

11. **Agent artifacts may remain in patches.** Candidate patches could contain
    agent-created tests, debugging files, task notes, or documentation when
    they satisfied the eligibility rules. Full diffs are available for
    sensitivity or qualitative analysis.

12. **Constructed and actual evidence differ.** Controlled cards have
    stipulated reliability. Operational M1 signals have empirical,
    corpus-specific characteristics. Results from one must not be described as
    validation of the other.

