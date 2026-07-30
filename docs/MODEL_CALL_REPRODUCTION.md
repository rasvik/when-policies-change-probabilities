# Model-call reproduction boundary

This repository reproduces the paper's analyses from the accepted reviewer and
monitor outputs. It does not dispatch new calls to the historical hosted-model
services.

The release includes the exact materialized prompts used for controlled
text-sensitive checks, logical call plans, deployment identifiers, accepted
outputs, and retry provenance. Replaying the original calls would additionally
require provider credentials and access to the same hosted deployments. Even
with those prerequisites, provider-side updates and nondeterminism could change
new outputs.

Accordingly:

- `python verify_release.py` verifies the released observations and all
  paper-facing scientific invariants;
- `./run_all.sh` recomputes the statistical analyses from those observations;
- neither command claims to reproduce proprietary serving infrastructure or
  regenerate the historical model outputs bit-for-bit.
