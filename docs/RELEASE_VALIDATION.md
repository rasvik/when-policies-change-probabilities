# Release validation

The public repository tree was validated on a CPU-only x86_64 environment with
Python 3.13.5 and the exact pinned dependencies in `requirements.txt`.

The following checks completed successfully:

1. `python -m compileall -q scripts verify_release.py`;
2. `python verify_release.py` on the prepared tree;
3. a clean `git add`, commit, clone, and post-clone verification;
4. reduced-bootstrap smoke tests for every scientific analysis stage; and
5. the full default `./run_all.sh` analysis, including the 20,000-draw
   repository bootstrap and nested refit analysis.

The full runner reconstructs the statistical outputs from the released accepted
model observations. It does not redispatch the historical hosted-model calls;
see `MODEL_CALL_REPRODUCTION.md`.
