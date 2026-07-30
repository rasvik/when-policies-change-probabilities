#!/usr/bin/env python3
"""Cost-coverage inference for a fixed probability source.

Paper mapping: Main Section 5.3 and Supplement Sections 6 and 7.2. The script
applies cost-derived decision rules to the frozen equal-cost probabilities and
reports repository-bootstrap loss and acceptance over the prespecified cost
grid [1, 2, 3, 5, 10, 20].
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260727
N_BOOT = 20_000
COSTS = [1, 2, 3, 5, 10, 20]
ROLES = ["AR1", "AR2", "AR3", "AR4"]
ROLE_NAMES = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}


def cluster_bootstrap_task_metrics(q: pd.DataFrame, cost: int, n_boot: int, seed: int) -> dict:
    threshold = 1.0 / (cost + 1.0)
    x = q.copy()
    x["accept"] = x.failure_probability < threshold
    x["candidate_loss"] = np.where(
        x.accept & (x.harness_fail == 1),
        float(cost),
        np.where((~x.accept) & (x.harness_fail == 0), 1.0, 0.0),
    )
    task = (
        x.groupby(["repo_id", "task_id"], as_index=False)
        .agg(task_loss=("candidate_loss", "sum"), accepted=("accept", "sum"), candidates=("accept", "size"))
    )
    task["coverage"] = task.accepted / task.candidates
    loss_est = float(task.task_loss.mean())
    cov_est = float(task.accepted.sum() / task.candidates.sum())
    reduction_est = 1.0 - loss_est

    grouped = []
    for repo, g in task.groupby("repo_id", sort=True):
        grouped.append(
            {
                "loss_sum": float(g.task_loss.sum()),
                "tasks": int(len(g)),
                "accepted": int(g.accepted.sum()),
                "candidates": int(g.candidates.sum()),
            }
        )
    rng = np.random.default_rng(seed)
    n_repo = len(grouped)
    loss_draws = np.empty(n_boot)
    cov_draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n_repo, size=n_repo)
        loss_sum = sum(grouped[j]["loss_sum"] for j in idx)
        tasks_n = sum(grouped[j]["tasks"] for j in idx)
        accepted_n = sum(grouped[j]["accepted"] for j in idx)
        candidates_n = sum(grouped[j]["candidates"] for j in idx)
        loss_draws[i] = loss_sum / tasks_n
        cov_draws[i] = accepted_n / candidates_n
    red_draws = 1.0 - loss_draws
    loss_lo, loss_hi = np.quantile(loss_draws, [0.025, 0.975])
    cov_lo, cov_hi = np.quantile(cov_draws, [0.025, 0.975])
    red_lo, red_hi = np.quantile(red_draws, [0.025, 0.975])
    return {
        "false_accept_cost": cost,
        "reject_threshold": threshold,
        "loss_per_task": loss_est,
        "loss_ci95_low": float(loss_lo),
        "loss_ci95_high": float(loss_hi),
        "reduction_vs_reject_all": reduction_est,
        "reduction_ci95_low": float(red_lo),
        "reduction_ci95_high": float(red_hi),
        "candidate_acceptance": cov_est,
        "acceptance_ci95_low": float(cov_lo),
        "acceptance_ci95_high": float(cov_hi),
        "tasks": int(task.task_id.nunique()),
        "repositories": n_repo,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--bootstrap", type=int, default=N_BOOT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    outputs = pd.read_csv(args.data_root / "analysis_ready/reviewer_outputs.csv.gz")
    labels = pd.read_csv(args.data_root / "analysis_ready/labels.csv")
    tasks = pd.read_csv(args.data_root / "analysis_ready/tasks.csv")[["task_id", "repo_id"]]
    base = outputs[(outputs.arm_id == "O_ACTUAL_SETTING_A") & (outputs.split_or_panel == "EVAL")].copy()
    base = base.merge(labels[["candidate_id", "harness_fail"]], on="candidate_id", how="left", validate="many_to_one")
    base = base.merge(tasks, on="task_id", how="left", validate="many_to_one")

    records = []
    for r_idx, role in enumerate(ROLES):
        q = base[base.role_id == role].copy()
        if len(q) != 400:
            raise AssertionError(f"{role}: expected 400 EVAL candidate calls, found {len(q)}")
        for c_idx, cost in enumerate(COSTS):
            rec = cluster_bootstrap_task_metrics(q, cost, args.bootstrap, SEED + 1000 * r_idx + 17 * c_idx)
            rec.update({"role": role, "reviewer": ROLE_NAMES[role], "probability_source": "equal-cost joint prompt (Frozen-p)"})
            records.append(rec)
    out = pd.DataFrame(records)
    out.to_csv(args.out_dir / "frozen_frontier_inference.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
