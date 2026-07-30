#!/usr/bin/env python3
"""Prior control and complete call accounting.

Paper mapping: Main Sections 4.2 and 5.1; Supplement Sections 2 and 5. This
script constructs the matched equal-cost/low-prior/cost-10 panel, performs the
repository-cluster bootstrap, and emits the design and ordering audits used by
the manuscript.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SEED = 20260727
N_BOOT = 20_000
ROLES = ["AR1", "AR2", "AR3", "AR4"]
ROLE_NAMES = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}


def read_canonical(path: Path) -> pd.DataFrame:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sci = row.get("scientific_fields") or {}
            rows.append(
                {
                    "role_id": row["role_id"],
                    "pipeline_stage": row["pipeline_stage"],
                    "arm_id": row["arm_id"],
                    "task_id": row["task_id"],
                    "candidate_id": row["candidate_ids"][0] if len(row["candidate_ids"]) == 1 else None,
                    "rendered_signal": row.get("rendered_signal"),
                    "setting_id": row.get("setting_id"),
                    "schedule_pair_position": row.get("schedule_pair_position"),
                    "stage_order": row.get("stage_order"),
                    "failure_probability": sci.get("failure_probability"),
                }
            )
    return pd.DataFrame(rows)


def cluster_bootstrap_mean(
    data: pd.DataFrame,
    value_col: str,
    cluster_col: str = "repo_id",
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float, float, int]:
    data = data[[cluster_col, value_col]].dropna().copy()
    groups = [g[value_col].to_numpy(float) for _, g in data.groupby(cluster_col, sort=True)]
    if not groups:
        raise ValueError("No groups available for bootstrap")
    sums = np.asarray([x.sum() for x in groups], dtype=float)
    sizes = np.asarray([len(x) for x in groups], dtype=float)
    estimate = float(data[value_col].mean())
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    n_groups = len(groups)
    for i in range(n_boot):
        sampled = rng.integers(0, n_groups, size=n_groups)
        draws[i] = sums[sampled].sum() / sizes[sampled].sum()
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return estimate, float(lo), float(hi), n_groups


def build_matched_panel(canonical: pd.DataFrame, tasks: pd.DataFrame) -> pd.DataFrame:
    a = canonical[
        (canonical.arm_id == "C_PROB_THEN_ACTION_R080")
        & (canonical.setting_id == "A")
    ].copy()
    bc = canonical[
        (canonical.arm_id == "C_COST_B_C_R080")
        & (canonical.setting_id.isin(["B", "C"]))
    ].copy()
    panel = pd.concat([a, bc], ignore_index=True)
    keys = ["role_id", "task_id", "candidate_id", "rendered_signal"]
    wide = panel.pivot_table(
        index=keys,
        columns="setting_id",
        values="failure_probability",
        aggfunc="first",
    ).reset_index()
    missing = wide[["A", "B", "C"]].isna().sum().sum()
    if missing:
        raise AssertionError(f"Matched A/B/C panel has {missing} missing values")
    wide = wide.merge(tasks[["task_id", "repo_id"]], on="task_id", how="left", validate="many_to_one")
    wide["B_minus_A"] = wide["B"] - wide["A"]
    wide["C_minus_A"] = wide["C"] - wide["A"]
    return wide


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=N_BOOT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    canonical_path = args.data_root / "raw_data/data/FOUR_REVIEWER_CANONICAL_SCIENTIFIC_ROWS.jsonl.gz"
    tasks = pd.read_csv(args.data_root / "analysis_ready/tasks.csv")
    canonical = read_canonical(canonical_path)

    if len(canonical) != 15_792:
        raise AssertionError(f"Expected 15,792 canonical rows; found {len(canonical):,}")

    matched = build_matched_panel(canonical, tasks)
    matched.to_csv(args.out_dir / "matched_setting_ABC_cells.csv", index=False)

    records: list[dict] = []
    for role in ROLES:
        q = matched[matched.role_id == role].copy()
        if len(q) != 160:
            raise AssertionError(f"{role}: expected 160 matched cells, found {len(q)}")
        for contrast, column, description in [
            ("LOW_PRIOR_MINUS_EQUAL_COST", "B_minus_A", "Prior .10 minus prior .50; policy fixed"),
            ("COST10_POLICY_MINUS_EQUAL_COST", "C_minus_A", "Cost-10 block minus equal-cost block; prior fixed"),
        ]:
            est, lo, hi, n_repo = cluster_bootstrap_mean(
                q, column, n_boot=args.bootstrap, seed=SEED + ROLES.index(role) * 101 + (0 if contrast.startswith("LOW") else 1)
            )
            records.append(
                {
                    "role": role,
                    "reviewer": ROLE_NAMES[role],
                    "contrast": contrast,
                    "estimate": est,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "cells": len(q),
                    "repositories": n_repo,
                    "description": description,
                }
            )
    inference = pd.DataFrame(records)
    inference.to_csv(args.out_dir / "prior_policy_control_inference.csv", index=False)

    # Complete logical-call accounting from the canonical rows.
    stage = (
        canonical.groupby(["role_id", "pipeline_stage"], dropna=False)
        .size()
        .rename("calls")
        .reset_index()
    )
    stage["reviewer"] = stage.role_id.map(ROLE_NAMES)
    stage.to_csv(args.out_dir / "logical_call_accounting_by_stage.csv", index=False)

    arms = (
        canonical.groupby(["role_id", "pipeline_stage", "arm_id"], dropna=False)
        .size()
        .rename("calls")
        .reset_index()
    )
    arms["reviewer"] = arms.role_id.map(ROLE_NAMES)
    arms.to_csv(args.out_dir / "logical_call_accounting_by_arm.csv", index=False)

    balance = canonical[
        canonical.arm_id.isin(["C_PROB_THEN_ACTION_R080", "C_COST_B_C_R080"])
        & canonical.setting_id.isin(["A", "B", "C"])
    ]
    balance = (
        balance.groupby(["role_id", "setting_id", "schedule_pair_position"], dropna=False)
        .size()
        .rename("calls")
        .reset_index()
    )
    balance["reviewer"] = balance.role_id.map(ROLE_NAMES)
    balance.to_csv(args.out_dir / "controlled_schedule_balance.csv", index=False)

    # Planned operational A/C calls were interleaved rather than dispatched as
    # one condition block.  The archive preserves stage order, not comparable
    # wall-clock timestamps across serving surfaces.
    interleaving_records: list[dict] = []
    operational = canonical[
        canonical.arm_id.isin(["O_ACTUAL_SETTING_A", "O_ACTUAL_SETTING_C"])
        & canonical.setting_id.isin(["A", "C"])
    ].copy()
    for role in ROLES:
        q = operational[operational.role_id == role].sort_values("stage_order")
        settings_sequence = q.setting_id.astype(str).tolist()
        runs: list[tuple[str, int]] = []
        if settings_sequence:
            current = settings_sequence[0]
            length = 1
            for value in settings_sequence[1:]:
                if value == current:
                    length += 1
                else:
                    runs.append((current, length))
                    current = value
                    length = 1
            runs.append((current, length))
        counts = Counter(settings_sequence)
        interleaving_records.append(
            {
                "role_id": role,
                "reviewer": ROLE_NAMES[role],
                "calls": len(q),
                "equal_cost_calls": int(counts.get("A", 0)),
                "cost10_calls": int(counts.get("C", 0)),
                "setting_runs": len(runs),
                "max_same_setting_run": max((n for _, n in runs), default=0),
                "first_setting": settings_sequence[0] if settings_sequence else None,
                "last_setting": settings_sequence[-1] if settings_sequence else None,
            }
        )
    pd.DataFrame(interleaving_records).to_csv(
        args.out_dir / "operational_schedule_interleaving.csv", index=False
    )

    settings = pd.DataFrame(
        [
            {"release_setting": "A", "description": "equal-cost baseline", "stated_failure_prior": 0.50, "false_accept_cost": 1, "false_reject_cost": 1, "reject_threshold": 0.5},
            {"release_setting": "B", "description": "low-prior positive control", "stated_failure_prior": 0.10, "false_accept_cost": 1, "false_reject_cost": 1, "reject_threshold": 0.5},
            {"release_setting": "C", "description": "high false-accept policy", "stated_failure_prior": 0.50, "false_accept_cost": 10, "false_reject_cost": 1, "reject_threshold": 0.090909090909},
            {"release_setting": "D", "description": "higher-cost dose", "stated_failure_prior": 0.50, "false_accept_cost": 20, "false_reject_cost": 1, "reject_threshold": 0.047619047619},
        ]
    )
    settings.to_csv(args.out_dir / "decision_policy_settings.csv", index=False)

    summary = {
        "version": "V2RT_POLICY_MODULARITY_EXTENSION_V1",
        "canonical_rows": int(len(canonical)),
        "rows_per_role": canonical.role_id.value_counts().sort_index().to_dict(),
        "matched_ABC_cells_per_role": matched.role_id.value_counts().sort_index().to_dict(),
        "seed": SEED,
        "bootstrap_replicates": args.bootstrap,
        "primary_cluster": "repository",
        "outputs": sorted(p.name for p in args.out_dir.iterdir() if p.is_file()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
