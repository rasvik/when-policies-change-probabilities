#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
EXPECTED_REVIEWERS = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(name: str, condition: bool, detail: object = "") -> None:
    if not condition:
        raise AssertionError(f"FAIL: {name}: {detail}")
    print(f"PASS: {name}")


def near(a: object, b: object, tol: float = 1e-9) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)


def load_canonical(path: Path) -> list[dict]:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def scientific_checks() -> None:
    data = ROOT / "data"
    tasks = pd.read_csv(data / "analysis_ready/tasks.csv")
    labels = pd.read_csv(data / "analysis_ready/labels.csv")

    check("360 tasks", tasks.task_id.nunique() == 360)
    check("720 candidate labels", labels.candidate_id.nunique() == 720)
    split_repos = {s: set(tasks.loc[tasks.split == s, "repo_id"]) for s in ["CAL_A", "CAL_B", "EVAL"]}
    check(
        "repository-disjoint splits",
        not (split_repos["CAL_A"] & split_repos["CAL_B"])
        and not (split_repos["CAL_A"] & split_repos["EVAL"])
        and not (split_repos["CAL_B"] & split_repos["EVAL"]),
    )
    eval_labels = labels[labels.split == "EVAL"].copy()
    eval_tasks = eval_labels.groupby("task_id").agg(n=("candidate_id", "size"), failures=("harness_fail", "sum"))
    check("200 EVAL tasks", len(eval_tasks) == 200)
    check("one pass and one fail per EVAL task", ((eval_tasks.n == 2) & (eval_tasks.failures == 1)).all())

    canonical = load_canonical(data / "raw_data/data/FOUR_REVIEWER_CANONICAL_SCIENTIFIC_ROWS.jsonl.gz")
    role_counts = Counter(row["role_id"] for row in canonical)
    reviewer_names = {row["role_id"]: row["deployment"] for row in canonical}
    expected_deployments = {"AR1": "DeepSeek-V4-Pro", "AR2": "grok-4.3", "AR3": "mistral-medium-3-5", "AR4": "gpt-5.5"}
    check("15,792 canonical rows", len(canonical) == 15_792)
    check("exactly four expected reviewer cohorts", set(role_counts) == set(EXPECTED_REVIEWERS), role_counts)
    check("reviewer cohort deployment identifiers match", reviewer_names == expected_deployments, reviewer_names)
    check("3,948 rows per reviewer", all(role_counts[r] == 3_948 for r in EXPECTED_REVIEWERS), role_counts)

    stage_counts = Counter((row["role_id"], row["pipeline_stage"]) for row in canonical)
    expected_stage = {"scores": 720, "controlled": 2_188, "operational": 1_000, "repeats": 40}
    check(
        "complete per-reviewer stage accounting",
        all(stage_counts[(role, stage)] == count for role in EXPECTED_REVIEWERS for stage, count in expected_stage.items()),
        stage_counts,
    )

    risk_only = [row for row in canonical if row["pipeline_stage"] == "scores"]
    check("2,880 policy-free risk-only calls", len(risk_only) == 2_880)
    check(
        "risk-only calls contain no card, signal, policy setting, or action schema",
        all(
            row.get("card_id") in (None, "NONE")
            and row.get("rendered_signal") in (None, "NONE")
            and row.get("signal") in (None, "NONE")
            and row.get("setting_id") == "NONE"
            and row.get("schema_id") == "RISK_V1"
            and set((row.get("scientific_fields") or {}).keys()) == {"failure_probability"}
            for row in risk_only
        ),
    )
    risk_arms = Counter(row["arm_id"] for row in risk_only)
    check(
        "risk-only split accounting",
        risk_arms == {"R_CODE_CAL_A": 640, "R_CODE_CAL_B": 640, "R_CODE_EVAL": 1_600},
        risk_arms,
    )
    repeat_risk = [row for row in canonical if row["arm_id"] == "R_CODE_REPEAT"]
    check("160 policy-free repeat calls", len(repeat_risk) == 160)

    logical_calls = data / "raw_data/context/freeze/logical_calls.jsonl.gz"
    prompts = data / "raw_data/context/freeze/prompts.jsonl.gz"
    def _open_text(path: Path):
        return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("rt", encoding="utf-8")

    with _open_text(logical_calls) as handle:
        logical_lines = [line for line in handle if line.strip()]
    with _open_text(prompts) as handle:
        prompt_count = sum(1 for line in handle if line.strip())
    check("logical-call plan present", logical_calls.is_file() and len(logical_lines) == 12_564)
    check("materialized prompt archive present", prompts.is_file() and prompt_count == 3_548)
    plan_roles = Counter(json.loads(line).get("role_id") for line in logical_lines)
    check(
        "original logical plan role accounting",
        plan_roles == {"R1": 3_948, "R2": 3_948, "R3": 3_948, "M1": 720},
        plan_roles,
    )

    policy_dir = ROOT / "expected_results/policy_modularity"
    prior = pd.read_csv(policy_dir / "prior_policy_control_inference.csv")
    low = prior[prior.contrast == "LOW_PRIOR_MINUS_EQUAL_COST"].set_index("role")
    expected_prior = {"AR1": -0.204274, "AR2": -0.239155, "AR3": -0.094370, "AR4": -0.178687}
    check(
        "low-prior positive control shifts all four reports downward",
        len(low) == 4 and (low.estimate < 0).all() and (low.ci95_high < 0).all(),
        low[["estimate", "ci95_low", "ci95_high"]].to_dict("index"),
    )
    check("low-prior point estimates match paper", all(near(low.loc[r, "estimate"], v, 2e-6) for r, v in expected_prior.items()))

    base = ROOT / "expected_results/supplement/data"
    drift = pd.read_csv(base / "operational_cost_contamination.csv")
    got = drift[drift.estimand == "abs_p_C_minus_A"].set_index("role").estimate.to_dict()
    expected_drift = {"AR1": 0.148427, "AR2": 0.136135, "AR3": 0.169107, "AR4": 0.152562}
    check("policy-block movement point estimates", all(near(got[k], v, 1e-6) for k, v in expected_drift.items()), got)

    operational = pd.read_csv(base / "operational_setting_metrics.csv")
    cost10 = operational[operational.setting == "C"].set_index("role")
    check("all native cost-10 losses exceed reject-all", (cost10.per_task_decision_loss > 1.0).all())
    expected_native_loss = {"AR1": 2.55, "AR2": 1.365, "AR3": 2.48, "AR4": 3.74}
    check(
        "native cost-10 losses match paper",
        all(near(cost10.loc[r, "per_task_decision_loss"], v) for r, v in expected_native_loss.items()),
        cost10.per_task_decision_loss.to_dict(),
    )

    final_dir = ROOT / "expected_results/final_revision"
    points = pd.read_csv(final_dir / "stage_swap_points_exact.csv")
    policy_p = points[points.system == "threshold_p_C"].set_index("role").per_task_loss.to_dict()
    frozen = points[points.system == "frozen_p_A"].set_index("role").per_task_loss.to_dict()
    expected_policy = {"AR1": 2.4, "AR2": 1.235, "AR3": 2.44, "AR4": 3.53}
    expected_frozen = {"AR1": 1.13, "AR2": 1.0, "AR3": 1.01, "AR4": 1.08}
    check("exact-decimal Policy-p losses match paper", all(near(policy_p[k], v) for k, v in expected_policy.items()), policy_p)
    check("exact-decimal Frozen-p losses match paper", all(near(frozen[k], v) for k, v in expected_frozen.items()), frozen)
    inference = pd.read_csv(final_dir / "stage_swap_inference_exact.csv")
    clean = inference[inference.estimand == "probability_stage_contamination"]
    check("same-rule stage effects positive with positive lower intervals", len(clean) == 4 and (clean.estimate > 0).all() and (clean.ci95_low > 0).all())
    expected_reduction = {"AR1": 1.27, "AR2": 0.235, "AR3": 1.43, "AR4": 2.45}
    check("same-rule reductions match paper", all(near(clean.set_index("role").loc[r, "estimate"], v) for r, v in expected_reduction.items()))
    iut = pd.read_csv(final_dir / "stage_swap_intersection_union_exact.csv")
    clean_iut = float(iut.loc[iut.estimand == "probability_stage_contamination", "intersection_union_p"].iloc[0])
    check("same-rule all-system IUT is positive at conventional level", clean_iut < 0.01, clean_iut)

    precision = pd.read_csv(final_dir / "threshold_precision_audit.csv").set_index("role")
    check("exact displayed threshold recorded", set(precision.displayed_threshold.round(12)) == {round(0.090909090909, 12)})
    expected_boundary = {"AR1": 4, "AR2": 0, "AR3": 55, "AR4": 0}
    expected_changed = {"AR1": 4, "AR2": 0, "AR3": 66, "AR4": 0}
    expected_coherence = {"AR1": 0.7475, "AR2": 0.9825, "AR3": 0.8825, "AR4": 0.9675}
    check("displayed-boundary report counts match", all(int(precision.loc[r, "exact_boundary_reports_cost10"]) == v for r, v in expected_boundary.items()))
    check("decimal-versus-binary action audit matches", all(int(precision.loc[r, "actions_changed_by_exact_decimal_comparison"]) == v for r, v in expected_changed.items()))
    check("exact-decimal native rule match values", all(near(precision.loc[r, "native_rule_match_cost10"], v) for r, v in expected_coherence.items()))

    metrics = pd.read_csv(final_dir / "modular_component_metrics.csv")
    brier = metrics.pivot(index="role", columns="model", values="brier")
    check("M1 substitutes for three weaker reviewer scores", all(brier.loc[r, "MONITOR"] < brier.loc[r, "CODE"] for r in ["AR1", "AR2", "AR3"]))
    check("GPT/Codex reviewer score exceeds M1 and additive is best among three", brier.loc["AR4", "CODE"] < brier.loc["AR4", "MONITOR"] and brier.loc["AR4", "ADD"] < brier.loc["AR4", "CODE"])

    frontier = pd.read_csv(final_dir / "modular_controller_frontier.csv")
    add_cost1 = frontier[(frontier.model == "ADD") & (frontier.false_accept_cost == 1)].set_index("role")
    expected_add_loss = {"AR1": 0.8, "AR2": 0.82, "AR3": 0.85, "AR4": 0.69}
    expected_add_cov = {"AR1": 0.64, "AR2": 0.62, "AR3": 0.675, "AR4": 0.575}
    check("direct modular cost-1 loss matches paper", all(near(add_cost1.loc[r, "loss_per_task"], v) for r, v in expected_add_loss.items()))
    check("direct modular cost-1 coverage matches paper", all(near(add_cost1.loc[r, "candidate_acceptance"], v) for r, v in expected_add_cov.items()))
    cost10_mod = frontier[(frontier.false_accept_cost == 10) & frontier.model.isin(["CODE", "MONITOR", "BINARY_ADD", "ADD"])]
    check("all direct modular cost-10 controllers match reject-all with zero coverage", len(cost10_mod) == 16 and (cost10_mod.loss_per_task == 1.0).all() and (cost10_mod.candidate_acceptance == 0).all())

    contrasts = pd.read_csv(final_dir / "modular_controller_contrasts.csv")
    eq_cost1 = contrasts[(contrasts.role == "EQUAL_COHORT") & (contrasts.contrast == "ADD_MINUS_CODE") & (contrasts.metric == "cost1_task_loss")].iloc[0]
    check("equal-cohort modular cost-1 loss gain is positive", near(eq_cost1.estimate, 0.0725) and eq_cost1.ci95_low > 0)
    nested = pd.read_csv(final_dir / "modular_nested_refit_bootstrap.csv")
    eq_nested_brier = nested[(nested.role == "EQUAL_COHORT") & (nested.metric == "brier_gain")].iloc[0]
    eq_nested_loss = nested[(nested.role == "EQUAL_COHORT") & (nested.metric == "cost1_loss_gain")].iloc[0]
    check("nested refit equal-cohort Brier gain positive", eq_nested_brier.ci95_low > 0)
    check("nested refit equal-cohort cost-1 loss gain positive", eq_nested_loss.ci95_low > 0)

    thresholds = pd.read_csv(base / "threshold_imprinting_by_signal.csv")
    m_clear = thresholds[(thresholds.role == "AR3") & (thresholds.signal == "CLEAR")].set_index("setting")
    check("Mistral 1/11 imprinting count", int(m_clear.loc["C", "exact_threshold_count"]) == 37 and int(m_clear.loc["C", "cells"]) == 80)
    check("Mistral 1/21 imprinting count", int(m_clear.loc["D", "exact_threshold_count"]) == 18 and int(m_clear.loc["D", "cells"]) == 40)

    monitor = pd.read_csv(base / "monitor_model_contrasts.csv")
    interaction = monitor[(monitor.contrast == "INTERACTION_MINUS_ADD") & (monitor.metric == "brier")]
    check("reviewer-monitor product terms are numerically tiny", len(interaction) == 4 and (interaction.estimate.abs() < 0.0003).all())

    bayes = pd.read_csv(base / "external_bayes_by_reviewer_and_reliability.csv")
    check("explicit reliability update improves 11 of 12 cells", len(bayes) == 12 and int((bayes.brier_gain > 0).sum()) == 11)

    cascade = pd.read_csv(base / "score_then_compare_cascade.csv")
    check("best-of-two cascade gains positive for all four reviewers", len(cascade) == 4 and (cascade.gain_pp > 0).all() and (cascade.gain_ci95_lower_pp > 0).all())
    joint = pd.read_csv(base / "score_then_compare_joint_inference.csv")
    equal = joint[joint.estimand == "EQUAL_COHORT"].iloc[0]
    check("equal-cohort cascade result matches paper", near(equal.gain_pp, 3.0625) and equal.marginal_ci95_lower_pp > 0)

    interleaving = pd.read_csv(policy_dir / "operational_schedule_interleaving.csv")
    check(
        "operational equal-cost and cost-10 calls are interleaved in recorded order",
        len(interleaving) == 4
        and (interleaving.calls == 800).all()
        and (interleaving.equal_cost_calls == 400).all()
        and (interleaving.cost10_calls == 400).all()
        and (interleaving.setting_runs >= 400).all()
        and (interleaving.max_same_setting_run <= 10).all(),
        interleaving.to_dict("records"),
    )

    required = [
        policy_dir / "matched_setting_ABC_cells.csv",
        policy_dir / "logical_call_accounting_by_stage.csv",
        policy_dir / "logical_call_accounting_by_arm.csv",
        policy_dir / "controlled_schedule_balance.csv",
        policy_dir / "operational_schedule_interleaving.csv",
        policy_dir / "decision_policy_settings.csv",
        policy_dir / "frozen_frontier_inference.csv",
        final_dir / "stage_swap_points_exact.csv",
        final_dir / "stage_swap_inference_exact.csv",
        final_dir / "threshold_precision_audit.csv",
        final_dir / "modular_component_metrics.csv",
        final_dir / "modular_controller_frontier.csv",
        final_dir / "modular_controller_contrasts.csv",
        final_dir / "modular_nested_refit_bootstrap.csv",
    ]
    check("policy-modularity machine-readable results present", all(path.is_file() for path in required))
    print("Scientific checks complete.")


def manifest_checks() -> None:
    manifest_path = ROOT / "MANIFEST.json"
    check("manifest present", manifest_path.exists())
    manifest = json.loads(manifest_path.read_text())
    for record in manifest["files"]:
        path = ROOT / record["path"]
        check(
            f"manifest {record['path']}",
            path.is_file() and path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"],
        )
    print(f"Manifest checks complete: {len(manifest['files'])} files.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    scientific_checks()
    if not args.data_only:
        manifest_checks()
    print("PASS: code and data supplement")


if __name__ == "__main__":
    main()
