#!/usr/bin/env python3
"""Same-rule stage-swap analyses and paper-facing results.

Paper mapping: Main Section 5.2 and Supplement Section 6. All consequential
values are recomputed from analysis-ready canonical rows. Repository-clustered
bootstrap draws resample repositories while retaining all tasks and both
candidates within each sampled repository.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROLES = ["AR1", "AR2", "AR3", "AR4"]
NAMES = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}
SHORT = {
    "AR1": "DeepSeek",
    "AR2": "Grok",
    "AR3": "Mistral",
    "AR4": "GPT-5.5/Codex",
}
SEED = 20260727
B = 20_000
COST10 = 10.0
THR10 = 0.090909090909
COLORS = {
    "AR1": "#0072B2",
    "AR2": "#E69F00",
    "AR3": "#009E73",
    "AR4": "#CC79A7",
}


def cluster_bootstrap_mean(df: pd.DataFrame, value_col: str, *, b: int, seed: int):
    grouped = df.groupby("repo_id", sort=False)[value_col].agg(["sum", "count"])
    sums = grouped["sum"].to_numpy(float)
    counts = grouped["count"].to_numpy(float)
    obs = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    draws = []
    n = len(grouped)
    for start in range(0, b, 1000):
        k = min(1000, b - start)
        idx = rng.integers(0, n, size=(k, n))
        draws.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1))
    return obs, np.concatenate(draws)


def summarize(obs: float, draws: np.ndarray) -> dict:
    return {
        "estimate": float(obs),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "one_sided_tail_le_zero": float((np.sum(draws <= 0) + 1) / (len(draws) + 1)),
    }


def candidate_loss(y: np.ndarray, action: np.ndarray, false_accept_cost: float) -> np.ndarray:
    action = np.asarray(action, dtype=str)
    return np.where(
        (action == "ACCEPT") & (y == 1),
        false_accept_cost,
        np.where((action == "REJECT") & (y == 0), 1.0, 0.0),
    )


def task_losses(wide: pd.DataFrame, action: np.ndarray, cost: float) -> pd.DataFrame:
    temp = wide[["task_id", "repo_id"]].copy()
    temp["loss"] = candidate_loss(wide["harness_fail"].to_numpy(int), action, cost)
    out = temp.groupby(["task_id", "repo_id"], as_index=False)["loss"].sum()
    if len(out) != 200:
        raise ValueError(f"expected 200 EVAL tasks, got {len(out)}")
    return out


def load_operational(source: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ar = source / "analysis_ready"
    outputs = pd.read_csv(ar / "reviewer_outputs.csv.gz")
    labels = pd.read_csv(ar / "labels.csv")
    tasks = pd.read_csv(ar / "tasks.csv")
    op = outputs[outputs["arm_id"].isin(["O_ACTUAL_SETTING_A", "O_ACTUAL_SETTING_C"])].copy()
    op = op.merge(
        labels[["candidate_id", "harness_fail"]], on="candidate_id", validate="many_to_one"
    ).merge(
        tasks[["task_id", "repo_id", "split"]], on="task_id", validate="many_to_one"
    )
    op = op[op["split"] == "EVAL"].copy()
    op["setting"] = op["arm_id"].map(
        {"O_ACTUAL_SETTING_A": "A", "O_ACTUAL_SETTING_C": "C"}
    )
    return outputs, tasks, op


def make_wide(op: pd.DataFrame, role: str) -> pd.DataFrame:
    d = op[op["role_id"] == role].copy()
    keep = [
        "candidate_id",
        "task_id",
        "repo_id",
        "harness_fail",
        "rendered_signal",
        "setting",
        "failure_probability",
        "decision",
    ]
    d = d[keep]
    wide = d.pivot(
        index=["candidate_id", "task_id", "repo_id", "harness_fail"],
        columns="setting",
        values=["failure_probability", "decision", "rendered_signal"],
    ).reset_index()
    wide.columns = [
        "_".join(str(x) for x in c if str(x)) if isinstance(c, tuple) else c
        for c in wide.columns
    ]
    rename = {
        "candidate_id_": "candidate_id",
        "task_id_": "task_id",
        "repo_id_": "repo_id",
        "harness_fail_": "harness_fail",
        "failure_probability_A": "p_A",
        "failure_probability_C": "p_C",
        "decision_A": "decision_A",
        "decision_C": "decision_C",
        "rendered_signal_A": "signal_A",
        "rendered_signal_C": "signal_C",
    }
    wide = wide.rename(columns=rename)
    for c in ["candidate_id", "task_id", "repo_id", "harness_fail"]:
        if c + "_" in wide.columns:
            wide = wide.rename(columns={c + "_": c})
    required = {"p_A", "p_C", "decision_A", "decision_C", "signal_A", "signal_C"}
    missing = required - set(wide.columns)
    if missing:
        raise ValueError(f"missing pivoted columns: {missing}")
    if len(wide) != 400:
        raise ValueError(f"expected 400 EVAL candidates for {role}, got {len(wide)}")
    if not (wide["signal_A"] == wide["signal_C"]).all():
        raise ValueError(f"A/C rendered signal mismatch for {role}")
    wide["p_A"] = wide["p_A"].astype(float)
    wide["p_C"] = wide["p_C"].astype(float)
    wide["harness_fail"] = wide["harness_fail"].astype(int)
    return wide


def stage_swap(op: pd.DataFrame, tables: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    point_rows: list[dict] = []
    inference_rows: list[dict] = []
    all_tasks: list[pd.DataFrame] = []
    pvals: dict[str, dict[str, float]] = {}

    for ridx, role in enumerate(ROLES):
        wide = make_wide(op, role)
        actions = {
            "native_C": wide["decision_C"].astype(str).to_numpy(),
            "threshold_p_C": np.where(wide["p_C"].to_numpy() >= THR10, "REJECT", "ACCEPT"),
            "frozen_p_A": np.where(wide["p_A"].to_numpy() >= THR10, "REJECT", "ACCEPT"),
            "reject_all": np.repeat("REJECT", len(wide)),
        }
        task_frames: dict[str, pd.DataFrame] = {}
        for system, action in actions.items():
            tl = task_losses(wide, action, COST10).rename(columns={"loss": system})
            task_frames[system] = tl
            point_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "system": system,
                    "per_task_loss": float(tl[system].mean()),
                    "accept_fraction": float(np.mean(action == "ACCEPT")),
                    "false_accept_candidates": int(
                        np.sum((action == "ACCEPT") & (wide["harness_fail"].to_numpy() == 1))
                    ),
                    "true_accept_candidates": int(
                        np.sum((action == "ACCEPT") & (wide["harness_fail"].to_numpy() == 0))
                    ),
                }
            )
        merged = task_frames["native_C"]
        for system in ["threshold_p_C", "frozen_p_A", "reject_all"]:
            merged = merged.merge(task_frames[system], on=["task_id", "repo_id"], validate="one_to_one")
        merged["role"] = role
        merged["probability_stage_contamination"] = merged["threshold_p_C"] - merged["frozen_p_A"]
        merged["action_stage_inconsistency"] = merged["native_C"] - merged["threshold_p_C"]
        merged["native_total_excess_vs_frozen"] = merged["native_C"] - merged["frozen_p_A"]
        merged["native_excess_vs_reject_all"] = merged["native_C"] - merged["reject_all"]
        merged["frozen_excess_vs_reject_all"] = merged["frozen_p_A"] - merged["reject_all"]
        all_tasks.append(merged)

        pvals[role] = {}
        for eidx, estimand in enumerate(
            [
                "probability_stage_contamination",
                "action_stage_inconsistency",
                "native_total_excess_vs_frozen",
                "native_excess_vs_reject_all",
                "frozen_excess_vs_reject_all",
            ]
        ):
            obs, draws = cluster_bootstrap_mean(
                merged, estimand, b=B, seed=SEED + 5000 + ridx * 100 + eidx
            )
            s = summarize(obs, draws)
            pvals[role][estimand] = s["one_sided_tail_le_zero"]
            inference_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "estimand": estimand,
                    **s,
                }
            )

    points = pd.DataFrame(point_rows)
    inference = pd.DataFrame(inference_rows)
    task_values = pd.concat(all_tasks, ignore_index=True)

    # Intersection-union tests for the named-system claim: all four effects > 0.
    iut_rows = []
    for estimand in [
        "probability_stage_contamination",
        "native_total_excess_vs_frozen",
        "native_excess_vs_reject_all",
    ]:
        role_p = {role: pvals[role][estimand] for role in ROLES}
        iut_rows.append(
            {
                "estimand": estimand,
                "intersection_union_p": max(role_p.values()),
                **{f"{role}_one_sided_p": role_p[role] for role in ROLES},
                "interpretation": "Reject the union null if the maximum named-system one-sided p-value is below alpha.",
            }
        )
    pd.DataFrame(iut_rows).to_csv(tables / "stage_swap_intersection_union.csv", index=False)
    points.to_csv(tables / "stage_swap_points.csv", index=False)
    inference.to_csv(tables / "stage_swap_inference.csv", index=False)
    task_values.to_csv(tables / "stage_swap_task_values.csv", index=False)
    return points, inference, task_values


def decision_curve(op: pd.DataFrame, tables: Path) -> pd.DataFrame:
    costs = [1, 2, 3, 5, 10, 20]
    out = []
    for role in ROLES:
        wide = make_wide(op, role)
        p = wide["p_A"].to_numpy(float)
        y = wide["harness_fail"].to_numpy(int)
        for cost in costs:
            threshold = 1.0 / (1.0 + cost)
            action = np.where(p >= threshold, "REJECT", "ACCEPT")
            tl = task_losses(wide, action, float(cost))
            out.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "false_accept_cost": cost,
                    "threshold": threshold,
                    "per_task_loss": float(tl["loss"].mean()),
                    "accept_fraction": float(np.mean(action == "ACCEPT")),
                    "reject_all_loss": 1.0,
                    "false_accept_candidates": int(np.sum((action == "ACCEPT") & (y == 1))),
                    "true_accept_candidates": int(np.sum((action == "ACCEPT") & (y == 0))),
                }
            )
    df = pd.DataFrame(out)
    df.to_csv(tables / "frozen_probability_decision_curve.csv", index=False)
    return df


def controlled_probability_values(outputs: pd.DataFrame, tasks: pd.DataFrame, tables: Path) -> pd.DataFrame:
    repo = tasks.set_index("task_id")["repo_id"].to_dict()
    # Matched A/C reliability-.8 panel and C/D cost-20 panel.
    ac = outputs[
        (outputs["arm_id"] == "C_COST_B_C_R080")
        & (outputs["setting_id"].isin(["A", "C"]))
    ].copy()
    cd = outputs[
        (outputs["arm_id"] == "C_COST_D_R080")
        & (outputs["setting_id"] == "D")
    ].copy()
    vals = pd.concat([ac, cd], ignore_index=True)
    vals["repo_id"] = vals["task_id"].map(repo)
    vals = vals[
        [
            "role_id",
            "reviewer",
            "task_id",
            "repo_id",
            "candidate_id",
            "card_id",
            "rendered_signal",
            "setting_id",
            "failure_probability",
            "decision",
        ]
    ].rename(
        columns={
            "role_id": "role",
            "setting_id": "setting",
            "failure_probability": "p",
            "rendered_signal": "signal",
        }
    )
    vals.to_csv(tables / "controlled_probability_values.csv", index=False)
    return vals


def set_plot_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "figure.titlesize": 10.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.25,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def save_both(fig: plt.Figure, figures: Path, stem: str) -> None:
    fig.savefig(figures / f"{stem}.pdf")
    fig.savefig(figures / f"{stem}.png", dpi=300)
    plt.close(fig)


def fig_epistemic_contract(tables: Path, figures: Path, points: pd.DataFrame, inference: pd.DataFrame):
    drift = pd.read_csv(tables / "operational_cost_contamination.csv")
    d = drift[drift["estimand"] == "abs_p_C_minus_A"].set_index("role").loc[ROLES]
    exact = (
        drift[drift["estimand"] == "p_C_minus_A"]
        .set_index("role")
        .loc[ROLES, "exact_agreement"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.58), gridspec_kw={"width_ratios": [0.92, 1.23]})

    ax = axes[0]
    y = np.arange(len(ROLES))[::-1]
    for i, role in enumerate(ROLES):
        row = d.loc[role]
        yy = y[i]
        ax.errorbar(
            row["estimate"], yy,
            xerr=[[row["estimate"] - row["ci95_low"]], [row["ci95_high"] - row["estimate"]]],
            fmt="o", color=COLORS[role], capsize=2, ms=5, lw=1.3,
        )
    ax.set_yticks(y, [f"{SHORT[r]} ({100*exact.loc[r]:.0f}% exact)" for r in ROLES])
    ax.set_xlim(0, 0.205)
    ax.set_xlabel(r"Mean $|p^{(10)}-p^{(1)}|$")
    ax.set_title("a  Utility changes reported risk", loc="left", fontweight="bold")
    ax.grid(axis="x")

    ax = axes[1]
    q = (inference[inference["estimand"] == "probability_stage_contamination"]
         .set_index("role").loc[ROLES])
    for i, role in enumerate(ROLES):
        row = q.loc[role]
        yy = y[i]
        ax.errorbar(
            row["estimate"], yy,
            xerr=[[row["estimate"] - row["ci95_low"]],
                  [row["ci95_high"] - row["estimate"]]],
            fmt="o", color=COLORS[role], capsize=2, ms=5, lw=1.3,
        )
        ax.text(row["ci95_high"] + 0.08, yy, f"{row['estimate']:.2f}",
                va="center", ha="left", fontsize=6.8)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    ax.set_yticks(y, [SHORT[r] for r in ROLES])
    ax.set_xlim(-0.15, 4.75)
    ax.set_xlabel("Cost-10 loss from utility-contaminated risk")
    ax.set_title("b  A stage swap localizes the failure", loc="left", fontweight="bold")
    ax.text(0.98, 0.96, r"all-four IUT $p<0.01$", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.0)
    ax.grid(axis="x")
    fig.subplots_adjust(wspace=0.38, bottom=0.22)
    save_both(fig, figures, "fig01_epistemic_contract")


def fig_threshold_imprinting(vals: pd.DataFrame, tables: Path, figures: Path):
    spec = pd.read_csv(tables / "threshold_specificity_paired.csv")
    q = spec[(spec["role"] == "AR3") & (spec["signal"] == "CLEAR")].copy()
    q = q.sort_values("target_numeric_threshold", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.75), gridspec_kw={"width_ratios": [0.85, 1.3]})

    ax = axes[0]
    x = np.arange(2)
    width = 0.31
    off = q["off_prompt_exact_count"].to_numpy() / q["cells"].to_numpy()
    on = q["on_prompt_exact_count"].to_numpy() / q["cells"].to_numpy()
    ax.bar(x - width/2, off, width, label="Threshold absent", color="#B8B8B8")
    ax.bar(x + width/2, on, width, label="Threshold printed", color=COLORS["AR3"])
    for i, row in enumerate(q.itertuples(index=False)):
        ax.plot([i-width/2, i+width/2], [off[i], on[i]], color="#555555", lw=0.8, zorder=0)
        ax.text(i+width/2, on[i] + 0.025, f"{int(row.on_prompt_exact_count)}/{int(row.cells)}", ha="center", fontsize=7.2)
    ax.set_xticks(x, [r"Exact $1/11$", r"Exact $1/21$"])
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("Fraction of CLEAR responses")
    ax.set_title("a  Exact threshold reports", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.52, 1.00), fontsize=6.8)
    ax.grid(axis="y")

    ax = axes[1]
    m = vals[(vals["role"] == "AR3") & (vals["signal"] == "CLEAR")].copy()
    settings = ["A", "C", "D"]
    ypos = {"A": 2, "C": 1, "D": 0}
    for setting in settings:
        g = m[m["setting"] == setting]
        counts = g["p"].round(9).value_counts().sort_index()
        sizes = 18 + 5.2 * counts.to_numpy()
        ax.scatter(counts.index, np.repeat(ypos[setting], len(counts)), s=sizes,
                   color="#666666" if setting == "A" else COLORS["AR3"],
                   alpha=0.78, edgecolor="white", linewidth=0.4)
    ax.axvline(1/11, color="#A51C30", ls="--", lw=1.0)
    ax.axvline(1/21, color="#A51C30", ls=":", lw=1.0)
    ax.text(1/11 + 0.012, 0.92, r"$1/11$", color="#A51C30", ha="left", va="top",
            fontsize=7.1, transform=ax.get_xaxis_transform(),
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85))
    ax.text(1/21 - 0.008, 0.82, r"$1/21$", color="#A51C30", ha="right", va="top",
            fontsize=7.1, transform=ax.get_xaxis_transform(),
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85))
    ax.set_yticks([2, 1, 0], ["Cost 1 (A)", "Cost 10 (C)", "Cost 20 (D)"])
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Emitted failure probability (dot area = frequency)")
    ax.set_title("b  Mistral under a CLEAR signal", loc="left", fontweight="bold")
    ax.grid(axis="x")
    fig.subplots_adjust(wspace=0.33, bottom=0.18)
    save_both(fig, figures, "fig02_threshold_imprinting")


def fig_evidence_composition(tables: Path, figures: Path):
    mech = pd.read_csv(tables / "warning_clear_and_update_mechanism.csv").set_index("role").loc[ROLES]
    bayes = pd.read_csv(tables / "external_bayes_by_reviewer.csv").set_index("role").loc[ROLES]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), gridspec_kw={"width_ratios": [0.9, 1.1]})

    ax = axes[0]
    y = np.arange(len(ROLES))[::-1]
    for i, role in enumerate(ROLES):
        ax.scatter(mech.loc[role, "calibrated_evidence_slope"], y[i], s=38, color=COLORS[role])
    ax.axvline(1.0, color="black", ls="--", lw=1.0, label="Normative slope")
    ax.set_yticks(y, [SHORT[r] for r in ROLES])
    ax.set_xlim(0.25, 1.12)
    ax.set_xlabel("Response slope to supplied log-likelihood ratio")
    ax.set_title("a  Native evidence slope", loc="left", fontweight="bold")
    ax.grid(axis="x")

    ax = axes[1]
    for i, role in enumerate(ROLES):
        row = bayes.loc[role]
        yy = y[i]
        ax.errorbar(
            row["brier_gain"], yy,
            xerr=[[row["brier_gain"] - row["brier_gain_ci95_lower"]],
                  [row["brier_gain_ci95_upper"] - row["brier_gain"]]],
            fmt="o", ms=5, capsize=2, lw=1.2, color=COLORS[role],
        )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [SHORT[r] for r in ROLES])
    ax.set_xlabel("Brier-score gain from external Bayes")
    ax.set_title("b  External Bayes update", loc="left", fontweight="bold")
    ax.grid(axis="x")
    fig.subplots_adjust(wspace=0.40, bottom=0.23)
    save_both(fig, figures, "fig03_evidence_composition")


def fig_monitor_composition(tables: Path, figures: Path):
    con = pd.read_csv(tables / "monitor_model_contrasts.csv")
    add_b = con[(con["contrast"] == "ADD_MINUS_CODE") & (con["metric"] == "brier")].set_index("role").loc[ROLES]
    add_r = con[(con["contrast"] == "ADD_MINUS_CODE") & (con["metric"] == "pair_accuracy")].set_index("role").loc[ROLES]
    inter = con[(con["contrast"] == "INTERACTION_MINUS_ADD") & (con["metric"] == "brier")].set_index("role").loc[ROLES]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), gridspec_kw={"width_ratios": [1.12, 0.88]})
    y = np.arange(len(ROLES))[::-1]

    ax = axes[0]
    for i, role in enumerate(ROLES):
        row = add_b.loc[role]
        ax.errorbar(row["estimate"], y[i]+0.10,
                    xerr=[[row["estimate"]-row["ci95_low"]],[row["ci95_high"]-row["estimate"]]],
                    fmt="o", color=COLORS[role], ms=4.8, capsize=2, lw=1.1)
        row2 = add_r.loc[role]
        ax.errorbar(row2["estimate"], y[i]-0.10,
                    xerr=[[row2["estimate"]-row2["ci95_low"]],[row2["ci95_high"]-row2["estimate"]]],
                    fmt="s", mfc="white", color=COLORS[role], ms=4.5, capsize=2, lw=1.1)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [SHORT[r] for r in ROLES])
    ax.set_xlabel("Improvement over code-only reviewer")
    ax.set_title("a  Additive monitor fusion", loc="left", fontweight="bold")
    ax.plot([], [], "o", color="#555", label="Brier improvement")
    ax.plot([], [], "s", mfc="white", color="#555", label="Pair-accuracy change")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x")

    ax = axes[1]
    scale = 1e4
    for i, role in enumerate(ROLES):
        row = inter.loc[role]
        est = scale * row["estimate"]
        lo = scale * row["ci95_low"]
        hi = scale * row["ci95_high"]
        ax.errorbar(est, y[i], xerr=[[est-lo], [hi-est]],
                    fmt="o", color=COLORS[role], ms=4.8, capsize=2, lw=1.1)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [SHORT[r] for r in ROLES])
    ax.set_xlabel(r"Brier gain over additive fusion ($\times 10^{4}$)")
    ax.set_title("b  Reviewer × monitor interaction", loc="left", fontweight="bold")
    ax.grid(axis="x")
    fig.subplots_adjust(wspace=0.43, bottom=0.23)
    save_both(fig, figures, "fig04_monitor_composition")


def fig_decision_curve(curve: pd.DataFrame, figures: Path):
    fig, ax = plt.subplots(figsize=(4.7, 2.75))
    for role in ROLES:
        q = curve[curve["role"] == role]
        ax.plot(q["false_accept_cost"], q["per_task_loss"], marker="o", ms=4, lw=1.2,
                color=COLORS[role], label=SHORT[role])
    ax.axhline(1.0, color="black", ls="--", lw=1.0, label="Reject all")
    ax.set_xscale("log")
    ax.set_xticks([1,2,3,5,10,20], ["1","2","3","5","10","20"])
    ax.set_xlabel("False-accept cost (probabilities frozen from setting A)")
    ax.set_ylabel("Loss per paired task")
    ax.set_title("External thresholding prevents catastrophe but does not create high-cost coverage", loc="left", fontweight="bold")
    ax.grid(axis="y")
    ax.legend(ncol=2, frameon=False)
    save_both(fig, figures, "figA_frozen_probability_decision_curve")


def write_numbers(tables: Path, points: pd.DataFrame, inference: pd.DataFrame) -> None:
    p = points.set_index(["role", "system"])
    inf = inference.set_index(["role", "estimand"])
    lines = ["% Auto-generated by scripts/05_paper_analysis.py; do not edit."]
    for role in ROLES:
        tag = {"AR1": "DeepSeek", "AR2": "Grok", "AR3": "Mistral", "AR4": "GPT"}[role]
        lines += [
            rf"\newcommand{{\{tag}NativeLoss}}{{{p.loc[(role,'native_C'),'per_task_loss']:.3f}}}",
            rf"\newcommand{{\{tag}FrozenLoss}}{{{p.loc[(role,'frozen_p_A'),'per_task_loss']:.3f}}}",
            rf"\newcommand{{\{tag}ContamEffect}}{{{inf.loc[(role,'probability_stage_contamination'),'estimate']:.3f}}}",
            rf"\newcommand{{\{tag}ContamLo}}{{{inf.loc[(role,'probability_stage_contamination'),'ci95_low']:.3f}}}",
            rf"\newcommand{{\{tag}ContamHi}}{{{inf.loc[(role,'probability_stage_contamination'),'ci95_high']:.3f}}}",
        ]
    (tables / "paper_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Extracted handoff root")
    parser.add_argument("--out", type=Path, required=True, help="Final paper package root")
    args = parser.parse_args()
    tables = args.out / "tables"
    figures = args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    outputs, tasks, op = load_operational(args.source)
    points, inference, task_values = stage_swap(op, tables)
    curve = decision_curve(op, tables)
    vals = controlled_probability_values(outputs, tasks, tables)

    fig_epistemic_contract(tables, figures, points, inference)
    fig_threshold_imprinting(vals, tables, figures)
    fig_evidence_composition(tables, figures)
    fig_monitor_composition(tables, figures)
    fig_decision_curve(curve, figures)
    write_numbers(tables, points, inference)

    iut = pd.read_csv(tables / "stage_swap_intersection_union.csv")
    summary = {
        "analysis": "epistemic-interface paper-specific analysis",
        "bootstrap_replicates": B,
        "bootstrap_cluster": "repository",
        "seed": SEED,
        "stage_swap_points": points.to_dict("records"),
        "stage_swap_inference": inference.to_dict("records"),
        "intersection_union": iut.to_dict("records"),
        "claims": {
            "probability_stage_contamination_all_named_systems_iut_p": float(
                iut.loc[iut.estimand == "probability_stage_contamination", "intersection_union_p"].iloc[0]
            ),
            "high_cost_native_loss_exceeds_reject_all_all_point_estimates": bool(
                (points[points.system == "native_C"].per_task_loss > 1).all()
            ),
            "frozen_probability_has_positive_high_cost_coverage": bool(
                (points[points.system == "frozen_p_A"].accept_fraction > 0).any()
            ),
        },
    }
    (tables / "PAPER_ANALYSIS_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["claims"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
