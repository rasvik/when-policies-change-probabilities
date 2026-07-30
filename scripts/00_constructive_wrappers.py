#!/usr/bin/env python3
"""Constructive wrapper analyses used in the technical supplement.

Paper mapping: Supplement Sections 7.3 and 8. The script recomputes the
reliability-qualified coded update and the best-of-two collision cascade from
canonical rows. Calibration and fallback choices use CAL only; EVAL labels are
used only for final reporting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)

ROLES = ["AR1", "AR2", "AR3", "AR4"]
NAMES = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}
METHODS = {
    "AR1": "platt_raw",
    "AR2": "platt_logit",
    "AR3": "platt_raw",
    "AR4": "platt_logit",
}
CARD_R = {"SYM_R055": 0.55, "SYM_R080": 0.80, "SYM_R095": 0.95}
EPS = 0.001
SEED = 20260727
B = 20000


def clip_p(x):
    return np.clip(np.asarray(x, dtype=float), EPS, 1 - EPS)


def logit(x):
    x = clip_p(x)
    return np.log(x) - np.log1p(-x)


def invlogit(x):
    x = np.asarray(x, dtype=float)
    return 1 / (1 + np.exp(-x))


def pair_credit(pass_risk: float, fail_risk: float) -> float:
    if pass_risk == fail_risk:
        return 0.5
    return float(pass_risk < fail_risk)


def task_pair_table(mx: pd.DataFrame, role: str) -> pd.DataFrame:
    rows = []
    pcol = f"{role}_failure_probability"
    for task_id, g in mx.groupby("task_id", sort=False):
        p = g[g.harness_fail == 0].iloc[0]
        f = g[g.harness_fail == 1].iloc[0]
        pr, fr = float(p[pcol]), float(f[pcol])
        rows.append(
            {
                "task_id": task_id,
                "repo_id": p.repo_id,
                "split": p.split,
                "fold": int(p.fold),
                "pass_risk": pr,
                "fail_risk": fr,
                "margin": abs(pr - fr),
                "tie": int(pr == fr),
                "credit": pair_credit(pr, fr),
            }
        )
    return pd.DataFrame(rows)


def cluster_bootstrap_task_values(
    task_df: pd.DataFrame,
    value_cols: list[str],
    B: int = B,
    seed: int = SEED,
):
    grouped = task_df.groupby("repo_id", sort=False)[value_cols].agg(["sum", "count"])
    # Equal task weighting; all value columns have one row per task.
    sums = np.column_stack([grouped[(c, "sum")].to_numpy(float) for c in value_cols])
    counts = grouped[(value_cols[0], "count")].to_numpy(float)
    obs = sums.sum(axis=0) / counts.sum()
    rng = np.random.default_rng(seed)
    draws = []
    n = len(counts)
    for start in range(0, B, 1000):
        b = min(1000, B - start)
        idx = rng.integers(0, n, size=(b, n))
        draws.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None])
    return obs, np.concatenate(draws, axis=0)


def bootstrap_summary(obs: float, draws: np.ndarray, positive=True):
    return {
        "estimate": float(obs),
        "ci95_lower": float(np.quantile(draws, 0.025)),
        "ci95_upper": float(np.quantile(draws, 0.975)),
        "one_sided_lower_95": float(np.quantile(draws, 0.05)),
        "bootstrap_tail_le_zero": float((np.sum(draws <= 0) + 1) / (len(draws) + 1)) if positive else np.nan,
        "bootstrap_replicates": int(len(draws)),
    }


class Calibrator:
    def __init__(self, method: str):
        self.method = method
        self.model = None

    def _x(self, p):
        p = np.asarray(p, dtype=float)
        if self.method == "platt_logit":
            return logit(p).reshape(-1, 1)
        if self.method == "platt_raw":
            return p.reshape(-1, 1)
        raise ValueError(self.method)

    def fit(self, p, y):
        # C=np.inf is the current sklearn equivalent of unpenalized logistic regression.
        self.model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=10000).fit(self._x(p), y)
        return self

    def predict(self, p):
        return self.model.predict_proba(self._x(p))[:, 1]


def compute_cal_selection(mx: pd.DataFrame, tables: Path):
    cal = mx[mx.split.isin(["CAL_A", "CAL_B"])].copy()
    rows = []
    for role in ROLES:
        d = task_pair_table(cal, role)
        rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "cal_tasks": len(d),
                "tie_neutral_pair_accuracy": float(d.credit.mean()),
                "exact_ties": int(d.tie.sum()),
                "selected_as_fallback": False,
            }
        )
    out = pd.DataFrame(rows)
    selected = out.sort_values(["tie_neutral_pair_accuracy", "role"], ascending=[False, True]).iloc[0].role
    out.loc[out.role == selected, "selected_as_fallback"] = True
    out.to_csv(tables / "cal_reviewer_selection.csv", index=False)
    return selected, out


def compute_score_then_compare(mx, pair, reviewer_outputs, tables, figures, fallback_role):
    all_task = []
    summary_rows = []
    self_rows = []
    fold_rows = []

    for role in ROLES:
        p = pair.copy()
        a = p[f"{role}_candidate_1_risk"].to_numpy(float)
        b = p[f"{role}_candidate_2_risk"].to_numpy(float)
        c1_pass = (p.candidate_1_id == p.passing_candidate_id).to_numpy(float)
        c2_pass = (p.candidate_2_id == p.passing_candidate_id).to_numpy(float)
        raw = np.where(a < b, c1_pass, np.where(a > b, c2_pass, 0.5))
        tie = a == b
        fallback = p[f"{fallback_role}_direct_correct"].to_numpy(float)
        own_direct = p[f"{role}_direct_correct"].to_numpy(float)
        cascade = np.where(tie, fallback, raw)
        self_cascade = np.where(tie, own_direct, raw)

        d = pd.DataFrame(
            {
                "task_id": p.task_id,
                "repo_id": p.repo_id,
                "fold": p.fold,
                "role": role,
                "reviewer": NAMES[role],
                "raw_credit": raw,
                "cascade_credit": cascade,
                "gain": cascade - raw,
                "self_cascade_credit": self_cascade,
                "self_gain": self_cascade - raw,
                "trigger": tie.astype(int),
                "margin": np.abs(a - b),
                "fallback_correct": fallback,
            }
        )
        all_task.append(d)
        obs, draws = cluster_bootstrap_task_values(d, ["raw_credit", "cascade_credit", "gain", "trigger"], seed=SEED + ROLES.index(role))
        gain_s = bootstrap_summary(obs[2], draws[:, 2])
        summary_rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "fallback_role": fallback_role,
                "fallback_reviewer": NAMES[fallback_role],
                "eval_tasks": len(d),
                "base_tie_neutral_accuracy": float(obs[0]),
                "cascade_accuracy": float(obs[1]),
                "gain_pp": float(obs[2] * 100),
                "gain_ci95_lower_pp": float(gain_s["ci95_lower"] * 100),
                "gain_ci95_upper_pp": float(gain_s["ci95_upper"] * 100),
                "one_sided_lower_95_pp": float(gain_s["one_sided_lower_95"] * 100),
                "bootstrap_tail_le_zero": gain_s["bootstrap_tail_le_zero"],
                "escalation_fraction": float(obs[3]),
                "escalation_count": int(tie.sum()),
                "fallback_accuracy_on_escalated": float(fallback[tie].mean()) if tie.any() else np.nan,
                "gain_per_escalated_case_pp": float((cascade[tie].mean() - 0.5) * 100) if tie.any() else np.nan,
            }
        )
        obs_self, draws_self = cluster_bootstrap_task_values(d, ["raw_credit", "self_cascade_credit", "self_gain", "trigger"], seed=SEED + 20 + ROLES.index(role))
        self_s = bootstrap_summary(obs_self[2], draws_self[:, 2])
        self_rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "base_tie_neutral_accuracy": float(obs_self[0]),
                "same_reviewer_cascade_accuracy": float(obs_self[1]),
                "gain_pp": float(obs_self[2] * 100),
                "gain_ci95_lower_pp": float(self_s["ci95_lower"] * 100),
                "gain_ci95_upper_pp": float(self_s["ci95_upper"] * 100),
                "escalation_fraction": float(obs_self[3]),
            }
        )
        for fold, g in d.groupby("fold"):
            fold_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "fold": int(fold),
                    "tasks": len(g),
                    "escalations": int(g.trigger.sum()),
                    "base_accuracy": float(g.raw_credit.mean()),
                    "cascade_accuracy": float(g.cascade_credit.mean()),
                    "gain_pp": float(g.gain.mean() * 100),
                }
            )

    task_long = pd.concat(all_task, ignore_index=True)
    task_long.to_csv(tables / "score_then_compare_task_values.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(tables / "score_then_compare_cascade.csv", index=False)
    pd.DataFrame(self_rows).to_csv(tables / "same_reviewer_exact_tie_cascade.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(tables / "score_then_compare_by_fold.csv", index=False)

    # Joint/equal-cohort inference with shared repository resamples.
    wide = task_long.pivot(index=["task_id", "repo_id"], columns="role", values="gain").reset_index()
    wide["equal_cohort_gain"] = wide[ROLES].mean(axis=1)
    obs_joint, draws_joint = cluster_bootstrap_task_values(wide, ROLES + ["equal_cohort_gain"], seed=SEED + 100)
    se = draws_joint[:, :4].std(axis=0, ddof=1)
    max_t = np.max((obs_joint[:4] - draws_joint[:, :4]) / se, axis=1)
    crit = float(np.quantile(max_t, 0.95))
    sim_lower = obs_joint[:4] - crit * se
    joint_rows = []
    for i, role in enumerate(ROLES):
        joint_rows.append(
            {
                "estimand": role,
                "reviewer": NAMES[role],
                "gain_pp": float(obs_joint[i] * 100),
                "marginal_ci95_lower_pp": float(np.quantile(draws_joint[:, i], 0.025) * 100),
                "marginal_ci95_upper_pp": float(np.quantile(draws_joint[:, i], 0.975) * 100),
                "max_t_simultaneous_one_sided_lower_95_pp": float(sim_lower[i] * 100),
            }
        )
    eq = bootstrap_summary(obs_joint[4], draws_joint[:, 4])
    joint_rows.append(
        {
            "estimand": "EQUAL_COHORT",
            "reviewer": "Equal-weight four-reviewer cohort",
            "gain_pp": float(obs_joint[4] * 100),
            "marginal_ci95_lower_pp": float(eq["ci95_lower"] * 100),
            "marginal_ci95_upper_pp": float(eq["ci95_upper"] * 100),
            "max_t_simultaneous_one_sided_lower_95_pp": np.nan,
        }
    )
    joint_df = pd.DataFrame(joint_rows)
    joint_df["bootstrap_fraction_all_four_gains_positive"] = float(np.mean(np.all(draws_joint[:, :4] > 0, axis=1)))
    joint_df["max_t_critical_value"] = crit
    joint_df.to_csv(tables / "score_then_compare_joint_inference.csv", index=False)

    # Figure 1: before/after slope plot.
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    x0, x1 = 0, 1
    for _, row in summary.iterrows():
        ax.plot([x0, x1], [row.base_tie_neutral_accuracy * 100, row.cascade_accuracy * 100], marker="o", linewidth=2)
        ax.text(x1 + 0.035, row.cascade_accuracy * 100, f"{row.reviewer}  (+{row.gain_pp:.1f} pp; {row.escalation_fraction*100:.0f}% calls)", va="center", fontsize=9)
    ax.set_xticks([0, 1], ["Pointwise score ranking", "Score-then-compare cascade"])
    ax.set_ylabel("Held-out pair accuracy (%)")
    ax.set_xlim(-0.15, 2.15)
    ax.set_ylim(50, 80)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Exact score collisions trigger a CAL-selected comparison reviewer")
    fig.tight_layout()
    fig.savefig(figures / "figA_score_then_compare.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures / "figA_score_then_compare.pdf", bbox_inches="tight")
    plt.close(fig)

    return summary, joint_df


def compute_repeatability_sensitivity(pair, reviewer_outputs, tables):
    base = reviewer_outputs[reviewer_outputs.arm_id == "R_CODE_EVAL"][
        ["role_id", "task_id", "candidate_id", "failure_probability"]
    ].rename(columns={"failure_probability": "p0"})
    repeat = reviewer_outputs[reviewer_outputs.arm_id == "R_CODE_REPEAT"][
        ["role_id", "task_id", "candidate_id", "failure_probability"]
    ].rename(columns={"failure_probability": "p1"})
    r = repeat.merge(base, on=["role_id", "task_id", "candidate_id"], validate="one_to_one")
    r["abs_repeat_difference"] = (r.p1 - r.p0).abs()
    r.to_csv(tables / "repeatability_panel_differences.csv", index=False)

    rows = []
    for method in ["exact_tie", "median_abs_repeat", "mean_abs_repeat", "q75_abs_repeat", "rms_repeat"]:
        for role in ROLES:
            vals = r.loc[r.role_id == role, "abs_repeat_difference"]
            threshold = {
                "exact_tie": 0.0,
                "median_abs_repeat": float(vals.median()),
                "mean_abs_repeat": float(vals.mean()),
                "q75_abs_repeat": float(vals.quantile(0.75)),
                "rms_repeat": float(np.sqrt(np.mean(vals**2))),
            }[method]
            p = pair.copy()
            a = p[f"{role}_candidate_1_risk"].to_numpy(float)
            b = p[f"{role}_candidate_2_risk"].to_numpy(float)
            c1_pass = (p.candidate_1_id == p.passing_candidate_id).to_numpy(float)
            c2_pass = (p.candidate_2_id == p.passing_candidate_id).to_numpy(float)
            raw = np.where(a < b, c1_pass, np.where(a > b, c2_pass, 0.5))
            trigger = np.abs(a - b) <= threshold + 1e-12
            cascade = np.where(trigger, p.AR4_direct_correct.to_numpy(float), raw)
            d = pd.DataFrame(
                {
                    "repo_id": p.repo_id,
                    "raw": raw,
                    "cascade": cascade,
                    "gain": cascade - raw,
                    "trigger": trigger.astype(int),
                }
            )
            obs, draws = cluster_bootstrap_task_values(d, ["raw", "cascade", "gain", "trigger"], seed=SEED + 200 + ROLES.index(role))
            rows.append(
                {
                    "trigger_definition": method,
                    "role": role,
                    "reviewer": NAMES[role],
                    "threshold": threshold,
                    "base_accuracy": float(obs[0]),
                    "cascade_accuracy": float(obs[1]),
                    "gain_pp": float(obs[2] * 100),
                    "gain_ci95_lower_pp": float(np.quantile(draws[:, 2], 0.025) * 100),
                    "gain_ci95_upper_pp": float(np.quantile(draws[:, 2], 0.975) * 100),
                    "escalation_fraction": float(obs[3]),
                    "status": "exact-tie rule" if method == "exact_tie" else "repeatability sensitivity rule",
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(tables / "repeatability_trigger_sensitivity.csv", index=False)
    return out


def response_index(p_post, p0, r, signal):
    signed_llr = math.log(r / (1 - r)) * (1 if signal == "WARNING" else -1)
    delta = float(logit([p_post])[0] - logit([p0])[0])
    return float(np.clip(delta / signed_llr, -2, 2))


def compute_external_bayes(mx, reviewer_outputs, tables, figures):
    cal = mx[mx.split.isin(["CAL_A", "CAL_B"])].copy()
    models = {}
    for role in ROLES:
        model = Calibrator(METHODS[role]).fit(
            cal[f"{role}_failure_probability"].to_numpy(float),
            cal.harness_fail.to_numpy(int),
        )
        models[role] = model

    prob = reviewer_outputs[reviewer_outputs.arm_id == "C_PROB_SYM"].copy()
    merge_cols = ["candidate_id", "repo_id", "harness_fail"] + [f"{r}_failure_probability" for r in ROLES]
    prob = prob.merge(mx[merge_cols], on="candidate_id", validate="many_to_one")
    prob["r"] = prob.card_id.map(CARD_R).astype(float)
    all_cells = []
    reviewer_rows = []
    card_rows = []
    mechanism_rows = []
    decision_rows = []
    task_gain_by_role = {}
    decision_task_by_role_cost = {}

    for role in ROLES:
        x = prob[prob.role_id == role].copy()
        raw_base = x[f"{role}_failure_probability"].to_numpy(float)
        x["q0_calibrated"] = models[role].predict(raw_base)
        sign = np.where(x.signal == "WARNING", 1.0, -1.0)
        x["signed_llr"] = sign * np.log(x.r / (1 - x.r))
        x["external_bayes_probability"] = invlogit(logit(x.q0_calibrated) + x.signed_llr)
        y = x.harness_fail.to_numpy(int)
        r = x.r.to_numpy(float)
        x["signal_probability"] = np.where(
            x.signal == "WARNING",
            np.where(y == 1, r, 1 - r),
            np.where(y == 1, 1 - r, r),
        )
        pn = x.failure_probability.to_numpy(float)
        pe = x.external_bayes_probability.to_numpy(float)
        w = x.signal_probability.to_numpy(float)
        x["native_brier_weighted"] = w * (pn - y) ** 2
        x["external_brier_weighted"] = w * (pe - y) ** 2
        x["native_logloss_weighted"] = w * (-(y * np.log(clip_p(pn)) + (1 - y) * np.log(clip_p(1 - pn))))
        x["external_logloss_weighted"] = w * (-(y * np.log(clip_p(pe)) + (1 - y) * np.log(clip_p(1 - pe))))
        all_cells.append(x)

        # Expected score per candidate x card, then equal candidate/card/task averaging.
        cc = (
            x.groupby(["task_id", "repo_id", "candidate_id", "card_id"], as_index=False)[
                ["native_brier_weighted", "external_brier_weighted", "native_logloss_weighted", "external_logloss_weighted"]
            ]
            .sum()
        )
        task = cc.groupby(["task_id", "repo_id"], as_index=False)[
            ["native_brier_weighted", "external_brier_weighted", "native_logloss_weighted", "external_logloss_weighted"]
        ].mean()
        task["brier_gain"] = task.native_brier_weighted - task.external_brier_weighted
        task["logloss_gain"] = task.native_logloss_weighted - task.external_logloss_weighted
        task_gain_by_role[role] = task[["task_id", "repo_id", "brier_gain", "logloss_gain"]].copy()
        obs, draws = cluster_bootstrap_task_values(
            task,
            ["native_brier_weighted", "external_brier_weighted", "brier_gain", "native_logloss_weighted", "external_logloss_weighted", "logloss_gain"],
            seed=SEED + 300 + ROLES.index(role),
        )
        reviewer_rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "calibrator": METHODS[role],
                "tasks": len(task),
                "native_expected_brier": float(obs[0]),
                "external_bayes_expected_brier": float(obs[1]),
                "brier_gain": float(obs[2]),
                "brier_relative_reduction": float(obs[2] / obs[0]),
                "brier_gain_ci95_lower": float(np.quantile(draws[:, 2], 0.025)),
                "brier_gain_ci95_upper": float(np.quantile(draws[:, 2], 0.975)),
                "brier_gain_tail_le_zero": float((np.sum(draws[:, 2] <= 0) + 1) / (len(draws) + 1)),
                "native_expected_logloss": float(obs[3]),
                "external_bayes_expected_logloss": float(obs[4]),
                "logloss_gain": float(obs[5]),
                "logloss_gain_ci95_lower": float(np.quantile(draws[:, 5], 0.025)),
                "logloss_gain_ci95_upper": float(np.quantile(draws[:, 5], 0.975)),
            }
        )

        for card, g in cc.groupby("card_id"):
            card_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "card_id": card,
                    "reliability": CARD_R[card],
                    "candidate_card_cells": len(g),
                    "native_expected_brier": float(g.native_brier_weighted.mean()),
                    "external_bayes_expected_brier": float(g.external_brier_weighted.mean()),
                    "brier_gain": float((g.native_brier_weighted - g.external_brier_weighted).mean()),
                }
            )

        # A response: warning-minus-clear normalized update using the original point score as baseline.
        x["v_raw_baseline"] = [
            response_index(p, p0, rr, s)
            for p, p0, rr, s in zip(x.failure_probability, raw_base, x.r, x.signal)
        ]
        q = x.groupby(["task_id", "repo_id", "card_id", "signal"], as_index=False).v_raw_baseline.mean()
        q = q.pivot(index=["task_id", "repo_id", "card_id"], columns="signal", values="v_raw_baseline").reset_index()
        q["warning_minus_clear"] = q.WARNING - q.CLEAR
        qt = q.groupby(["task_id", "repo_id"], as_index=False).warning_minus_clear.mean()
        m_obs, m_draws = cluster_bootstrap_task_values(qt, ["warning_minus_clear"], seed=SEED + 400 + ROLES.index(role))

        # Native update regression after base calibration.
        yy = logit(x.failure_probability.to_numpy(float)) - logit(x.q0_calibrated.to_numpy(float))
        xx = x.signed_llr.to_numpy(float)
        X = np.column_stack([np.ones(len(xx)), xx])
        coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
        mechanism_rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "warning_minus_clear_response_index": float(m_obs[0]),
                "warning_minus_clear_ci95_lower": float(np.quantile(m_draws[:, 0], 0.025)),
                "warning_minus_clear_ci95_upper": float(np.quantile(m_draws[:, 0], 0.975)),
                "calibrated_update_intercept": float(coef[0]),
                "calibrated_evidence_slope": float(coef[1]),
            }
        )

        # Expected decision loss. Reject iff p > threshold; equality is an indifference tie resolved as ACCEPT.
        for cost in [1, 2, 3, 5, 10, 20]:
            threshold = 1 / (cost + 1)
            native_reject = pn > threshold
            ext_reject = pe > threshold
            native_loss = np.where(y == 1, np.where(native_reject, 0.0, cost), np.where(native_reject, 1.0, 0.0)) * w
            ext_loss = np.where(y == 1, np.where(ext_reject, 0.0, cost), np.where(ext_reject, 1.0, 0.0)) * w
            tmp = x[["task_id", "repo_id", "candidate_id", "card_id", "signal"]].copy()
            tmp["native_loss_weighted"] = native_loss
            tmp["external_loss_weighted"] = ext_loss
            cc_loss = tmp.groupby(["task_id", "repo_id", "candidate_id", "card_id"], as_index=False)[["native_loss_weighted", "external_loss_weighted"]].sum()
            task_loss = cc_loss.groupby(["task_id", "repo_id"], as_index=False)[["native_loss_weighted", "external_loss_weighted"]].mean()
            task_loss["loss_gain"] = task_loss.native_loss_weighted - task_loss.external_loss_weighted
            decision_task_by_role_cost[(role, cost)] = task_loss[["task_id", "repo_id", "loss_gain"]].copy()
            dob, ddraw = cluster_bootstrap_task_values(task_loss, ["native_loss_weighted", "external_loss_weighted", "loss_gain"], seed=SEED + 500 + 10 * ROLES.index(role) + cost)
            decision_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "false_accept_cost": cost,
                    "threshold": threshold,
                    "tie_convention": "REJECT iff p > threshold; equality ACCEPT (Bayes-risk indifference)",
                    "native_expected_loss": float(dob[0]),
                    "external_bayes_expected_loss": float(dob[1]),
                    "loss_gain": float(dob[2]),
                    "loss_gain_ci95_lower": float(np.quantile(ddraw[:, 2], 0.025)),
                    "loss_gain_ci95_upper": float(np.quantile(ddraw[:, 2], 0.975)),
                }
            )

    all_cells_df = pd.concat(all_cells, ignore_index=True)
    all_cells_df.to_csv(tables / "external_bayes_cell_values.csv", index=False)
    reviewer_df = pd.DataFrame(reviewer_rows)
    reviewer_df.to_csv(tables / "external_bayes_by_reviewer.csv", index=False)
    pd.DataFrame(card_rows).to_csv(tables / "external_bayes_by_reviewer_and_reliability.csv", index=False)
    mechanism_df = pd.DataFrame(mechanism_rows)
    mechanism_df.to_csv(tables / "warning_clear_and_update_mechanism.csv", index=False)
    decision_df = pd.DataFrame(decision_rows)
    decision_df.to_csv(tables / "external_bayes_decision_loss.csv", index=False)

    # Equal-cohort score inference.
    b_wide = None
    for role, t in task_gain_by_role.items():
        z = t.rename(columns={"brier_gain": f"{role}_brier", "logloss_gain": f"{role}_logloss"})
        b_wide = z if b_wide is None else b_wide.merge(z, on=["task_id", "repo_id"], validate="one_to_one")
    b_wide["equal_brier_gain"] = b_wide[[f"{r}_brier" for r in ROLES]].mean(axis=1)
    b_wide["equal_logloss_gain"] = b_wide[[f"{r}_logloss" for r in ROLES]].mean(axis=1)
    eo, ed = cluster_bootstrap_task_values(b_wide, ["equal_brier_gain", "equal_logloss_gain"], seed=SEED + 600)
    eq_rows = [
        {"metric": "expected_brier", **bootstrap_summary(eo[0], ed[:, 0])},
        {"metric": "expected_log_loss", **bootstrap_summary(eo[1], ed[:, 1])},
    ]
    pd.DataFrame(eq_rows).to_csv(tables / "external_bayes_equal_cohort_inference.csv", index=False)

    # Equal-cohort decision loss by cost.
    eq_dec_rows = []
    for cost in [1, 2, 3, 5, 10, 20]:
        w = None
        for role in ROLES:
            z = decision_task_by_role_cost[(role, cost)].rename(columns={"loss_gain": f"{role}_gain"})
            w = z if w is None else w.merge(z, on=["task_id", "repo_id"], validate="one_to_one")
        w["equal_gain"] = w[[f"{r}_gain" for r in ROLES]].mean(axis=1)
        oo, dd = cluster_bootstrap_task_values(w, ["equal_gain"], seed=SEED + 700 + cost)
        s = bootstrap_summary(oo[0], dd[:, 0])
        eq_dec_rows.append({"false_accept_cost": cost, **s})
    pd.DataFrame(eq_dec_rows).to_csv(tables / "external_bayes_equal_cohort_decision_inference.csv", index=False)

    # Figure 2: expected Brier before/after.
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for _, row in reviewer_df.iterrows():
        ax.plot([0, 1], [row.native_expected_brier, row.external_bayes_expected_brier], marker="o", linewidth=2)
        ax.text(1.035, row.external_bayes_expected_brier, f"{row.reviewer}  (-{row.brier_relative_reduction*100:.1f}%)", va="center", fontsize=9)
    ax.set_xticks([0, 1], ["Model-native evidence update", "Calibrate + external Bayes update"])
    ax.set_ylabel("Expected Brier score (lower is better)")
    ax.set_xlim(-0.15, 2.1)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Known-reliability evidence is safer to integrate outside the LLM")
    fig.tight_layout()
    fig.savefig(figures / "figB_external_bayes.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures / "figB_external_bayes.pdf", bbox_inches="tight")
    plt.close(fig)

    return reviewer_df, mechanism_df, decision_df


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    tables, figures, logs = out / "tables", out / "figures", out / "logs"
    for d in [tables, figures, logs]:
        d.mkdir(parents=True, exist_ok=True)

    mx = pd.read_csv(root / "analysis_ready/candidate_score_matrix.csv")
    pair = pd.read_csv(root / "analysis_ready/eval_task_pair_matrix.csv")
    reviewer_outputs = pd.read_csv(root / "analysis_ready/reviewer_outputs.csv.gz")

    fallback, cal_selection = compute_cal_selection(mx, tables)
    cascade, joint = compute_score_then_compare(mx, pair, reviewer_outputs, tables, figures, fallback)
    repeat = compute_repeatability_sensitivity(pair, reviewer_outputs, tables)
    bayes, mechanism, decisions = compute_external_bayes(mx, reviewer_outputs, tables, figures)

    summary = {
        "source_root": str(root),
        "fallback_selected_from_cal": fallback,
        "fallback_reviewer": NAMES[fallback],
        "eval_tasks": int(len(pair)),
        "reviewers": NAMES,
        "primary_constructive_findings": {
            "score_then_compare": cascade.to_dict(orient="records"),
            "score_then_compare_joint": joint.to_dict(orient="records"),
            "external_bayes": bayes.to_dict(orient="records"),
            "warning_clear_mechanism": mechanism.to_dict(orient="records"),
        },
        "method_notes": {
            "exact_tie_cascade": "The trigger uses exact score equality and no EVAL labels.",
            "external_bayes": "The update uses CAL-only calibration and the stated card reliability.",
            "repeatability_thresholds": "Reported as sensitivity analyses rather than the primary cascade.",
        },
    }
    (tables / "reliability_pairwise_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Simple artifact verification.
    required = [
        tables / "cal_reviewer_selection.csv",
        tables / "score_then_compare_cascade.csv",
        tables / "score_then_compare_joint_inference.csv",
        tables / "repeatability_trigger_sensitivity.csv",
        tables / "external_bayes_by_reviewer.csv",
        tables / "external_bayes_decision_loss.csv",
        tables / "warning_clear_and_update_mechanism.csv",
        figures / "figA_score_then_compare.png",
        figures / "figA_score_then_compare.pdf",
        figures / "figB_external_bayes.png",
        figures / "figB_external_bayes.pdf",
    ]
    checks = []
    for path in required:
        checks.append({"path": str(path.relative_to(out)), "exists": path.exists(), "bytes": path.stat().st_size if path.exists() else 0, "sha256": sha256(path) if path.exists() else None})
    verification = {"all_required_present": all(x["exists"] and x["bytes"] > 0 for x in checks), "checks": checks}
    (logs / "ANALYSIS_VERIFICATION.json").write_text(json.dumps(verification, indent=2) + "\n")
    if not verification["all_required_present"]:
        raise SystemExit("verification failed")
    print(json.dumps({"status": "PASS", "fallback": fallback, "required_artifacts": len(required)}, indent=2))


if __name__ == "__main__":
    main()
