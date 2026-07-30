#!/usr/bin/env python3
"""Exact-threshold and modular-controller analyses.

Paper mapping: Main Sections 5.2--5.3 and Supplement Sections 6--7. This script
implements the exact-decimal same-rule intervention, direct policy-free
controller frontiers, and the nested CAL/EVAL refit sensitivity. EVAL labels
are never used to fit a calibration or fusion model.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import warnings
from decimal import Decimal
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROLES = ["AR1", "AR2", "AR3", "AR4"]
NAMES = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}
SHORT = {"AR1": "DeepSeek", "AR2": "Grok", "AR3": "Mistral", "AR4": "GPT/Codex"}
SEED = 20260727
N_BOOT = 20_000
N_NESTED = 1_000
EPS = 0.001
COSTS = [1, 2, 3, 5, 10, 20]
# Exact decimal strings printed in the joint prompts.
DISPLAYED_THRESHOLDS = {
    1: Decimal("0.500000000000"),
    2: Decimal("0.333333333333"),
    3: Decimal("0.250000000000"),
    5: Decimal("0.166666666667"),
    10: Decimal("0.090909090909"),
    20: Decimal("0.047619047619"),
}


def clip_p(x: np.ndarray | pd.Series) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=float), EPS, 1 - EPS)


def logit(x: np.ndarray | pd.Series) -> np.ndarray:
    q = clip_p(x)
    return np.log(q) - np.log1p(-q)


def invlogit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def read_jsonl_decimal(path: Path) -> Iterable[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line, parse_float=Decimal)


def repo_bootstrap_mean(df: pd.DataFrame, value_col: str, n_boot: int, seed: int) -> tuple[float, np.ndarray]:
    grouped = df.groupby("repo_id", sort=True)[value_col].agg(["sum", "count"])
    sums = grouped["sum"].to_numpy(float)
    counts = grouped["count"].to_numpy(float)
    obs = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    n = len(grouped)
    draws = np.empty(n_boot, dtype=float)
    for start in range(0, n_boot, 1000):
        k = min(1000, n_boot - start)
        idx = rng.integers(0, n, size=(k, n))
        draws[start : start + k] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return obs, draws


def summarize(obs: float, draws: np.ndarray) -> dict:
    return {
        "estimate": float(obs),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "one_sided_tail_le_zero": float((np.sum(draws <= 0) + 1) / (len(draws) + 1)),
    }


def load_exact_operational(data_root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    raw = data_root / "raw_data/data/FOUR_REVIEWER_CANONICAL_SCIENTIFIC_ROWS.jsonl.gz"
    for obj in read_jsonl_decimal(raw):
        if obj["arm_id"] not in {"O_ACTUAL_SETTING_A", "O_ACTUAL_SETTING_C"}:
            continue
        sf = obj["scientific_fields"]
        rows.append(
            {
                "role": obj["role_id"],
                "arm": obj["arm_id"],
                "candidate_id": obj["candidate_ids"][0],
                "task_id": obj["task_id"],
                "p_decimal": sf["failure_probability"],
                "p_string": format(sf["failure_probability"], "f"),
                "decision": sf["decision"],
                "signal": obj.get("rendered_signal"),
            }
        )
    labels = pd.read_csv(data_root / "analysis_ready/labels.csv")
    tasks = pd.read_csv(data_root / "analysis_ready/tasks.csv")[["task_id", "repo_id", "split"]]
    out = pd.DataFrame(rows).merge(
        labels[["candidate_id", "harness_fail"]], on="candidate_id", validate="many_to_one"
    ).merge(tasks, on="task_id", validate="many_to_one")
    out = out[out["split"] == "EVAL"].copy()
    if len(out) != 4 * 2 * 400:
        raise AssertionError(f"expected 3200 operational rows, found {len(out)}")
    return out


def _wide_exact(op: pd.DataFrame, role: str) -> pd.DataFrame:
    q = op[op.role == role].copy()
    wide = q.pivot(
        index=["candidate_id", "task_id", "repo_id", "harness_fail"],
        columns="arm",
        values=["p_decimal", "p_string", "decision", "signal"],
    ).reset_index()
    wide.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in wide.columns]
    rename = {
        "p_decimal_O_ACTUAL_SETTING_A": "p_A_decimal",
        "p_decimal_O_ACTUAL_SETTING_C": "p_C_decimal",
        "p_string_O_ACTUAL_SETTING_A": "p_A_string",
        "p_string_O_ACTUAL_SETTING_C": "p_C_string",
        "decision_O_ACTUAL_SETTING_A": "decision_A",
        "decision_O_ACTUAL_SETTING_C": "decision_C",
        "signal_O_ACTUAL_SETTING_A": "signal_A",
        "signal_O_ACTUAL_SETTING_C": "signal_C",
    }
    wide = wide.rename(columns=rename)
    if len(wide) != 400 or not (wide.signal_A == wide.signal_C).all():
        raise AssertionError(f"invalid matched operational panel for {role}")
    return wide


def candidate_loss(y: np.ndarray, action: np.ndarray, cost: float) -> np.ndarray:
    return np.where(
        (action == "ACCEPT") & (y == 1),
        float(cost),
        np.where((action == "REJECT") & (y == 0), 1.0, 0.0),
    )


def task_metrics(wide: pd.DataFrame, action: np.ndarray, cost: float) -> pd.DataFrame:
    cand = wide[["task_id", "repo_id"]].copy()
    cand["candidate_loss"] = candidate_loss(wide.harness_fail.to_numpy(int), action, cost)
    cand["accepted"] = (action == "ACCEPT").astype(int)
    out = cand.groupby(["task_id", "repo_id"], as_index=False).agg(
        task_loss=("candidate_loss", "sum"), accepted=("accepted", "sum"), candidates=("accepted", "size")
    )
    out["coverage"] = out.accepted / out.candidates
    return out


def exact_stage_swap(data_root: Path, out_dir: Path, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    op = load_exact_operational(data_root)
    threshold = DISPLAYED_THRESHOLDS[10]
    point_rows: list[dict] = []
    inference_rows: list[dict] = []
    task_rows: list[pd.DataFrame] = []
    role_pvalues: dict[str, dict[str, float]] = {}
    precision_rows: list[dict] = []

    for ridx, role in enumerate(ROLES):
        wide = _wide_exact(op, role)
        p_a = wide.p_A_decimal.tolist()
        p_c = wide.p_C_decimal.tolist()
        y = wide.harness_fail.to_numpy(int)
        actions = {
            "native_C": wide.decision_C.astype(str).to_numpy(),
            "threshold_p_C": np.asarray(["REJECT" if p >= threshold else "ACCEPT" for p in p_c]),
            "frozen_p_A": np.asarray(["REJECT" if p >= threshold else "ACCEPT" for p in p_a]),
            "reject_all": np.repeat("REJECT", len(wide)),
        }
        float_threshold = 1.0 / 11.0
        p_c_float = np.asarray([float(x) for x in p_c])
        decimal_action = actions["threshold_p_C"]
        float_action = np.where(p_c_float >= float_threshold, "REJECT", "ACCEPT")
        precision_rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "displayed_threshold": str(threshold),
                "binary_float_threshold": repr(float_threshold),
                "exact_boundary_reports_cost10": int(sum(x == threshold for x in p_c)),
                "actions_changed_by_exact_decimal_comparison": int(np.sum(decimal_action != float_action)),
                "native_rule_match_cost10": float(np.mean(decimal_action == wide.decision_C.astype(str).to_numpy())),
            }
        )

        tframes: dict[str, pd.DataFrame] = {}
        for system, action in actions.items():
            tm = task_metrics(wide, action, 10.0).rename(
                columns={"task_loss": f"{system}_loss", "coverage": f"{system}_coverage"}
            )
            tframes[system] = tm
            point_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "system": system,
                    "per_task_loss": float(tm[f"{system}_loss"].mean()),
                    "accept_fraction": float(np.mean(action == "ACCEPT")),
                    "false_accept_candidates": int(np.sum((action == "ACCEPT") & (y == 1))),
                    "true_accept_candidates": int(np.sum((action == "ACCEPT") & (y == 0))),
                }
            )
        merged = tframes["native_C"][["task_id", "repo_id", "native_C_loss", "native_C_coverage"]]
        for system in ["threshold_p_C", "frozen_p_A", "reject_all"]:
            merged = merged.merge(
                tframes[system][["task_id", f"{system}_loss", f"{system}_coverage"]],
                on="task_id",
                validate="one_to_one",
            )
        merged["role"] = role
        merged["probability_stage_contamination"] = merged.threshold_p_C_loss - merged.frozen_p_A_loss
        merged["action_stage_inconsistency"] = merged.native_C_loss - merged.threshold_p_C_loss
        merged["native_total_excess_vs_frozen"] = merged.native_C_loss - merged.frozen_p_A_loss
        merged["native_excess_vs_reject_all"] = merged.native_C_loss - merged.reject_all_loss
        merged["frozen_excess_vs_reject_all"] = merged.frozen_p_A_loss - merged.reject_all_loss
        task_rows.append(merged)

        role_pvalues[role] = {}
        for eidx, estimand in enumerate(
            [
                "probability_stage_contamination",
                "action_stage_inconsistency",
                "native_total_excess_vs_frozen",
                "native_excess_vs_reject_all",
                "frozen_excess_vs_reject_all",
            ]
        ):
            obs, draws = repo_bootstrap_mean(merged, estimand, n_boot, SEED + 5100 + ridx * 100 + eidx)
            stats = summarize(obs, draws)
            role_pvalues[role][estimand] = stats["one_sided_tail_le_zero"]
            inference_rows.append({"role": role, "reviewer": NAMES[role], "estimand": estimand, **stats})

    points = pd.DataFrame(point_rows)
    inference = pd.DataFrame(inference_rows)
    tasks = pd.concat(task_rows, ignore_index=True)
    iut_rows = []
    for estimand in ["probability_stage_contamination", "native_total_excess_vs_frozen", "native_excess_vs_reject_all"]:
        vals = {r: role_pvalues[r][estimand] for r in ROLES}
        iut_rows.append(
            {
                "estimand": estimand,
                "intersection_union_p": max(vals.values()),
                **{f"{r}_one_sided_p": vals[r] for r in ROLES},
            }
        )

    points.to_csv(out_dir / "stage_swap_points_exact.csv", index=False)
    inference.to_csv(out_dir / "stage_swap_inference_exact.csv", index=False)
    tasks.to_csv(out_dir / "stage_swap_task_values_exact.csv", index=False)
    pd.DataFrame(iut_rows).to_csv(out_dir / "stage_swap_intersection_union_exact.csv", index=False)
    pd.DataFrame(precision_rows).to_csv(out_dir / "threshold_precision_audit.csv", index=False)
    return points, inference, tasks


class Stack:
    def __init__(self, columns: list[str], interaction: bool = False):
        self.columns = columns
        self.interaction = interaction
        self.model: LogisticRegression | None = None

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        x = np.column_stack([logit(df[c].to_numpy(float)) for c in self.columns])
        if self.interaction and x.shape[1] == 2:
            x = np.column_stack([x, x[:, 0] * x[:, 1]])
        return x

    def fit(self, df: pd.DataFrame, sample_weight: np.ndarray | None = None) -> "Stack":
        # scikit-learn warns that C is ignored when penalty=None. This is
        # intentional: the paper uses an unregularized logit-linear model.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Setting penalty=None will ignore the C and l1_ratio parameters",
                category=UserWarning,
            )
            self.model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=10000)
            self.model.fit(self.matrix(df), df.harness_fail.to_numpy(int), sample_weight=sample_weight)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model not fitted")
        return self.model.predict_proba(self.matrix(df))[:, 1]


def make_model(role: str, name: str) -> Stack:
    code = f"{role}_failure_probability"
    if name == "CODE":
        return Stack([code])
    if name == "MONITOR":
        return Stack(["m1_failure_probability"])
    if name == "ADD":
        return Stack([code, "m1_failure_probability"])
    if name == "INTERACTION":
        return Stack([code, "m1_failure_probability"], interaction=True)
    if name == "BINARY_ADD":
        return Stack([code, "binary_monitor"])
    raise KeyError(name)


def _eval_task_frame(eva: pd.DataFrame, p: np.ndarray, cost: int) -> pd.DataFrame:
    threshold = 1.0 / (cost + 1.0)
    action = np.where(p >= threshold, "REJECT", "ACCEPT")
    cand = eva[["task_id", "repo_id", "harness_fail"]].copy()
    cand["accepted"] = (action == "ACCEPT").astype(int)
    cand["candidate_loss"] = candidate_loss(eva.harness_fail.to_numpy(int), action, float(cost))
    out = cand.groupby(["task_id", "repo_id"], as_index=False).agg(
        task_loss=("candidate_loss", "sum"), accepted=("accepted", "sum"), candidates=("accepted", "size")
    )
    out["coverage"] = out.accepted / out.candidates
    return out


def _bootstrap_frontier(tm: pd.DataFrame, n_boot: int, seed: int) -> dict:
    loss_obs, loss_draws = repo_bootstrap_mean(tm, "task_loss", n_boot, seed)
    cov_obs, cov_draws = repo_bootstrap_mean(tm, "coverage", n_boot, seed + 1)
    return {
        "loss_per_task": loss_obs,
        "loss_ci95_low": float(np.quantile(loss_draws, 0.025)),
        "loss_ci95_high": float(np.quantile(loss_draws, 0.975)),
        "candidate_acceptance": cov_obs,
        "acceptance_ci95_low": float(np.quantile(cov_draws, 0.025)),
        "acceptance_ci95_high": float(np.quantile(cov_draws, 0.975)),
        "reduction_vs_reject_all": 1.0 - loss_obs,
        "reduction_ci95_low": float(np.quantile(1.0 - loss_draws, 0.025)),
        "reduction_ci95_high": float(np.quantile(1.0 - loss_draws, 0.975)),
    }


def direct_modular_controller(data_root: Path, out_dir: Path, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mx = pd.read_csv(data_root / "analysis_ready/candidate_score_matrix.csv")
    cal = mx[mx.split.isin(["CAL_A", "CAL_B"])].copy()
    eva = mx[mx.split == "EVAL"].copy()
    cal["binary_monitor"] = np.where(cal.m1_failure_probability >= 0.1, 0.8, 0.2)
    eva["binary_monitor"] = np.where(eva.m1_failure_probability >= 0.1, 0.8, 0.2)

    model_names = ["CODE", "MONITOR", "BINARY_ADD", "ADD", "INTERACTION"]
    metric_rows: list[dict] = []
    frontier_rows: list[dict] = []
    contrast_rows: list[dict] = []
    predictions: dict[str, dict[str, np.ndarray]] = {}
    task_frames: dict[tuple[str, str, int], pd.DataFrame] = {}

    for ridx, role in enumerate(ROLES):
        predictions[role] = {}
        y = eva.harness_fail.to_numpy(int)
        for midx, model_name in enumerate(model_names):
            p = make_model(role, model_name).fit(cal).predict(eva)
            predictions[role][model_name] = p
            metric_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "model": model_name,
                    "brier": float(brier_score_loss(y, p)),
                    "log_loss": float(log_loss(y, clip_p(p))),
                    "auc": float(roc_auc_score(y, p)),
                    "eval_candidates": len(eva),
                }
            )
            for cidx, cost in enumerate(COSTS):
                tm = _eval_task_frame(eva, p, cost)
                task_frames[(role, model_name, cost)] = tm
                stats = _bootstrap_frontier(tm, n_boot, SEED + 7000 + ridx * 1000 + midx * 100 + cidx * 3)
                frontier_rows.append(
                    {
                        "role": role,
                        "reviewer": NAMES[role],
                        "model": model_name,
                        "false_accept_cost": cost,
                        "reject_threshold": 1.0 / (cost + 1.0),
                        **stats,
                        "conditional_on_fitted_cal_pipeline": True,
                    }
                )

        # Pairwise candidate-level Brier comparisons.
        for left, right, label in [
            ("CODE", "ADD", "ADD_MINUS_CODE"),
            ("MONITOR", "ADD", "ADD_MINUS_MONITOR"),
            ("BINARY_ADD", "ADD", "CONTINUOUS_ADD_MINUS_BINARY_ADD"),
            ("ADD", "INTERACTION", "INTERACTION_MINUS_ADD"),
        ]:
            diff = pd.DataFrame(
                {
                    "repo_id": eva.repo_id,
                    "brier_gain": (y - predictions[role][left]) ** 2 - (y - predictions[role][right]) ** 2,
                }
            )
            obs, draws = repo_bootstrap_mean(diff, "brier_gain", n_boot, SEED + 8000 + ridx * 100 + len(contrast_rows))
            contrast_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "contrast": label,
                    "metric": "brier",
                    **summarize(obs, draws),
                }
            )
        for cost in [1, 10]:
            for left, right, label in [
                ("CODE", "ADD", "ADD_MINUS_CODE"),
                ("MONITOR", "ADD", "ADD_MINUS_MONITOR"),
                ("BINARY_ADD", "ADD", "CONTINUOUS_ADD_MINUS_BINARY_ADD"),
            ]:
                l = task_frames[(role, left, cost)][["task_id", "repo_id", "task_loss"]].rename(columns={"task_loss": "left"})
                r = task_frames[(role, right, cost)][["task_id", "task_loss"]].rename(columns={"task_loss": "right"})
                d = l.merge(r, on="task_id", validate="one_to_one")
                d["loss_gain"] = d.left - d.right
                obs, draws = repo_bootstrap_mean(d, "loss_gain", n_boot, SEED + 9000 + ridx * 100 + cost * 5 + len(contrast_rows))
                contrast_rows.append(
                    {
                        "role": role,
                        "reviewer": NAMES[role],
                        "contrast": label,
                        "metric": f"cost{cost}_task_loss",
                        **summarize(obs, draws),
                    }
                )

    metrics = pd.DataFrame(metric_rows)
    frontier = pd.DataFrame(frontier_rows)
    contrasts = pd.DataFrame(contrast_rows)

    # Synchronized equal-cohort cost-1 ADD-CODE comparison.
    rng = np.random.default_rng(SEED + 10001)
    repo_ids = sorted(eva.repo_id.unique())
    repo_map: dict[tuple[str, str], dict[str, tuple[float, int]]] = {}
    for role in ROLES:
        for model in ["CODE", "ADD", "MONITOR", "BINARY_ADD"]:
            tm = task_frames[(role, model, 1)]
            repo_map[(role, model)] = {
                repo: (float(g.task_loss.sum()), int(len(g))) for repo, g in tm.groupby("repo_id")
            }
    draws = []
    for _ in range(n_boot):
        sampled = rng.choice(repo_ids, size=len(repo_ids), replace=True)
        role_gains = []
        for role in ROLES:
            code_sum = add_sum = n_tasks = 0
            for repo in sampled:
                cs, n = repo_map[(role, "CODE")][repo]
                ads, n2 = repo_map[(role, "ADD")][repo]
                if n != n2:
                    raise AssertionError("task count mismatch")
                code_sum += cs
                add_sum += ads
                n_tasks += n
            role_gains.append(code_sum / n_tasks - add_sum / n_tasks)
        draws.append(role_gains)
    arr = np.asarray(draws)
    obs_role = []
    for role in ROLES:
        c = task_frames[(role, "CODE", 1)].task_loss.mean()
        a = task_frames[(role, "ADD", 1)].task_loss.mean()
        obs_role.append(float(c - a))
    equal_obs = float(np.mean(obs_role))
    equal_draws = arr.mean(axis=1)
    equal_row = {
        "role": "EQUAL_COHORT",
        "reviewer": "Equal cohort",
        "contrast": "ADD_MINUS_CODE",
        "metric": "cost1_task_loss",
        **summarize(equal_obs, equal_draws),
        "fraction_all_four_positive": float(np.mean(np.all(arr > 0, axis=1))),
    }
    contrasts = pd.concat([contrasts, pd.DataFrame([equal_row])], ignore_index=True)

    metrics.to_csv(out_dir / "modular_component_metrics.csv", index=False)
    frontier.to_csv(out_dir / "modular_controller_frontier.csv", index=False)
    contrasts.to_csv(out_dir / "modular_controller_contrasts.csv", index=False)
    return metrics, frontier, contrasts


def _fast_weighted_logistic_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    weights: np.ndarray,
    x_eval: np.ndarray,
) -> np.ndarray:
    """Unpenalized weighted logistic MLE by Newton--Raphson.

    The nested sensitivity repeatedly refits one- and two-feature models. A
    small dedicated solver is orders of magnitude faster than constructing
    thousands of sklearn estimators and matches the unpenalized likelihood
    target used in the primary pipeline. A vanishing diagonal term is used
    only to stabilize linear solves under bootstrap separation.
    """
    xt = np.column_stack([np.ones(len(x_train)), np.asarray(x_train, dtype=float)])
    xe = np.column_stack([np.ones(len(x_eval)), np.asarray(x_eval, dtype=float)])
    y = np.asarray(y_train, dtype=float)
    w = np.asarray(weights, dtype=float)
    beta = np.zeros(xt.shape[1], dtype=float)
    eye = np.eye(xt.shape[1])
    eye[0, 0] = 0.0
    for _ in range(60):
        eta = np.clip(xt @ beta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        grad = xt.T @ (w * (y - p))
        curv = w * p * (1.0 - p)
        h = xt.T @ (curv[:, None] * xt) + 1e-10 * eye
        try:
            step = np.linalg.solve(h, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(h) @ grad
        # Damp only pathological bootstrap steps.
        scale = max(1.0, float(np.max(np.abs(step))) / 5.0)
        step = step / scale
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return 1.0 / (1.0 + np.exp(-np.clip(xe @ beta, -35.0, 35.0)))


def nested_refit_sensitivity(data_root: Path, out_dir: Path, n_nested: int) -> pd.DataFrame:
    """Nested repository bootstrap that refits CODE and ADD in each draw.

    CAL repositories are resampled and represented through observation
    multiplicities; EVAL repositories are then independently resampled. This
    sensitivity therefore includes both calibration-sample and held-out
    repository uncertainty. It supplements, rather than replaces, the primary
    fixed-pipeline EVAL bootstrap.
    """
    mx = pd.read_csv(data_root / "analysis_ready/candidate_score_matrix.csv")
    cal = mx[mx.split.isin(["CAL_A", "CAL_B"])].copy().reset_index(drop=True)
    eva = mx[mx.split == "EVAL"].copy().reset_index(drop=True)
    cal_repos = np.asarray(sorted(cal.repo_id.unique()), dtype=object)
    eva_repos = np.asarray(sorted(eva.repo_id.unique()), dtype=object)
    cal_repo_pos = {r: i for i, r in enumerate(cal_repos)}
    eva_repo_pos = {r: i for i, r in enumerate(eva_repos)}
    cal_row_repo = np.asarray([cal_repo_pos[r] for r in cal.repo_id], dtype=int)
    eva_row_repo = np.asarray([eva_repo_pos[r] for r in eva.repo_id], dtype=int)
    y_cal = cal.harness_fail.to_numpy(int)
    y_eval = eva.harness_fail.to_numpy(int)

    # Task-level lookup for cost-1 loss.
    eval_task_ids = eva.task_id.to_numpy()
    task_ids = pd.unique(eval_task_ids).tolist()
    task_rows = [np.flatnonzero(eval_task_ids == t) for t in task_ids]
    task_repo_pos = np.asarray([eva_repo_pos[eva.iloc[idxs[0]].repo_id] for idxs in task_rows], dtype=int)

    features: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for role in ROLES:
        zc_cal = logit(cal[f"{role}_failure_probability"].to_numpy(float))[:, None]
        zc_eval = logit(eva[f"{role}_failure_probability"].to_numpy(float))[:, None]
        zm_cal = logit(cal.m1_failure_probability.to_numpy(float))[:, None]
        zm_eval = logit(eva.m1_failure_probability.to_numpy(float))[:, None]
        features[(role, "CODE")] = (zc_cal, zc_eval)
        features[(role, "ADD")] = (
            np.column_stack([zc_cal[:, 0], zm_cal[:, 0]]),
            np.column_stack([zc_eval[:, 0], zm_eval[:, 0]]),
        )

    rng = np.random.default_rng(SEED + 12000)
    draw_values: dict[tuple[str, str], np.ndarray] = {
        (r, m): np.empty(n_nested, dtype=float)
        for r in ROLES
        for m in ["brier_gain", "cost1_loss_gain"]
    }

    for b in range(n_nested):
        cal_counts = np.bincount(
            rng.integers(0, len(cal_repos), size=len(cal_repos)), minlength=len(cal_repos)
        ).astype(float)
        eva_counts = np.bincount(
            rng.integers(0, len(eva_repos), size=len(eva_repos)), minlength=len(eva_repos)
        ).astype(float)
        cal_weights = cal_counts[cal_row_repo]
        eva_weights = eva_counts[eva_row_repo]
        for role in ROLES:
            xc, xce = features[(role, "CODE")]
            xa, xae = features[(role, "ADD")]
            p_code = _fast_weighted_logistic_predict(xc, y_cal, cal_weights, xce)
            p_add = _fast_weighted_logistic_predict(xa, y_cal, cal_weights, xae)
            per_candidate_gain = (y_eval - p_code) ** 2 - (y_eval - p_add) ** 2
            draw_values[(role, "brier_gain")][b] = float(
                np.sum(eva_weights * per_candidate_gain) / np.sum(eva_weights)
            )

            def weighted_task_loss(p: np.ndarray) -> float:
                action = np.where(p >= 0.5, "REJECT", "ACCEPT")
                c_loss = candidate_loss(y_eval, action, 1.0)
                losses = np.asarray([float(c_loss[idxs].sum()) for idxs in task_rows])
                w = eva_counts[task_repo_pos]
                return float(np.sum(w * losses) / np.sum(w))

            draw_values[(role, "cost1_loss_gain")][b] = weighted_task_loss(p_code) - weighted_task_loss(p_add)

    records: list[dict] = []
    for role in ROLES:
        for metric in ["brier_gain", "cost1_loss_gain"]:
            arr = draw_values[(role, metric)]
            records.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "metric": metric,
                    "nested_draws": n_nested,
                    "mean_draw": float(arr.mean()),
                    "ci95_low": float(np.quantile(arr, 0.025)),
                    "ci95_high": float(np.quantile(arr, 0.975)),
                    "fraction_positive": float(np.mean(arr > 0)),
                    "resamples_cal_repositories": True,
                    "refits_models_each_draw": True,
                    "resamples_eval_repositories": True,
                }
            )
    for metric in ["brier_gain", "cost1_loss_gain"]:
        mat = np.column_stack([draw_values[(r, metric)] for r in ROLES])
        eq = mat.mean(axis=1)
        records.append(
            {
                "role": "EQUAL_COHORT",
                "reviewer": "Equal cohort",
                "metric": metric,
                "nested_draws": n_nested,
                "mean_draw": float(eq.mean()),
                "ci95_low": float(np.quantile(eq, 0.025)),
                "ci95_high": float(np.quantile(eq, 0.975)),
                "fraction_positive": float(np.mean(eq > 0)),
                "fraction_all_four_positive": float(np.mean(np.all(mat > 0, axis=1))),
                "resamples_cal_repositories": True,
                "refits_models_each_draw": True,
                "resamples_eval_repositories": True,
            }
        )
    out = pd.DataFrame(records)
    out.to_csv(out_dir / "modular_nested_refit_bootstrap.csv", index=False)
    return out

def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Setting penalty=None will ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--bootstrap", type=int, default=N_BOOT)
    ap.add_argument("--nested", type=int, default=N_NESTED)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    points, inference, task_values = exact_stage_swap(args.data_root, args.out_dir, args.bootstrap)
    metrics, frontier, contrasts = direct_modular_controller(args.data_root, args.out_dir, args.bootstrap)
    nested = nested_refit_sensitivity(args.data_root, args.out_dir, args.nested)
    summary = {
        "version": "POLICY_MODULARITY_FINAL_ANALYSIS_V1",
        "exact_displayed_threshold_cost10": str(DISPLAYED_THRESHOLDS[10]),
        "stage_swap_points": points.to_dict("records"),
        "stage_swap_inference": inference[inference.estimand == "probability_stage_contamination"].to_dict("records"),
        "modular_cost10": frontier[(frontier.false_accept_cost == 10) & frontier.model.isin(["CODE", "ADD", "BINARY_ADD"])].to_dict("records"),
        "nested_bootstrap_draws": args.nested,
        "outputs": sorted(p.name for p in args.out_dir.iterdir()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
