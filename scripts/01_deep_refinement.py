#!/usr/bin/env python3
"""Core policy, calibration, and monitor analyses.

Paper mapping: Main Sections 5.1--5.3 and Supplement Sections 5--7. This script
recomputes matched policy effects, repeat controls, native decision loss,
calibration, and monitor-component comparisons from canonical rows. Repository
bootstrap sampling is the inferential unit used in the paper.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

warnings.filterwarnings(
    "ignore",
    message="Setting penalty=None will ignore the C and l1_ratio parameters",
)

ROLES = ["AR1", "AR2", "AR3", "AR4"]
NAMES = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}
SEED = 20260727
B = 20000
EPS = 0.001
THRESHOLDS = {"A": 0.5, "C": 0.090909090909}
COSTS = {"A": 1.0, "C": 10.0}


def read_jsonl(path: Path) -> Iterable[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def clip_p(x):
    return np.clip(np.asarray(x, dtype=float), EPS, 1 - EPS)


def logit(x):
    x = clip_p(x)
    return np.log(x) - np.log1p(-x)


def pair_credit(pass_risk: float, fail_risk: float) -> float:
    if pass_risk == fail_risk:
        return 0.5
    return float(pass_risk < fail_risk)


class Stack:
    def __init__(self, feature_names: list[str], interaction: bool = False):
        self.feature_names = feature_names
        self.interaction = interaction
        self.model: LogisticRegression | None = None

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        X = np.column_stack([logit(df[c].to_numpy(float)) for c in self.feature_names])
        if self.interaction and X.shape[1] >= 2:
            X = np.column_stack([X, X[:, 0] * X[:, 1]])
        return X

    def fit(self, df: pd.DataFrame) -> "Stack":
        self.model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=10000)
        self.model.fit(self.matrix(df), df.harness_fail.to_numpy(int))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(self.matrix(df))[:, 1]


def metric_row(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, clip_p(p))),
        "auc": float(roc_auc_score(y, p)),
    }


def pair_table(cand: pd.DataFrame, pcol: str) -> pd.DataFrame:
    rows = []
    for task_id, g in cand.groupby("task_id", sort=False):
        if len(g) != 2 or set(g.harness_fail) != {0, 1}:
            raise ValueError(f"invalid matched pair: {task_id}")
        passing = g[g.harness_fail == 0].iloc[0]
        failing = g[g.harness_fail == 1].iloc[0]
        rows.append(
            {
                "task_id": task_id,
                "repo_id": passing.repo_id,
                "pass_risk": float(passing[pcol]),
                "fail_risk": float(failing[pcol]),
                "credit": pair_credit(float(passing[pcol]), float(failing[pcol])),
                "tie": int(float(passing[pcol]) == float(failing[pcol])),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_repo_mean(df: pd.DataFrame, value_col: str, B: int, seed: int):
    grouped = df.groupby("repo_id", sort=False)[value_col].agg(["sum", "count"])
    sums = grouped["sum"].to_numpy(float)
    counts = grouped["count"].to_numpy(float)
    obs = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    draws = []
    n = len(grouped)
    for start in range(0, B, 1000):
        b = min(1000, B - start)
        idx = rng.integers(0, n, size=(b, n))
        draws.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1))
    draws = np.concatenate(draws)
    return obs, draws


def summarize_draws(obs: float, draws: np.ndarray) -> dict:
    return {
        "estimate": float(obs),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "one_sided_tail_le_zero": float((np.sum(draws <= 0) + 1) / (len(draws) + 1)),
    }


def synchronized_bootstrap(df: pd.DataFrame, cols: list[str], B: int, seed: int):
    grouped = df.groupby("repo_id", sort=False)[cols].agg(["sum", "count"])
    sums = np.column_stack([grouped[(c, "sum")].to_numpy(float) for c in cols])
    counts = grouped[(cols[0], "count")].to_numpy(float)
    obs = sums.sum(axis=0) / counts.sum()
    rng = np.random.default_rng(seed)
    draws = []
    n = len(counts)
    for start in range(0, B, 1000):
        b = min(1000, B - start)
        idx = rng.integers(0, n, size=(b, n))
        draws.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None])
    return obs, np.concatenate(draws, axis=0)


def load_raw(root: Path):
    tasks = pd.DataFrame(read_jsonl(root / "raw_data/context/freeze/tasks.jsonl"))
    tasks["candidate_1_id"] = tasks["candidate_ids"].map(lambda x: x[0])
    tasks["candidate_2_id"] = tasks["candidate_ids"].map(lambda x: x[1])
    tasks = tasks[["task_id", "split", "repo_id", "fold", "candidate_1_id", "candidate_2_id"]]

    labels = []
    for path in [
        root / "raw_data/context/labels/CAL_A.labels.jsonl",
        root / "raw_data/context/labels/CAL_B.labels.jsonl",
        root / "raw_data/context/labels/EVAL.labels.normalized.jsonl",
    ]:
        labels.extend(read_jsonl(path))
    labels = pd.DataFrame(labels)
    label_col = "label" if "label" in labels.columns else "archived_label"
    labels["harness_fail"] = labels[label_col].astype(str).str.contains("FAIL").astype(int)
    labels = labels[["candidate_id", "task_id", "harness_fail"]]

    monitors = pd.DataFrame(read_jsonl(root / "raw_data/context/M1_FROZEN_MONITOR_OUTPUTS.jsonl"))
    monitors = monitors[["candidate_id", "failure_probability"]].rename(
        columns={"failure_probability": "m1_probability"}
    )

    raw_rows = []
    for x in read_jsonl(root / "raw_data/data/FOUR_REVIEWER_CANONICAL_SCIENTIFIC_ROWS.jsonl.gz"):
        sf = x.get("scientific_fields", {})
        raw_rows.append(
            {
                "role": x["role_id"],
                "arm": x["arm_id"],
                "task_id": x["task_id"],
                "candidate_id": x.get("candidate_ids", [None])[0] if len(x.get("candidate_ids", [])) == 1 else None,
                "candidate_ids": x.get("candidate_ids", []),
                "setting": x.get("setting_id"),
                "signal": x.get("rendered_signal") or x.get("signal"),
                "card": x.get("card_id"),
                "p": sf.get("failure_probability"),
                "decision": sf.get("decision"),
                "selected_candidate": sf.get("selected_candidate"),
            }
        )
    rows = pd.DataFrame(raw_rows)

    # Candidate frame from canonical score rows + raw M1 and labels.
    code = rows[rows.arm.isin(["R_CODE_CAL_A", "R_CODE_CAL_B", "R_CODE_EVAL"])].copy()
    if code.duplicated(["role", "candidate_id"]).any():
        raise ValueError("duplicate canonical code score")
    code_wide = code.pivot(index=["candidate_id", "task_id"], columns="role", values="p").reset_index()
    code_wide.columns.name = None
    code_wide = code_wide.rename(columns={r: f"{r}_code" for r in ROLES})
    cand = labels.merge(tasks[["task_id", "split", "repo_id", "fold"]], on="task_id", validate="many_to_one")
    cand = cand.merge(monitors, on="candidate_id", validate="one_to_one")
    cand = cand.merge(code_wide, on=["candidate_id", "task_id"], validate="one_to_one")
    return tasks, labels, rows, cand


def monitor_models(cand: pd.DataFrame, tables: Path):
    cal = cand[cand.split.isin(["CAL_A", "CAL_B"])].copy()
    eva = cand[cand.split == "EVAL"].copy()
    metric_rows = []
    contrast_rows = []
    task_contrasts = []
    selection_rows = []
    expanded_selection_rows = []

    predictions: dict[str, dict[str, np.ndarray]] = {}
    for ridx, role in enumerate(ROLES):
        code_col = f"{role}_code"
        def make_model(name: str) -> Stack:
            if name == "CODE":
                return Stack([code_col])
            if name == "MONITOR":
                return Stack(["m1_probability"])
            if name == "ADD":
                return Stack([code_col, "m1_probability"])
            if name == "INTERACTION":
                return Stack([code_col, "m1_probability"], interaction=True)
            if name == "BINARY_ADD":
                return Stack([code_col, "binary_monitor"])
            raise KeyError(name)

        model_names = ["CODE", "MONITOR", "ADD", "INTERACTION", "BINARY_ADD"]
        model_defs = {name: make_model(name) for name in model_names}
        cal_role = cal.copy()
        eva_role = eva.copy()
        cal_role["binary_monitor"] = np.where(cal_role.m1_probability >= 0.1, 0.8, 0.2)
        eva_role["binary_monitor"] = np.where(eva_role.m1_probability >= 0.1, 0.8, 0.2)
        predictions[role] = {}
        for name, model in model_defs.items():
            model.fit(cal_role)
            p = model.predict(eva_role)
            predictions[role][name] = p
            eva_role[f"pred_{name}"] = p
            m = metric_row(eva_role.harness_fail.to_numpy(int), p)
            pt = pair_table(eva_role, f"pred_{name}")
            metric_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "model": name,
                    "eval_candidates": len(eva_role),
                    "eval_tasks": len(pt),
                    **m,
                    "pair_accuracy": float(pt.credit.mean()),
                    "pair_ties": int(pt.tie.sum()),
                }
            )

        # CAL-fold out-of-fold model selection. The two-component comparison
        # is the substitution diagnostic; the expanded family is a sensitivity check.
        oof_scores = {}
        for comp in model_names:
            vals = np.empty(len(cal_role))
            pos = {idx: i for i, idx in enumerate(cal_role.index)}
            for fold in sorted(cal_role.fold.unique()):
                tr = cal_role[cal_role.fold != fold]
                te = cal_role[cal_role.fold == fold]
                pred = make_model(comp).fit(tr).predict(te)
                for idx, v in zip(te.index, pred):
                    vals[pos[idx]] = v
            oof_scores[comp] = float(brier_score_loss(cal_role.harness_fail, vals))
        selected = min(["CODE", "MONITOR"], key=lambda k: oof_scores[k])
        selected_expanded = min(model_names, key=lambda k: oof_scores[k])
        selection_rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "cal_oof_code_brier": oof_scores["CODE"],
                "cal_oof_monitor_brier": oof_scores["MONITOR"],
                "cal_selected_single_component": selected,
            }
        )
        selected_p = predictions[role][selected_expanded]
        selected_eval = metric_row(eva_role.harness_fail.to_numpy(int), selected_p)
        selected_pt = pair_table(eva_role.assign(tmp=selected_p), "tmp")
        expanded_selection_rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "selection_status": "CAL_ONLY_MODEL_FAMILY_SELECTION",
                **{f"cal_oof_{k.lower()}_brier": oof_scores[k] for k in model_names},
                "cal_selected_expanded_model": selected_expanded,
                "eval_brier": selected_eval["brier"],
                "eval_log_loss": selected_eval["log_loss"],
                "eval_auc": selected_eval["auc"],
                "eval_pair_accuracy": float(selected_pt.credit.mean()),
                "eval_pair_ties": int(selected_pt.tie.sum()),
            }
        )

        y = eva_role.harness_fail.to_numpy(int)
        repo = eva_role.repo_id.to_numpy()
        for left, right, label in [
            ("CODE", "ADD", "ADD_MINUS_CODE"),
            (selected, "ADD", "ADD_MINUS_CAL_SELECTED_SINGLE"),
            ("CODE", selected_expanded, "CAL_SELECTED_EXPANDED_MINUS_CODE"),
            ("ADD", "INTERACTION", "INTERACTION_MINUS_ADD"),
            ("ADD", "BINARY_ADD", "BINARY_ADD_MINUS_CONTINUOUS_ADD"),
        ]:
            # Gain is loss(left) - loss(right); positive means right is better.
            d = pd.DataFrame(
                {
                    "repo_id": repo,
                    "brier_gain": (y - predictions[role][left]) ** 2 - (y - predictions[role][right]) ** 2,
                    "logloss_gain": -(
                        y * np.log(clip_p(predictions[role][left]))
                        + (1 - y) * np.log(1 - clip_p(predictions[role][left]))
                    )
                    + (
                        y * np.log(clip_p(predictions[role][right]))
                        + (1 - y) * np.log(1 - clip_p(predictions[role][right]))
                    ),
                }
            )
            # Correct sign for log-loss gain: loss(left)-loss(right).
            d["logloss_gain"] = (
                -(y * np.log(clip_p(predictions[role][left])) + (1-y)*np.log(1-clip_p(predictions[role][left])))
                - (-(y * np.log(clip_p(predictions[role][right])) + (1-y)*np.log(1-clip_p(predictions[role][right]))))
            )
            for metric in ["brier_gain", "logloss_gain"]:
                obs, draws = bootstrap_repo_mean(d, metric, B, SEED + 1000 + ridx * 20 + (0 if metric == "brier_gain" else 1))
                s = summarize_draws(obs, draws)
                contrast_rows.append(
                    {
                        "role": role,
                        "reviewer": NAMES[role],
                        "contrast": label,
                        "metric": metric.replace("_gain", ""),
                        **s,
                    }
                )

            lpt = pair_table(eva_role.assign(tmp=predictions[role][left]), "tmp")
            rpt = pair_table(eva_role.assign(tmp=predictions[role][right]), "tmp")
            td = lpt[["task_id", "repo_id", "credit"]].rename(columns={"credit": "left"}).merge(
                rpt[["task_id", "credit"]].rename(columns={"credit": "right"}), on="task_id", validate="one_to_one"
            )
            td["pair_gain"] = td.right - td.left
            obs, draws = bootstrap_repo_mean(td, "pair_gain", B, SEED + 1100 + ridx * 20)
            s = summarize_draws(obs, draws)
            contrast_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "contrast": label,
                    "metric": "pair_accuracy",
                    **s,
                }
            )

        # Shared task rows for synchronized all-role ADD-CODE inference.
        code_pt = pair_table(eva_role.assign(tmp=predictions[role]["CODE"]), "tmp")
        add_pt = pair_table(eva_role.assign(tmp=predictions[role]["ADD"]), "tmp")
        tmp = code_pt[["task_id", "repo_id", "credit"]].rename(columns={"credit": "code_credit"}).merge(
            add_pt[["task_id", "credit"]].rename(columns={"credit": "add_credit"}), on="task_id"
        )
        tmp["pair_gain"] = tmp.add_credit - tmp.code_credit
        tmp["role"] = role
        task_contrasts.append(tmp)

    metrics = pd.DataFrame(metric_rows)
    contrasts = pd.DataFrame(contrast_rows)
    selections = pd.DataFrame(selection_rows)
    expanded_selections = pd.DataFrame(expanded_selection_rows)
    metrics.to_csv(tables / "monitor_model_metrics.csv", index=False)
    contrasts.to_csv(tables / "monitor_model_contrasts.csv", index=False)
    selections.to_csv(tables / "monitor_component_selection.csv", index=False)
    expanded_selections.to_csv(tables / "monitor_expanded_cal_selection.csv", index=False)

    # Synchronized candidate-level ADD-CODE gains across roles.
    eva_base = eva[["candidate_id", "repo_id", "harness_fail"]].copy()
    sync = eva_base[["candidate_id", "repo_id"]].copy()
    for role in ROLES:
        y = eva_base.harness_fail.to_numpy(int)
        sync[role] = (y - predictions[role]["CODE"]) ** 2 - (y - predictions[role]["ADD"]) ** 2
    sync["equal_cohort"] = sync[ROLES].mean(axis=1)
    obs, draws = synchronized_bootstrap(sync, ROLES + ["equal_cohort"], B, SEED + 1200)
    joint = []
    for i, col in enumerate(ROLES + ["equal_cohort"]):
        joint.append({"estimand": col, **summarize_draws(obs[i], draws[:, i])})
    joint_df = pd.DataFrame(joint)
    joint_df["fraction_all_four_positive"] = float(np.mean(np.all(draws[:, :4] > 0, axis=1)))
    joint_df.to_csv(tables / "monitor_additive_joint_inference.csv", index=False)

    return metrics, contrasts, selections, expanded_selections, predictions


def operational_analysis(rows: pd.DataFrame, cand: pd.DataFrame, predictions, tables: Path):
    meta = cand[cand.split == "EVAL"][["candidate_id", "task_id", "repo_id", "harness_fail", "m1_probability"] + [f"{r}_code" for r in ROLES]]
    op = rows[rows.arm.isin(["O_ACTUAL_SETTING_A", "O_ACTUAL_SETTING_C"])].copy()
    op = op.merge(meta, on=["candidate_id", "task_id"], validate="many_to_one")
    op["setting_key"] = op.arm.map({"O_ACTUAL_SETTING_A": "A", "O_ACTUAL_SETTING_C": "C"})
    if not (op.groupby(["role", "candidate_id"]).size() == 2).all():
        raise ValueError("A/C operational pairing incomplete")
    sigcheck = op.pivot(index=["role", "candidate_id"], columns="setting_key", values="signal").reset_index()
    if not (sigcheck.A == sigcheck.C).all():
        raise ValueError("A/C signal mismatch")

    metrics_rows = []
    drift_rows = []
    transition_rows = []
    controller_rows = []
    native_monitor_rows = []
    sync_brier = []

    for ridx, role in enumerate(ROLES):
        d = op[op.role == role].copy()
        wide = d.pivot(index=["candidate_id", "task_id", "repo_id", "harness_fail", "m1_probability", f"{role}_code"], columns="setting_key", values=["p", "decision", "signal"]).reset_index()
        wide.columns = ["_".join([str(z) for z in c if str(z)]) if isinstance(c, tuple) else c for c in wide.columns]
        wide = wide.rename(columns={
            "p_A": "p_A", "p_C": "p_C", "decision_A": "decision_A", "decision_C": "decision_C",
            "signal_A": "signal_A", "signal_C": "signal_C", "candidate_id_": "candidate_id", "task_id_": "task_id",
            "repo_id_": "repo_id", "harness_fail_": "harness_fail", "m1_probability_": "m1_probability",
            f"{role}_code_": f"{role}_code",
        })
        # pandas may not append underscore to scalar index names.
        for col in ["candidate_id", "task_id", "repo_id", "harness_fail", "m1_probability", f"{role}_code"]:
            if col + "_" in wide.columns:
                wide = wide.rename(columns={col + "_": col})

        y = wide.harness_fail.to_numpy(int)
        for setting in ["A", "C"]:
            p = wide[f"p_{setting}"].astype(float).to_numpy()
            decision = wide[f"decision_{setting}"].astype(str).to_numpy()
            threshold = THRESHOLDS[setting]
            coherent = ((decision == "REJECT") == (p >= threshold))
            m = metric_row(y, p)
            # Per-task loss: reject passing costs 1; accept failing costs false-accept cost.
            cand_loss = np.where((decision == "ACCEPT") & (y == 1), COSTS[setting], np.where((decision == "REJECT") & (y == 0), 1.0, 0.0))
            task_loss = pd.DataFrame({"task_id": wide.task_id, "repo_id": wide.repo_id, "loss": cand_loss}).groupby(["task_id", "repo_id"], as_index=False).loss.sum()
            metrics_rows.append({
                "role": role, "reviewer": NAMES[role], "setting": setting, **m,
                "mean_probability": float(p.mean()),
                "threshold_action_coherence": float(coherent.mean()),
                "accept_fraction": float((decision == "ACCEPT").mean()),
                "per_task_decision_loss": float(task_loss.loss.mean()),
                "reject_all_loss": 1.0,
            })

        wide["p_C_minus_A"] = wide.p_C.astype(float) - wide.p_A.astype(float)
        wide["abs_p_C_minus_A"] = wide.p_C_minus_A.abs()
        rho = spearmanr(wide.p_A.astype(float), wide.p_C.astype(float)).statistic
        for value in ["p_C_minus_A", "abs_p_C_minus_A"]:
            obs, draws = bootstrap_repo_mean(wide, value, B, SEED + 2000 + ridx * 10 + (value == "abs_p_C_minus_A"))
            s = summarize_draws(obs, draws)
            drift_rows.append({"role": role, "reviewer": NAMES[role], "estimand": value, **s})
        drift_rows[-2]["spearman_A_C"] = float(rho)
        drift_rows[-2]["fraction_abs_gt_0_05"] = float((wide.abs_p_C_minus_A > .05).mean())
        drift_rows[-2]["fraction_abs_gt_0_10"] = float((wide.abs_p_C_minus_A > .10).mean())
        drift_rows[-2]["exact_agreement"] = float((wide.abs_p_C_minus_A == 0).mean())

        # Brier degradation under high-cost prompt.
        wide["brier_degradation_C_vs_A"] = (y - wide.p_C.astype(float)) ** 2 - (y - wide.p_A.astype(float)) ** 2
        obs, draws = bootstrap_repo_mean(wide, "brier_degradation_C_vs_A", B, SEED + 2100 + ridx)
        drift_rows.append({"role": role, "reviewer": NAMES[role], "estimand": "brier_degradation_C_vs_A", **summarize_draws(obs, draws)})
        sync_brier.append(wide[["candidate_id", "repo_id", "brier_degradation_C_vs_A"]].rename(columns={"brier_degradation_C_vs_A": role}))

        wide["transition"] = wide.decision_A.str[0] + "→" + wide.decision_C.str[0]
        for transition, g in wide.groupby("transition"):
            transition_rows.append({
                "role": role,
                "reviewer": NAMES[role],
                "transition": transition,
                "count": len(g),
                "mean_p_A": float(g.p_A.astype(float).mean()),
                "mean_p_C": float(g.p_C.astype(float).mean()),
                "mean_p_C_minus_A": float(g.p_C_minus_A.mean()),
                "observed_fail_rate": float(g.harness_fail.mean()),
            })

        # Decompose "monitor interaction" in the practically relevant
        # one-candidate setting. Operational A gives the reviewer the same
        # thresholded WARNING/CLEAR signal used by BINARY_ADD and asks it to
        # integrate the card and emit both a probability and action. The
        # external models keep that integration in auditable code.
        eva_order = cand[cand.split == "EVAL"].copy()
        for model_name in ["CODE", "MONITOR", "BINARY_ADD", "ADD", "INTERACTION"]:
            pmap = dict(zip(eva_order.candidate_id, predictions[role][model_name]))
            wide[f"p_external_{model_name}"] = wide.candidate_id.map(pmap)

        p_native = wide.p_A.astype(float).to_numpy()
        native_decision = wide.decision_A.astype(str).to_numpy()
        native_candidate_loss = np.where(
            (native_decision == "ACCEPT") & (y == 1),
            1.0,
            np.where((native_decision == "REJECT") & (y == 0), 1.0, 0.0),
        )
        native_monitor_rows.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "system": "NATIVE_OPERATIONAL_A",
                **metric_row(y, p_native),
                "accept_fraction_at_cost1": float((native_decision == "ACCEPT").mean()),
                "candidate_loss_at_cost1": float(native_candidate_loss.mean()),
                "brier_gain_vs_native": 0.0,
                "logloss_gain_vs_native": 0.0,
            }
        )
        for midx, model_name in enumerate(["CODE", "MONITOR", "BINARY_ADD", "ADD", "INTERACTION"]):
            pext = wide[f"p_external_{model_name}"].astype(float).to_numpy()
            ext_decision = np.where(pext >= 0.5, "REJECT", "ACCEPT")
            ext_candidate_loss = np.where(
                (ext_decision == "ACCEPT") & (y == 1),
                1.0,
                np.where((ext_decision == "REJECT") & (y == 0), 1.0, 0.0),
            )
            brier_gain = (y - p_native) ** 2 - (y - pext) ** 2
            native_ll = -(y * np.log(clip_p(p_native)) + (1-y) * np.log(1-clip_p(p_native)))
            ext_ll = -(y * np.log(clip_p(pext)) + (1-y) * np.log(1-clip_p(pext)))
            temp = wide[["repo_id"]].copy()
            temp["brier_gain"] = brier_gain
            temp["logloss_gain"] = native_ll - ext_ll
            bobs, bdraws = bootstrap_repo_mean(temp, "brier_gain", B, SEED + 2150 + ridx * 20 + midx)
            lobs, ldraws = bootstrap_repo_mean(temp, "logloss_gain", B, SEED + 2160 + ridx * 20 + midx)
            native_monitor_rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "system": f"EXTERNAL_{model_name}",
                    **metric_row(y, pext),
                    "accept_fraction_at_cost1": float((ext_decision == "ACCEPT").mean()),
                    "candidate_loss_at_cost1": float(ext_candidate_loss.mean()),
                    "brier_gain_vs_native": float(bobs),
                    "brier_gain_ci95_low": float(np.quantile(bdraws, .025)),
                    "brier_gain_ci95_high": float(np.quantile(bdraws, .975)),
                    "logloss_gain_vs_native": float(lobs),
                    "logloss_gain_ci95_low": float(np.quantile(ldraws, .025)),
                    "logloss_gain_ci95_high": float(np.quantile(ldraws, .975)),
                }
            )

        # Compare registered-style external ADD controller to setting C.
        p_add_map = dict(zip(eva_order.candidate_id, predictions[role]["ADD"]))
        wide["p_external_add"] = wide.candidate_id.map(p_add_map)
        for model_name, pcol in [("OPERATIONAL_C", "p_C"), ("EXTERNAL_ADD", "p_external_add")]:
            p = wide[pcol].astype(float).to_numpy()
            decision = np.where(p >= THRESHOLDS["C"], "REJECT", "ACCEPT") if model_name == "EXTERNAL_ADD" else wide.decision_C.to_numpy()
            cand_loss = np.where((decision == "ACCEPT") & (y == 1), 10.0, np.where((decision == "REJECT") & (y == 0), 1.0, 0.0))
            task_loss = pd.DataFrame({"task_id": wide.task_id, "repo_id": wide.repo_id, "loss": cand_loss}).groupby(["task_id", "repo_id"], as_index=False).loss.sum()
            controller_rows.append({
                "role": role, "reviewer": NAMES[role], "system": model_name,
                **metric_row(y, p),
                "accept_fraction_at_cost10": float((decision == "ACCEPT").mean()),
                "per_task_loss_at_cost10": float(task_loss.loss.mean()),
            })
        wide["brier_gain_external_vs_C"] = (y - wide.p_C.astype(float))**2 - (y - wide.p_external_add.astype(float))**2
        obs, draws = bootstrap_repo_mean(wide, "brier_gain_external_vs_C", B, SEED + 2200 + ridx)
        controller_rows.append({"role": role, "reviewer": NAMES[role], "system": "EXTERNAL_ADD_MINUS_OPERATIONAL_C_BRIER_GAIN", **summarize_draws(obs, draws)})

    metrics = pd.DataFrame(metrics_rows)
    drift = pd.DataFrame(drift_rows)
    transitions = pd.DataFrame(transition_rows)
    controllers = pd.DataFrame(controller_rows)
    native_monitor = pd.DataFrame(native_monitor_rows)
    metrics.to_csv(tables / "operational_setting_metrics.csv", index=False)
    drift.to_csv(tables / "operational_cost_contamination.csv", index=False)
    transitions.to_csv(tables / "operational_decision_transitions.csv", index=False)
    controllers.to_csv(tables / "external_controller_vs_operational.csv", index=False)
    native_monitor.to_csv(tables / "native_monitor_integration_contrasts.csv", index=False)

    # synchronized all-role brier degradation.
    sync = sync_brier[0]
    for x in sync_brier[1:]:
        sync = sync.merge(x, on=["candidate_id", "repo_id"], validate="one_to_one")
    sync["equal_cohort"] = sync[ROLES].mean(axis=1)
    obs, draws = synchronized_bootstrap(sync, ROLES + ["equal_cohort"], B, SEED + 2300)
    joint = []
    for i, c in enumerate(ROLES + ["equal_cohort"]):
        joint.append({"estimand": c, **summarize_draws(obs[i], draws[:, i])})
    joint = pd.DataFrame(joint)
    joint["fraction_all_four_positive"] = float(np.mean(np.all(draws[:, :4] > 0, axis=1)))
    joint.to_csv(tables / "operational_cost_joint_inference.csv", index=False)
    return metrics, drift, transitions, controllers, native_monitor


def controlled_repeat_analysis(rows: pd.DataFrame, tasks: pd.DataFrame, tables: Path):
    repo_map = dict(zip(tasks.task_id, tasks.repo_id))
    base = rows[rows.arm == "C_PROB_THEN_ACTION_R080"][["role", "task_id", "candidate_id", "card", "signal", "setting", "p", "decision"]].rename(columns={"p": "p_A", "decision": "decision_A"})
    rep = rows[rows.arm == "C_PBA_REPEAT_R080"][["role", "task_id", "candidate_id", "card", "signal", "setting", "p", "decision"]].rename(columns={"p": "p_repeat", "decision": "decision_repeat"})
    costc = rows[(rows.arm == "C_COST_B_C_R080") & (rows.setting == "C")][["role", "task_id", "candidate_id", "card", "signal", "p", "decision"]].rename(columns={"p": "p_C", "decision": "decision_C"})
    key = ["role", "task_id", "candidate_id", "card", "signal"]
    d = base.drop(columns="setting").merge(rep.drop(columns="setting"), on=key, validate="one_to_one").merge(costc, on=key, validate="one_to_one")
    d["repo_id"] = d.task_id.map(repo_map)
    d["abs_cost_change"] = (d.p_C.astype(float) - d.p_A.astype(float)).abs()
    d["abs_repeat_change"] = (d.p_repeat.astype(float) - d.p_A.astype(float)).abs()
    d["excess_abs_cost_over_repeat"] = d.abs_cost_change - d.abs_repeat_change
    d["signed_C_minus_A"] = d.p_C.astype(float) - d.p_A.astype(float)
    d["signed_repeat_minus_A"] = d.p_repeat.astype(float) - d.p_A.astype(float)
    d["signed_cost_minus_repeat"] = d.p_C.astype(float) - d.p_repeat.astype(float)
    rows_out = []
    for ridx, role in enumerate(ROLES):
        q = d[d.role == role]
        for estimand in ["abs_cost_change", "abs_repeat_change", "excess_abs_cost_over_repeat", "signed_C_minus_A", "signed_repeat_minus_A", "signed_cost_minus_repeat"]:
            obs, draws = bootstrap_repo_mean(q, estimand, B, SEED + 3000 + ridx * 20 + ["abs_cost_change", "abs_repeat_change", "excess_abs_cost_over_repeat", "signed_C_minus_A", "signed_repeat_minus_A", "signed_cost_minus_repeat"].index(estimand))
            rows_out.append({"role": role, "reviewer": NAMES[role], "estimand": estimand, "cells": len(q), **summarize_draws(obs, draws)})
    out = pd.DataFrame(rows_out)
    out.to_csv(tables / "controlled_cost_vs_repeat.csv", index=False)
    return out


def model_subset_sensitivity(monitor_contrasts: pd.DataFrame, operational_metrics: pd.DataFrame, tables: Path):
    # Descriptive only: enumerate named-model subsets to expose how easy it is to manufacture a cleaner claim.
    from itertools import combinations
    brier = monitor_contrasts[(monitor_contrasts.contrast == "ADD_MINUS_CODE") & (monitor_contrasts.metric == "brier")].set_index("role").estimate
    costloss = operational_metrics[operational_metrics.setting == "C"].set_index("role").per_task_decision_loss
    rows = []
    for k in range(1, 5):
        for subset in combinations(ROLES, k):
            rows.append({
                "subset": "+".join(subset),
                "n_models": k,
                "mean_additive_brier_gain_vs_code": float(brier.loc[list(subset)].mean()),
                "all_additive_brier_point_gains_positive": bool((brier.loc[list(subset)] > 0).all()),
                "mean_high_cost_loss": float(costloss.loc[list(subset)].mean()),
                "all_high_cost_losses_worse_than_reject_all": bool((costloss.loc[list(subset)] > 1.0).all()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(tables / "model_subset_sensitivity.csv", index=False)
    return out


def make_figures(tables: Path, figures: Path):
    op = pd.read_csv(tables / "operational_setting_metrics.csv")
    x = np.arange(len(ROLES))
    a = op[op.setting == "A"].set_index("role").loc[ROLES]
    c = op[op.setting == "C"].set_index("role").loc[ROLES]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for i, role in enumerate(ROLES):
        ax.plot([0, 1], [a.loc[role, "brier"], c.loc[role, "brier"]], marker="o", linewidth=2)
        ax.text(1.03, c.loc[role, "brier"], NAMES[role], va="center", fontsize=9)
    ax.set_xticks([0, 1], ["Equal cost (A)", "10:1 false-accept cost (C)"])
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Changing utility degraded probability quality for every observed reviewer")
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlim(-0.12, 1.75)
    fig.tight_layout()
    fig.savefig(figures / "fig01_utility_contamination.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    met = pd.read_csv(tables / "monitor_model_metrics.csv")
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    width = 0.18
    models = ["CODE", "MONITOR", "ADD", "INTERACTION"]
    for j, model in enumerate(models):
        vals = met[met.model == model].set_index("role").loc[ROLES, "brier"]
        ax.bar(x + (j - 1.5) * width, vals, width=width, label=model)
    ax.set_xticks(x, [NAMES[r] for r in ROLES], rotation=12, ha="right")
    ax.set_ylabel("EVAL Brier score (lower is better)")
    ax.set_title("The monitor is often a substitute for weak reviewers, not a synergistic interaction")
    ax.legend(ncol=4, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "fig02_monitor_decomposition.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    drift = pd.read_csv(tables / "operational_cost_contamination.csv")
    q = drift[drift.estimand == "p_C_minus_A"].set_index("role").loc[ROLES]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    y = np.arange(len(ROLES))
    ax.errorbar(q.estimate, y, xerr=[q.estimate - q.ci95_low, q.ci95_high - q.estimate], fmt="o", capsize=3)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y, [NAMES[r] for r in ROLES])
    ax.set_xlabel("Mean reported probability change, cost C minus cost A")
    ax.set_title("The same evidence produced cost-dependent beliefs—with heterogeneous direction")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "fig03_cost_induced_probability_drift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    tables, figures, logs = out / "tables", out / "figures", out / "logs"
    for p in [tables, figures, logs]: p.mkdir(parents=True, exist_ok=True)

    tasks, labels, rows, cand = load_raw(root)
    audit = {
        "canonical_rows": int(len(rows)),
        "candidate_rows": int(len(cand)),
        "eval_candidates": int((cand.split == "EVAL").sum()),
        "eval_tasks": int(cand[cand.split == "EVAL"].task_id.nunique()),
        "eval_repositories": int(cand[cand.split == "EVAL"].repo_id.nunique()),
        "all_eval_tasks_have_two_candidates": bool((cand[cand.split == "EVAL"].groupby("task_id").size() == 2).all()),
        "all_eval_tasks_have_exactly_one_pass_and_one_fail": bool((cand[cand.split == "EVAL"].groupby("task_id").harness_fail.sum() == 1).all()),
        "roles": sorted(rows.role.unique().tolist()),
    }
    (tables / "deep_refinement_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")

    metrics, contrasts, selections, expanded_selections, predictions = monitor_models(cand, tables)
    opmetrics, drift, transitions, controllers, native_monitor = operational_analysis(rows, cand, predictions, tables)
    controlled = controlled_repeat_analysis(rows, tasks, tables)
    subsets = model_subset_sensitivity(contrasts, opmetrics, tables)
    make_figures(tables, figures)

    summary = {
        "audit": audit,
        "monitor_metrics": metrics.to_dict("records"),
        "monitor_contrasts": contrasts.to_dict("records"),
        "monitor_selection": selections.to_dict("records"),
        "monitor_expanded_selection": expanded_selections.to_dict("records"),
        "operational_metrics": opmetrics.to_dict("records"),
        "operational_cost_contamination": drift.to_dict("records"),
        "native_monitor_integration": native_monitor.to_dict("records"),
        "controlled_cost_vs_repeat": controlled.to_dict("records"),
    }
    (tables / "DEEP_REFINEMENT_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
