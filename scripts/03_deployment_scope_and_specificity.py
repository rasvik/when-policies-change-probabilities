#!/usr/bin/env python3
"""Deployment-scope and specificity checks.

Paper mapping: Main Sections 5.3, 6, and 7; Supplement Section 9. The script
computes operating-scope diagnostics, binary-monitor performance, and checks
that claims are restricted to the paired harness benchmark rather than natural
pull-request prevalence.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROLES = ["AR1", "AR2", "AR3", "AR4"]
NAMES = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}
THRESHOLDS = {"A": 0.5, "C": 0.090909090909, "D": 0.047619047619}
SEED = 20260727
B = 20000


def read_jsonl(path: Path) -> Iterable[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def bootstrap_repo_mean(df: pd.DataFrame, col: str, seed: int):
    g = df.groupby("repo_id", sort=False)[col].agg(["sum", "count"])
    sums = g["sum"].to_numpy(float)
    counts = g["count"].to_numpy(float)
    obs = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    n = len(g)
    draws = []
    for start in range(0, B, 1000):
        b = min(1000, B - start)
        idx = rng.integers(0, n, size=(b, n))
        draws.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1))
    draws = np.concatenate(draws)
    return obs, float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def load_metadata(root: Path):
    tasks = pd.DataFrame(read_jsonl(root / "raw_data/context/freeze/tasks.jsonl"))
    task_meta = tasks[["task_id", "repo_id", "split"]]
    labels = []
    for fn in ["CAL_A.labels.jsonl", "CAL_B.labels.jsonl", "EVAL.labels.normalized.jsonl"]:
        labels.extend(read_jsonl(root / "raw_data/context/labels" / fn))
    labels = pd.DataFrame(labels)
    label_col = "label" if "label" in labels.columns else "archived_label"
    labels["harness_fail"] = labels[label_col].astype(str).str.contains("FAIL").astype(int)
    labels = labels[["candidate_id", "task_id", "harness_fail"]].drop_duplicates()
    return task_meta, labels


def load_rows(root: Path):
    controlled_map = {
        "C_PROB_THEN_ACTION_R080": "A",
        "C_COST_B_C_R080": "C",
        "C_COST_D_R080": "D",
    }
    op_map = {"O_ACTUAL_SETTING_A": "A", "O_ACTUAL_SETTING_C": "C"}
    ctrl, op = [], []
    for x in read_jsonl(root / "raw_data/data/FOUR_REVIEWER_CANONICAL_SCIENTIFIC_ROWS.jsonl.gz"):
        sf = x.get("scientific_fields", {})
        if x["arm_id"] in controlled_map and x.get("setting_id") == controlled_map[x["arm_id"]]:
            ctrl.append({
                "role": x["role_id"], "task_id": x["task_id"], "candidate_id": x["candidate_ids"][0],
                "card": x.get("card_id"), "signal": x.get("rendered_signal") or x.get("signal"),
                "setting": controlled_map[x["arm_id"]], "p": float(sf["failure_probability"]),
                "decision": sf["decision"], "prompt_id": x.get("prompt_id"),
            })
        if x["arm_id"] in op_map and x.get("setting_id") == op_map[x["arm_id"]]:
            op.append({
                "role": x["role_id"], "task_id": x["task_id"], "candidate_id": x["candidate_ids"][0],
                "card": x.get("card_id"), "signal": x.get("rendered_signal") or x.get("signal"),
                "setting": op_map[x["arm_id"]], "p": float(sf["failure_probability"]),
                "decision": sf["decision"], "prompt_id": x.get("prompt_id"),
            })
    return pd.DataFrame(ctrl), pd.DataFrame(op)


def threshold_specificity(controlled: pd.DataFrame, task_meta: pd.DataFrame, tables: Path):
    controlled = controlled.merge(task_meta[["task_id", "repo_id"]], on="task_id", validate="many_to_one")
    key = ["role", "task_id", "candidate_id", "card", "signal", "repo_id"]
    wide = controlled.pivot(index=key, columns="setting", values="p").reset_index()
    rows = []
    comparisons = [("A", "C"), ("C", "D")]
    for ridx, role in enumerate(ROLES):
        for cidx, (off_setting, on_setting) in enumerate(comparisons):
            target = THRESHOLDS[on_setting]
            for sidx, signal in enumerate(["ALL", "WARNING", "CLEAR"]):
                q = wide[wide.role == role].dropna(subset=[off_setting, on_setting]).copy()
                if signal != "ALL":
                    q = q[q.signal == signal].copy()
                q["off_exact"] = np.isclose(q[off_setting].astype(float), target, rtol=0, atol=1e-12)
                q["on_exact"] = np.isclose(q[on_setting].astype(float), target, rtol=0, atol=1e-12)
                q["paired_gain"] = q.on_exact.astype(float) - q.off_exact.astype(float)
                gain, lo, hi = bootstrap_repo_mean(q, "paired_gain", SEED + 7000 + ridx*100 + cidx*10 + sidx)
                on_only = int((q.on_exact & ~q.off_exact).sum())
                off_only = int((q.off_exact & ~q.on_exact).sum())
                discordant = on_only + off_only
                pval = float(binomtest(on_only, discordant, .5, alternative="two-sided").pvalue) if discordant else 1.0
                rows.append({
                    "role": role,
                    "reviewer": NAMES[role],
                    "signal": signal,
                    "off_prompt_setting": off_setting,
                    "on_prompt_setting": on_setting,
                    "target_numeric_threshold": target,
                    "cells": int(len(q)),
                    "off_prompt_exact_count": int(q.off_exact.sum()),
                    "on_prompt_exact_count": int(q.on_exact.sum()),
                    "paired_fraction_gain": gain,
                    "paired_fraction_gain_ci95_low": lo,
                    "paired_fraction_gain_ci95_high": hi,
                    "on_only_discordant": on_only,
                    "off_only_discordant": off_only,
                    "paired_exact_binomial_p_descriptive": pval,
                    "analysis_status": "MECHANISM_DIAGNOSTIC",
                })
    out = pd.DataFrame(rows)
    out.to_csv(tables / "threshold_specificity_paired.csv", index=False)
    return out


def operational_pairing_audit(op: pd.DataFrame, root: Path, tables: Path):
    key = ["role", "task_id", "candidate_id"]
    wide = op.pivot(index=key, columns="setting", values=["card", "signal", "prompt_id"]).reset_index()
    wide.columns = ["_".join([str(z) for z in c if str(z)]) if isinstance(c, tuple) else c for c in wide.columns]
    for c in key:
        if c + "_" in wide.columns:
            wide = wide.rename(columns={c + "_": c})
    complete = wide.dropna(subset=["card_A", "card_C", "signal_A", "signal_C", "prompt_id_A", "prompt_id_C"]).copy()
    prompt_ids = set(complete.prompt_id_A) | set(complete.prompt_id_C)
    found = set()
    for x in read_jsonl(root / "raw_data/context/freeze/prompts.jsonl.gz"):
        if x["prompt_id"] in prompt_ids:
            found.add(x["prompt_id"])
    summary = {
        "operational_rows": int(len(op)),
        "paired_candidate_role_units": int(len(complete)),
        "expected_paired_candidate_role_units": 1600,
        "same_card_in_A_and_C": int((complete.card_A == complete.card_C).sum()),
        "same_rendered_signal_in_A_and_C": int((complete.signal_A == complete.signal_C).sum()),
        "unique_operational_prompt_ids": int(len(prompt_ids)),
        "operational_prompt_ids_present_in_frozen_prompts_jsonl": int(len(found)),
        "prompt_byte_audit_possible_from_handoff": bool(len(found) == len(prompt_ids)),
        "interpretation": (
            "Canonical metadata supports exact A/C pairing on reviewer, task, candidate, card, and rendered signal. "
            "The handoff freeze declares operational prompts as materialized after the frozen fit; their materialized bytes are not present in prompts.jsonl, "
            "so this package does not claim a byte-level operational prompt diff. The controlled A/C/D prompts are byte-audited separately."
        ),
    }
    (tables / "operational_pairing_and_prompt_availability.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def monitor_signal_diagnostic(root: Path, task_meta: pd.DataFrame, labels: pd.DataFrame, tables: Path):
    monitor = pd.DataFrame(read_jsonl(root / "raw_data/context/M1_FROZEN_MONITOR_OUTPUTS.jsonl"))
    monitor = monitor[["candidate_id", "failure_probability"]]
    d = labels.merge(task_meta, on="task_id", validate="many_to_one").merge(monitor, on="candidate_id", validate="one_to_one")
    rows = []
    for split in ["CAL_A", "CAL_B", "EVAL"]:
        q = d[d.split == split].copy()
        pred = q.failure_probability >= .1
        y = q.harness_fail.astype(bool)
        tp = int((pred & y).sum()); fn = int((~pred & y).sum())
        tn = int((~pred & ~y).sum()); fp = int((pred & ~y).sum())
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        rows.append({
            "split": split,
            "candidates": int(len(q)),
            "monitor_warning_threshold": .1,
            "true_positives": tp,
            "false_negatives": fn,
            "true_negatives": tn,
            "false_positives": fp,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "warning_fraction": float(pred.mean()),
            "jeffreys_display_sensitivity": (tp + .5)/(tp + fn + 1),
            "jeffreys_display_specificity": (tn + .5)/(tn + fp + 1),
        })
    out = pd.DataFrame(rows)
    out.to_csv(tables / "monitor_binary_signal_diagnostic.csv", index=False)
    return out


def pairwise_scope_audit(task_meta: pd.DataFrame, labels: pd.DataFrame, tables: Path):
    d = labels.merge(task_meta, on="task_id", validate="many_to_one")
    e = d[d.split == "EVAL"]
    by = e.groupby("task_id").agg(candidates=("candidate_id", "size"), failures=("harness_fail", "sum"), repo_id=("repo_id", "first"))
    summary = {
        "eval_tasks": int(len(by)),
        "eval_candidates": int(len(e)),
        "eval_repositories": int(by.repo_id.nunique()),
        "tasks_with_exactly_two_candidates": int((by.candidates == 2).sum()),
        "tasks_with_exactly_one_harness_fail_and_one_harness_pass": int(((by.candidates == 2) & (by.failures == 1)).sum()),
        "candidate_failure_prevalence": float(e.harness_fail.mean()),
        "pairwise_estimand": "P(score(harness-pass) < score(harness-fail) | same task, exactly one of two candidates passes archived harness), with ties worth 0.5",
        "does_not_identify": [
            "single-patch accept/reject utility at natural deployment prevalence",
            "performance when both candidates pass or both fail",
            "selection among more than two candidates",
            "semantic correctness beyond the archived harness",
        ],
    }
    (tables / "pairwise_scope_audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    tables = out / "tables"; tables.mkdir(parents=True, exist_ok=True)
    task_meta, labels = load_metadata(root)
    controlled, op = load_rows(root)
    specificity = threshold_specificity(controlled, task_meta, tables)
    operational = operational_pairing_audit(op, root, tables)
    monitor = monitor_signal_diagnostic(root, task_meta, labels, tables)
    scope = pairwise_scope_audit(task_meta, labels, tables)
    ar3 = specificity[(specificity.role == "AR3") & (specificity.signal == "CLEAR")]
    print(json.dumps({
        "operational_pairing": operational,
        "pairwise_scope": scope,
        "monitor_signal": monitor.to_dict("records"),
        "AR3_CLEAR_threshold_specificity": ar3.to_dict("records"),
    }, indent=2))


if __name__ == "__main__":
    main()
