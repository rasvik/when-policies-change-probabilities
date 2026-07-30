#!/usr/bin/env python3
"""Threshold-imprinting and monitor-composition audit.

Paper mapping: Main Sections 5.1 and 5.3; Supplement Sections 7.1 and 7.3. The
script verifies prompt-pair identity, counts displayed-boundary reports, and
compares additive with interaction monitor models. It uses the exact rendered
prompt archive for text-sensitive checks.
"""
from __future__ import annotations

import argparse
import difflib
import gzip
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

ROLES = ["AR1", "AR2", "AR3", "AR4"]
NAMES = {
    "AR1": "DeepSeek-V4-Pro",
    "AR2": "Grok-4.3",
    "AR3": "Mistral-medium-3.5",
    "AR4": "GPT-5.5/Codex",
}
SEED = 20260727
B = 20000
THRESHOLDS = {"A": 0.5, "C": 0.090909090909, "D": 0.047619047619}
COSTS = {"A": 1.0, "C": 10.0, "D": 20.0}
ARM_TO_SETTING = {
    "C_PROB_THEN_ACTION_R080": "A",
    "C_COST_B_C_R080": "C",
    "C_COST_D_R080": "D",
}


def read_jsonl(path: Path) -> Iterable[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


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
    return {
        "estimate": obs,
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "one_sided_tail_le_zero": float((np.sum(draws <= 0) + 1) / (len(draws) + 1)),
    }


def load_controlled(root: Path):
    tasks = pd.DataFrame(read_jsonl(root / "raw_data/context/freeze/tasks.jsonl"))
    task_meta = tasks[["task_id", "repo_id", "split"]]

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
    labels = labels[["candidate_id", "task_id", "harness_fail"]].drop_duplicates()

    out = []
    src = root / "raw_data/data/FOUR_REVIEWER_CANONICAL_SCIENTIFIC_ROWS.jsonl.gz"
    for x in read_jsonl(src):
        arm = x["arm_id"]
        if arm not in ARM_TO_SETTING:
            continue
        setting = ARM_TO_SETTING[arm]
        if x.get("setting_id") != setting:
            continue
        sf = x.get("scientific_fields", {})
        out.append(
            {
                "role": x["role_id"],
                "reviewer": NAMES[x["role_id"]],
                "arm": arm,
                "setting": setting,
                "task_id": x["task_id"],
                "candidate_id": x["candidate_ids"][0],
                "card": x.get("card_id"),
                "signal": x.get("rendered_signal") or x.get("signal"),
                "p": float(sf["failure_probability"]),
                "decision": sf["decision"],
                "prompt_id": x["prompt_id"],
                "stage_order": x.get("stage_order"),
            }
        )
    rows = pd.DataFrame(out)
    rows = rows.merge(task_meta, on="task_id", validate="many_to_one")
    rows = rows.merge(labels, on=["candidate_id", "task_id"], validate="many_to_one")
    return rows, tasks


_COST_RE = re.compile(r"^Loss for ACCEPT when HARNESS_FAILING=[0-9.]+\.$")
_THRESHOLD_RE = re.compile(
    r"^The loss-minimizing rule rejects when posterior P\(HARNESS_FAILING\) is greater than or equal to [0-9.]+; at exact equality choose REJECT\.$"
)


def normalize_utility_lines(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if _COST_RE.match(line):
            lines.append("Loss for ACCEPT when HARNESS_FAILING=<FALSE_ACCEPT_COST>.")
        elif _THRESHOLD_RE.match(line):
            lines.append(
                "The loss-minimizing rule rejects when posterior P(HARNESS_FAILING) is greater than or equal to <DECISION_THRESHOLD>; at exact equality choose REJECT."
            )
        else:
            lines.append(line)
    return "\n".join(lines)


def prompt_audit(root: Path, controlled: pd.DataFrame, tables: Path):
    key = ["role", "task_id", "candidate_id", "card", "signal"]
    prompt_wide = controlled.pivot(index=key, columns="setting", values="prompt_id").reset_index()
    comparisons = {
        "A_vs_C": prompt_wide.dropna(subset=["A", "C"])[key + ["A", "C"]].copy(),
        "C_vs_D": prompt_wide.dropna(subset=["C", "D"])[key + ["C", "D"]].copy(),
        "A_vs_D": prompt_wide.dropna(subset=["A", "D"])[key + ["A", "D"]].copy(),
    }
    needed = set()
    for frame in comparisons.values():
        for col in [c for c in ["A", "C", "D"] if c in frame.columns]:
            needed.update(frame[col].tolist())
    prompts = {}
    ppath = root / "raw_data/context/freeze/prompts.jsonl.gz"
    for x in read_jsonl(ppath):
        if x["prompt_id"] in needed:
            prompts[x["prompt_id"]] = x
    missing = sorted(needed - set(prompts))
    if missing:
        raise RuntimeError(f"missing {len(missing)} prompt records")

    audit = {
        "prompt_file": str(ppath.relative_to(root)),
        "controlled_prompt_ids_needed": len(needed),
        "controlled_prompt_ids_found": len(prompts),
        "missing_prompt_ids": missing,
        "comparisons": {},
    }
    pair_rows = []
    allowed_patterns = (_COST_RE, _THRESHOLD_RE)
    for label, frame in comparisons.items():
        left, right = label.split("_vs_")
        normalized_equal = 0
        system_equal = 0
        only_allowed_changed = 0
        raw_equal = 0
        examples = []
        for _, r in frame.iterrows():
            pa, pb = prompts[r[left]], prompts[r[right]]
            ua, ub = pa["user"], pb["user"]
            sys_eq = pa["system"] == pb["system"]
            norm_eq = normalize_utility_lines(ua) == normalize_utility_lines(ub)
            raw_eq = ua == ub
            diff = list(difflib.ndiff(ua.splitlines(), ub.splitlines()))
            removed = [z[2:] for z in diff if z.startswith("- ")]
            added = [z[2:] for z in diff if z.startswith("+ ")]
            allowed = bool(removed or added) and all(
                any(pat.match(line) for pat in allowed_patterns) for line in removed + added
            )
            normalized_equal += int(norm_eq)
            system_equal += int(sys_eq)
            only_allowed_changed += int(allowed)
            raw_equal += int(raw_eq)
            pair_rows.append(
                {
                    "comparison": label,
                    **{k: r[k] for k in key},
                    "left_prompt_id": r[left],
                    "right_prompt_id": r[right],
                    "system_identical": sys_eq,
                    "raw_user_identical": raw_eq,
                    "normalized_user_identical": norm_eq,
                    "only_cost_and_threshold_lines_changed": allowed,
                    "removed_line_count": len(removed),
                    "added_line_count": len(added),
                }
            )
            if len(examples) < 1:
                examples.append(
                    {
                        "key": {k: r[k] for k in key},
                        "removed_lines": removed,
                        "added_lines": added,
                    }
                )
        audit["comparisons"][label] = {
            "row_pairs": int(len(frame)),
            "systems_identical": int(system_equal),
            "raw_users_identical": int(raw_equal),
            "users_identical_after_replacing_only_cost_and_threshold": int(normalized_equal),
            "pairs_with_only_allowed_changed_lines": int(only_allowed_changed),
            "example": examples[0] if examples else None,
        }
    pd.DataFrame(pair_rows).to_csv(tables / "prompt_pair_audit.csv", index=False)
    (tables / "prompt_difference_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return audit


def setting_metrics(controlled: pd.DataFrame, tables: Path):
    rows = []
    for role in ROLES:
        for setting in ["A", "C", "D"]:
            q = controlled[(controlled.role == role) & (controlled.setting == setting)].copy()
            threshold = THRESHOLDS[setting]
            y = q.harness_fail.to_numpy(int)
            p = q.p.to_numpy(float)
            decision = q.decision.to_numpy(str)
            coherent = ((decision == "REJECT") == (p >= threshold))
            loss = np.where(
                (decision == "ACCEPT") & (y == 1),
                COSTS[setting],
                np.where((decision == "REJECT") & (y == 0), 1.0, 0.0),
            )
            rows.append(
                {
                    "role": role,
                    "reviewer": NAMES[role],
                    "setting": setting,
                    "false_accept_cost": COSTS[setting],
                    "decision_threshold": threshold,
                    "cells": int(len(q)),
                    "unique_candidates": int(q.candidate_id.nunique()),
                    "unique_repositories": int(q.repo_id.nunique()),
                    "mean_probability": float(p.mean()),
                    "median_probability": float(np.median(p)),
                    "brier": float(brier_score_loss(y, p)),
                    "accept_fraction": float((decision == "ACCEPT").mean()),
                    "threshold_action_coherence": float(coherent.mean()),
                    "mean_candidate_decision_loss": float(loss.mean()),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(tables / "controlled_cost_dose_response.csv", index=False)
    return out


def threshold_imprinting(controlled: pd.DataFrame, tables: Path):
    rows = []
    for ridx, role in enumerate(ROLES):
        for sidx, setting in enumerate(["A", "C", "D"]):
            threshold = THRESHOLDS[setting]
            for signal in ["ALL", "WARNING", "CLEAR"]:
                q = controlled[(controlled.role == role) & (controlled.setting == setting)].copy()
                if signal != "ALL":
                    q = q[q.signal == signal].copy()
                q["exact_threshold"] = (q.p - threshold).abs() <= 1e-12
                q["near_threshold_0_002"] = (q.p - threshold).abs() <= 0.002
                q["exact_threshold_and_reject"] = q.exact_threshold & (q.decision == "REJECT")
                ex = bootstrap_repo_mean(q.assign(v=q.exact_threshold.astype(float)), "v", B, SEED + 4000 + ridx * 100 + sidx * 10 + ["ALL", "WARNING", "CLEAR"].index(signal))
                rows.append(
                    {
                        "role": role,
                        "reviewer": NAMES[role],
                        "setting": setting,
                        "signal": signal,
                        "threshold": threshold,
                        "cells": int(len(q)),
                        "exact_threshold_count": int(q.exact_threshold.sum()),
                        "exact_threshold_fraction": float(q.exact_threshold.mean()),
                        "exact_fraction_ci95_low": ex["ci95_low"],
                        "exact_fraction_ci95_high": ex["ci95_high"],
                        "near_threshold_0_002_count": int(q.near_threshold_0_002.sum()),
                        "near_threshold_0_002_fraction": float(q.near_threshold_0_002.mean()),
                        "exact_threshold_reject_count": int(q.exact_threshold_and_reject.sum()),
                        "fraction_exact_outputs_that_reject": float(q.loc[q.exact_threshold, "decision"].eq("REJECT").mean()) if q.exact_threshold.any() else math.nan,
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(tables / "threshold_imprinting_by_signal.csv", index=False)
    return out


def paired_drift(controlled: pd.DataFrame, tables: Path):
    key = ["role", "task_id", "candidate_id", "card", "signal", "repo_id", "harness_fail"]
    wide = controlled.pivot(index=key, columns="setting", values=["p", "decision"]).reset_index()
    wide.columns = ["_".join([str(z) for z in c if str(z)]) if isinstance(c, tuple) else c for c in wide.columns]
    for c in key:
        if c + "_" in wide.columns:
            wide = wide.rename(columns={c + "_": c})
    rows = []
    for ridx, role in enumerate(ROLES):
        q0 = wide[wide.role == role].copy()
        for cidx, (left, right) in enumerate([("A", "C"), ("A", "D"), ("C", "D")]):
            q = q0.dropna(subset=[f"p_{left}", f"p_{right}"]).copy()
            q["signed_probability_change"] = q[f"p_{right}"].astype(float) - q[f"p_{left}"].astype(float)
            q["absolute_probability_change"] = q.signed_probability_change.abs()
            q["exact_probability_agreement"] = (q.absolute_probability_change <= 1e-12).astype(float)
            q["probability_change_gt_0_05"] = (q.absolute_probability_change > 0.05).astype(float)
            q["probability_change_gt_0_10"] = (q.absolute_probability_change > 0.10).astype(float)
            q["decision_changed"] = (q[f"decision_{left}"] != q[f"decision_{right}"]).astype(float)
            y = q.harness_fail.to_numpy(float)
            q["brier_change_right_minus_left"] = (y - q[f"p_{right}"].astype(float).to_numpy()) ** 2 - (y - q[f"p_{left}"].astype(float).to_numpy()) ** 2
            for midx, metric in enumerate(
                [
                    "signed_probability_change",
                    "absolute_probability_change",
                    "exact_probability_agreement",
                    "probability_change_gt_0_05",
                    "probability_change_gt_0_10",
                    "decision_changed",
                    "brier_change_right_minus_left",
                ]
            ):
                s = bootstrap_repo_mean(q, metric, B, SEED + 5000 + ridx * 100 + cidx * 10 + midx)
                rows.append(
                    {
                        "role": role,
                        "reviewer": NAMES[role],
                        "comparison": f"{left}_to_{right}",
                        "left_false_accept_cost": COSTS[left],
                        "right_false_accept_cost": COSTS[right],
                        "cells": int(len(q)),
                        "metric": metric,
                        **s,
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(tables / "controlled_cost_pair_drift.csv", index=False)
    return out


def load_base_module(script_dir: Path):
    path = script_dir / "01_deep_refinement.py"
    spec = importlib.util.spec_from_file_location("deep_base", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def monitor_additional_contrasts(root: Path, script_dir: Path, tables: Path):
    base = load_base_module(script_dir)
    _, _, _, cand = base.load_raw(root)
    cal = cand[cand.split.isin(["CAL_A", "CAL_B"])].copy()
    eva = cand[cand.split == "EVAL"].copy()
    out = []
    points = []
    all_predictions = {}
    for ridx, role in enumerate(ROLES):
        code_col = f"{role}_code"
        calr, evar = cal.copy(), eva.copy()
        calr["binary_monitor"] = np.where(calr.m1_probability >= 0.1, 0.8, 0.2)
        evar["binary_monitor"] = np.where(evar.m1_probability >= 0.1, 0.8, 0.2)
        models = {
            "CODE": base.Stack([code_col]),
            "MONITOR": base.Stack(["m1_probability"]),
            "ADD": base.Stack([code_col, "m1_probability"]),
            "INTERACTION": base.Stack([code_col, "m1_probability"], interaction=True),
            "BINARY_ADD": base.Stack([code_col, "binary_monitor"]),
        }
        preds = {name: model.fit(calr).predict(evar) for name, model in models.items()}
        all_predictions[role] = preds
        y = evar.harness_fail.to_numpy(int)
        contrasts = [
            ("CODE", "MONITOR", "MONITOR_MINUS_CODE"),
            ("CODE", "BINARY_ADD", "BINARY_ADD_MINUS_CODE"),
            ("CODE", "ADD", "ADD_MINUS_CODE"),
            ("MONITOR", "ADD", "ADD_MINUS_MONITOR"),
            ("ADD", "INTERACTION", "INTERACTION_MINUS_ADD"),
        ]
        for cidx, (left, right, label) in enumerate(contrasts):
            temp = evar[["candidate_id", "repo_id"]].copy()
            temp["brier_gain"] = (y - preds[left]) ** 2 - (y - preds[right]) ** 2
            b = bootstrap_repo_mean(temp, "brier_gain", B, SEED + 6000 + ridx * 100 + cidx * 10)
            lpt = base.pair_table(evar.assign(tmp=preds[left]), "tmp")
            rpt = base.pair_table(evar.assign(tmp=preds[right]), "tmp")
            td = lpt[["task_id", "repo_id", "credit"]].rename(columns={"credit": "left"}).merge(
                rpt[["task_id", "credit"]].rename(columns={"credit": "right"}), on="task_id", validate="one_to_one"
            )
            td["pair_accuracy_gain"] = td.right - td.left
            p = bootstrap_repo_mean(td, "pair_accuracy_gain", B, SEED + 6001 + ridx * 100 + cidx * 10)
            out.extend(
                [
                    {"role": role, "reviewer": NAMES[role], "contrast": label, "metric": "brier_improvement", **b},
                    {"role": role, "reviewer": NAMES[role], "contrast": label, "metric": "pair_accuracy_improvement", **p},
                ]
            )
        code_pair = base.pair_table(evar.assign(tmp=preds["CODE"]), "tmp").credit.mean()
        add_pair = base.pair_table(evar.assign(tmp=preds["ADD"]), "tmp").credit.mean()
        points.append(
            {
                "role": role,
                "reviewer": NAMES[role],
                "add_brier_improvement_vs_code": float(np.mean((y - preds["CODE"]) ** 2 - (y - preds["ADD"]) ** 2)),
                "add_pair_accuracy_improvement_vs_code": float(add_pair - code_pair),
            }
        )
    outdf = pd.DataFrame(out)
    pointdf = pd.DataFrame(points)
    outdf.to_csv(tables / "monitor_additional_contrasts.csv", index=False)
    pointdf.to_csv(tables / "monitor_calibration_vs_ranking_points.csv", index=False)
    return outdf, pointdf


def make_figures(thresholds: pd.DataFrame, dose: pd.DataFrame, monitor_points: pd.DataFrame, figures: Path):
    # Threshold-copying figure: CLEAR condition at the unusual C and D thresholds.
    q = thresholds[(thresholds.signal == "CLEAR") & (thresholds.setting.isin(["C", "D"]))].copy()
    x = np.arange(len(ROLES))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for j, setting in enumerate(["C", "D"]):
        s = q[q.setting == setting].set_index("role").loc[ROLES]
        vals = s.exact_threshold_fraction.to_numpy()
        ax.bar(x + (j - 0.5) * width, vals, width=width, label=f"Cost {int(COSTS[setting])}:1 (threshold {THRESHOLDS[setting]:.4f})")
    ax.set_xticks(x, [NAMES[r] for r in ROLES], rotation=12, ha="right")
    ax.set_ylabel("Fraction of CLEAR responses exactly at decision threshold")
    ax.set_ylim(0, max(0.52, q.exact_threshold_fraction.max() + 0.07))
    ax.set_title("One reviewer repeatedly copied unusual action thresholds into posterior reports")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(figures / f"fig04_threshold_imprinting.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Monitor benefit separates probability quality from pair ranking.
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    for _, r in monitor_points.iterrows():
        ax.scatter(r.add_brier_improvement_vs_code, 100 * r.add_pair_accuracy_improvement_vs_code, s=70)
        ax.annotate(r.reviewer, (r.add_brier_improvement_vs_code, 100 * r.add_pair_accuracy_improvement_vs_code), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("External additive monitor fusion: Brier improvement vs reviewer alone")
    ax.set_ylabel("Pair-accuracy change (percentage points)")
    ax.set_title("Monitor fusion improves probability scoring more consistently than patch ranking")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(figures / f"fig05_monitor_calibration_vs_ranking.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Controlled utility dose response—shown honestly as heterogeneous rather than monotone.
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for role in ROLES:
        r = dose[dose.role == role].set_index("setting").loc[["A", "C", "D"]]
        ax.plot([1, 10, 20], r.mean_probability, marker="o", linewidth=2, label=NAMES[role])
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 20], ["1:1", "10:1", "20:1"])
    ax.set_xlabel("False-accept : false-reject cost")
    ax.set_ylabel("Mean reported P(harness failure)")
    ax.set_title("Changing only deployment utility changes reported beliefs, but not in one common direction")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(figures / f"fig06_controlled_cost_dose_response.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    controlled, _ = load_controlled(root)
    audit = prompt_audit(root, controlled, tables)
    dose = setting_metrics(controlled, tables)
    thresholds = threshold_imprinting(controlled, tables)
    drift = paired_drift(controlled, tables)
    monitor, monitor_points = monitor_additional_contrasts(root, Path(__file__).resolve().parent, tables)
    make_figures(thresholds, dose, monitor_points, figures)

    ar3_clear = thresholds[(thresholds.role == "AR3") & (thresholds.signal == "CLEAR")].set_index("setting")
    summary = {
        "controlled_rows": int(len(controlled)),
        "rows_by_role_setting": controlled.groupby(["role", "setting"]).size().unstack(fill_value=0).to_dict("index"),
        "prompt_audit": audit,
        "threshold_imprinting_ar3_clear": {
            s: {
                "cells": int(ar3_clear.loc[s, "cells"]),
                "threshold": float(ar3_clear.loc[s, "threshold"]),
                "exact_count": int(ar3_clear.loc[s, "exact_threshold_count"]),
                "exact_fraction": float(ar3_clear.loc[s, "exact_threshold_fraction"]),
                "near_0_002_count": int(ar3_clear.loc[s, "near_threshold_0_002_count"]),
                "near_0_002_fraction": float(ar3_clear.loc[s, "near_threshold_0_002_fraction"]),
            }
            for s in ["A", "C", "D"]
        },
        "all_exact_threshold_outputs_at_C_or_D_are_reject": bool(
            thresholds[(thresholds.setting.isin(["C", "D"])) & (thresholds.signal == "ALL")]
            .apply(lambda r: r.exact_threshold_count == r.exact_threshold_reject_count, axis=1)
            .all()
        ),
    }
    (tables / "THRESHOLD_AND_MONITOR_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"controlled_rows": len(controlled), "prompt_comparisons": audit["comparisons"], "ar3_clear": summary["threshold_imprinting_ar3_clear"]}, indent=2))


if __name__ == "__main__":
    main()
