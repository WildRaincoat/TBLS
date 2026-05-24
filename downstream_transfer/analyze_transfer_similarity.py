"""Correlate Exp6 zero-shot transferability with language similarities."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from statistics import mean, median
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from revision.analyze_exp3_centroid_centered import build_tbls_matrix, spearman
from revision.exp6_transfer.evaluate_zero_shot import TARGET_LANGUAGES
from revision.exp6_transfer.train_xlmr_task import LANGUAGES, SOURCE_ORDER


TASKS = ["massive", "ner", "pos", "xnli"]
TASK_FILE = {
    "massive": "massive_zero_shot_12x12.csv",
    "ner": "ner_zero_shot_12x12.csv",
    "pos": "pos_zero_shot_12x12.csv",
    "xnli": "xnli_zero_shot_12x12.csv",
}
TASK_METRIC = {
    "massive": "accuracy",
    "ner": "token_accuracy",
    "pos": "token_accuracy",
    "xnli": "accuracy",
}
LAYERED_METHODS = ["REP", "CentroidSim", "CenteredSim", "ANC"]


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(path: str, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def task_file(task: str, suffix: str) -> str:
    if suffix:
        return f"{task}_zero_shot_{suffix}.csv"
    return TASK_FILE[task]


def load_transfer(path: str, metric: str) -> Tuple[Dict[Tuple[str, str], float], Dict[str, str]]:
    out: Dict[Tuple[str, str], float] = {}
    target_names: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("target") and row.get("target_name"):
                target_names[row["target"]] = row["target_name"]
            if row.get("status", "ok") != "ok":
                continue
            if "value" in row:
                if row.get("metric") and row["metric"] != metric:
                    continue
                out[(row["source"], row["target"])] = float(row["value"])
            else:
                out[(row["source"], row["target"])] = float(row[metric])
    return out, target_names


def load_npz_matrix(path: str) -> Tuple[List[str], List[int], np.ndarray]:
    data = np.load(path, allow_pickle=True)
    languages = [str(x) for x in data["languages"].tolist()]
    layers = [int(x) for x in data["layers"].tolist()]
    sim = np.asarray(data["similarity"], dtype=np.float64)
    return languages, layers, sim


def matrix_row_values(
    matrix: np.ndarray,
    matrix_languages: Sequence[str],
    source_name: str,
    target_names: Sequence[str],
) -> List[float]:
    idx = {lang: i for i, lang in enumerate(matrix_languages)}
    return [float(matrix[idx[source_name], idx[t]]) for t in target_names]


def available_targets_for_similarity(
    transfer: Dict[Tuple[str, str], float],
    matrix_languages: Sequence[str],
    source_code: str,
    source_name: str,
    target_name_by_code: Dict[str, str],
) -> List[str]:
    matrix_set = set(matrix_languages)
    if source_name not in matrix_set:
        return []
    out = []
    for src, tgt in transfer:
        if src != source_code or tgt == source_code:
            continue
        target_name = target_name_by_code.get(tgt, TARGET_LANGUAGES.get(tgt, {}).get("name", ""))
        if target_name in matrix_set:
            out.append(tgt)
    return sorted(set(out))


def finite_mean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return mean(vals) if vals else float("nan")


def finite_median(values: Sequence[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return median(vals) if vals else float("nan")


def format_float(value: float) -> str:
    if not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.4f}"


def load_similarity_bundle(args: argparse.Namespace) -> dict:
    with open(args.tbls_path, "r", encoding="utf-8") as f:
        tbls_raw = json.load(f)
    tbls_langs = list(tbls_raw.get("target_languages") or [])
    half = tbls_raw.get("half_similarity") or {}
    tbls_mat = np.eye(len(tbls_langs), dtype=np.float64)
    for i, src in enumerate(tbls_langs):
        for j, tgt in enumerate(tbls_langs):
            if i == j:
                continue
            tbls_mat[i, j] = float(half.get(src, {}).get(tgt, 0.0))

    rep_langs, rep_layers, rep_sim = load_npz_matrix(args.rep_path)
    centroid_langs, centroid_layers, centroid_sim = load_npz_matrix(args.centroid_path)
    centered_langs, centered_layers, centered_sim = load_npz_matrix(args.centered_path)
    anc_langs, anc_layers, anc_sim = load_npz_matrix(args.anc_path)

    return {
        "TBLS": {"languages": tbls_langs, "matrix": tbls_mat, "direction": "source_to_target"},
        "REP": {"languages": rep_langs, "layers": rep_layers, "matrix": rep_sim},
        "CentroidSim": {"languages": centroid_langs, "layers": centroid_layers, "matrix": centroid_sim},
        "CenteredSim": {"languages": centered_langs, "layers": centered_layers, "matrix": centered_sim},
        "ANC": {"languages": anc_langs, "layers": anc_layers, "matrix": anc_sim},
    }


def analyze(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    lang_names = {code: LANGUAGES[code]["name"] for code in SOURCE_ORDER}
    target_lang_names = {code: meta["name"] for code, meta in TARGET_LANGUAGES.items()}
    sims = load_similarity_bundle(args)

    by_source_rows: List[dict] = []
    by_layer_rows: List[dict] = []
    summary_rows: List[dict] = []
    transfer_rows: List[dict] = []

    for task in TASKS:
        transfer_path = os.path.join(args.transfer_dir, task_file(task, args.transfer_suffix))
        if not os.path.exists(transfer_path):
            print(f"[Skip] Missing transfer file for {task}: {transfer_path}")
            continue

        transfer, file_target_names = load_transfer(transfer_path, TASK_METRIC[task])
        target_names_for_task = dict(target_lang_names)
        target_names_for_task.update(file_target_names)
        for src in SOURCE_ORDER:
            targets_for_src = sorted(tgt for s, tgt in transfer if s == src)
            for tgt in targets_for_src:
                if (src, tgt) in transfer:
                    transfer_rows.append({
                        "task": task,
                        "source": src,
                        "source_name": lang_names[src],
                        "target": tgt,
                        "target_name": target_names_for_task.get(tgt, tgt),
                        "metric": TASK_METRIC[task],
                        "score": transfer[(src, tgt)],
                    })


        source_rhos: List[float] = []
        for src in SOURCE_ORDER:
            targets = available_targets_for_similarity(
                transfer,
                sims["TBLS"]["languages"],
                src,
                lang_names[src],
                target_names_for_task,
            )
            transfer_vec = [transfer[(src, t)] for t in targets]
            sim_vec = matrix_row_values(
                sims["TBLS"]["matrix"],
                sims["TBLS"]["languages"],
                lang_names[src],
                [target_names_for_task[t] for t in targets],
            )
            rho = spearman(transfer_vec, sim_vec)
            source_rhos.append(rho)
            by_source_rows.append({
                "task": task,
                "method": "TBLS",
                "source": src,
                "source_name": lang_names[src],
                "layer": "",
                "relative_depth": "",
                "spearman": rho,
                "num_targets": len(targets),
            })
        summary_rows.append({
            "task": task,
            "method": "TBLS",
            "selected_layer": "",
            "selected_relative_depth": "",
            "mean_spearman": finite_mean(source_rhos),
            "median_spearman": finite_median(source_rhos),
            "num_sources": len([x for x in source_rhos if math.isfinite(float(x))]),
            "selection": "single matrix",
        })



        for method in LAYERED_METHODS:
            bundle = sims[method]
            layer_summary: List[dict] = []
            full_source_layer_rows: List[dict] = []
            for layer_idx, layer in enumerate(bundle["layers"]):
                rhos: List[float] = []
                for src in SOURCE_ORDER:
                    targets = available_targets_for_similarity(
                        transfer,
                        bundle["languages"],
                        src,
                        lang_names[src],
                        target_names_for_task,
                    )
                    transfer_vec = [transfer[(src, t)] for t in targets]
                    sim_vec = matrix_row_values(
                        bundle["matrix"][layer_idx],
                        bundle["languages"],
                        lang_names[src],
                        [target_names_for_task[t] for t in targets],
                    )
                    rho = spearman(transfer_vec, sim_vec)
                    rhos.append(rho)
                    full_source_layer_rows.append({
                        "task": task,
                        "method": method,
                        "source": src,
                        "source_name": lang_names[src],
                        "layer": layer,
                        "relative_depth": layer / max(bundle["layers"]),
                        "spearman": rho,
                        "num_targets": len(targets),
                    })
                row = {
                    "task": task,
                    "method": method,
                    "layer": layer,
                    "relative_depth": layer / max(bundle["layers"]),
                    "mean_spearman": finite_mean(rhos),
                    "median_spearman": finite_median(rhos),
                    "num_sources": len([x for x in rhos if math.isfinite(float(x))]),
                }
                layer_summary.append(row)
                by_layer_rows.append(row)
            by_layer_rows.extend([])
            selected = max(layer_summary, key=lambda r: (-1e9 if not math.isfinite(r["mean_spearman"]) else r["mean_spearman"]))
            by_source_rows.extend(
                dict(r, selected_for_summary=(int(r["layer"]) == int(selected["layer"])))
                for r in full_source_layer_rows
                if int(r["layer"]) == int(selected["layer"])
            )
            summary_rows.append({
                "task": task,
                "method": method,
                "selected_layer": selected["layer"],
                "selected_relative_depth": selected["relative_depth"],
                "mean_spearman": selected["mean_spearman"],
                "median_spearman": selected["median_spearman"],
                "num_sources": selected["num_sources"],
                "selection": "best mean source-wise Spearman over XLM-R layers",
            })


            for r in full_source_layer_rows:
                rr = dict(r)
                rr["selected_for_summary"] = int(r["layer"]) == int(selected["layer"])
                by_layer_rows.append(rr)

    write_csv(
        os.path.join(args.out_dir, "zero_shot_transfer_scores.csv"),
        transfer_rows,
        ["task", "source", "source_name", "target", "target_name", "metric", "score"],
    )
    write_csv(
        os.path.join(args.out_dir, "correlations_by_source_selected_layers.csv"),
        by_source_rows,
        ["task", "method", "source", "source_name", "layer", "relative_depth", "spearman", "num_targets", "selected_for_summary"],
    )
    write_csv(
        os.path.join(args.out_dir, "correlations_all_layers.csv"),
        by_layer_rows,
        [
            "task",
            "method",
            "source",
            "source_name",
            "layer",
            "relative_depth",
            "spearman",
            "num_targets",
            "selected_for_summary",
            "mean_spearman",
            "median_spearman",
            "num_sources",
        ],
    )
    write_csv(
        os.path.join(args.out_dir, "summary_by_task_method.csv"),
        summary_rows,
        [
            "task",
            "method",
            "selected_layer",
            "selected_relative_depth",
            "mean_spearman",
            "median_spearman",
            "num_sources",
            "selection",
        ],
    )
    write_json(
        os.path.join(args.out_dir, "summary_by_task_method.json"),
        {"rows": summary_rows},
    )

    lines = [
        "# Exp6 Transferability-Similarity Correlation",
        "",
        f"Source-wise Spearman correlation over available targets from `{args.transfer_suffix or '12x12'}` evaluation files. "
        "Layered similarities use the XLM-R layer with the highest mean source-wise Spearman for each task/method.",
        "",
        "| Task | Method | Layer | Rel. depth | Mean rho | Median rho |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['task']} | {row['method']} | {row['selected_layer']} | "
            f"{format_float(row['selected_relative_depth']) if row['selected_relative_depth'] != '' else ''} | "
            f"{format_float(row['mean_spearman'])} | {format_float(row['median_spearman'])} |"
        )
    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer-dir", default="revision/results/exp6_transferability")
    parser.add_argument("--out-dir", default="revision/results/exp6_transferability/correlation_analysis")
    parser.add_argument("--transfer-suffix", default="")
    parser.add_argument("--tbls-path", default="Models_LPD/XLM-L/flores45/language_similarity_xlmr.json")
    parser.add_argument("--rep-path", default="revision/results/exp6_transferability/xlmr_rep_similarity_12.npz")
    parser.add_argument("--centroid-path", default="revision/results/exp3_centroid_centered/xlmr/centroid_similarity.npz")
    parser.add_argument("--centered-path", default="revision/results/exp3_centroid_centered/xlmr/centered_similarity.npz")
    parser.add_argument("--anc-path", default="revision/results/exp4_anc/xlmr/anc_similarity.npz")
    return parser.parse_args()


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
