"""Analyze Exp4 ANC-Sim outputs against TBLS and Exp3 baselines."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from fractions import Fraction
from itertools import combinations
from statistics import mean
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from revision.exp3_centroid_centered.analyze_exp3_centroid_centered import (
    MODEL_LABEL,
    MODEL_ORDER,
    TBLS_FLORES_PATHS,
    build_tbls_matrix,
    grid_relative_depth_indices,
    read_json,
    spearman,
    upper_triangle_vector,
    write_csv,
    write_json,
)


METHOD_LABEL = {
    "TBLS": "TBLS",
    "anc": "ANC-Sim",
    "centroid": "CentroidSim",
    "centered": "CenteredSim",
}


def load_matrix_stack(path: str) -> Tuple[List[str], List[int], np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return (
        [str(x) for x in data["languages"].tolist()],
        [int(x) for x in data["layers"].tolist()],
        np.asarray(data["similarity"], dtype=np.float64),
    )


def load_exp4(result_root: str) -> dict:
    out = {}
    for model_key in MODEL_ORDER:
        model_dir = os.path.join(result_root, model_key)
        sim_path = os.path.join(model_dir, "anc_similarity.npz")
        meta_path = os.path.join(model_dir, "metadata.json")
        if not os.path.exists(sim_path):
            continue
        languages, layers, sim = load_matrix_stack(sim_path)
        meta = read_json(meta_path) if os.path.exists(meta_path) else {}
        out[model_key] = {
            "model_dir": model_dir,
            "metadata": meta,
            "languages": languages,
            "layers": layers,
            "anc": sim,
        }
    return out


def load_exp3(result_root: str) -> dict:
    out = {}
    for model_key in MODEL_ORDER:
        model_dir = os.path.join(result_root, model_key)
        centroid_path = os.path.join(model_dir, "centroid_similarity.npz")
        centered_path = os.path.join(model_dir, "centered_similarity.npz")
        if not (os.path.exists(centroid_path) and os.path.exists(centered_path)):
            continue
        languages, layers, centroid = load_matrix_stack(centroid_path)
        z_langs, z_layers, centered = load_matrix_stack(centered_path)
        if z_langs != languages or z_layers != layers:
            raise RuntimeError(f"Layer/language mismatch in Exp3 outputs for {model_key}")
        out[model_key] = {
            "languages": languages,
            "layers": layers,
            "centroid": centroid,
            "centered": centered,
        }
    return out


def load_tbls(repo_root: str) -> dict:
    out = {}
    for model_key in MODEL_ORDER:
        path = os.path.join(repo_root, TBLS_FLORES_PATHS[model_key])
        languages, matrix, escape_noise = build_tbls_matrix(read_json(path))
        out[model_key] = {
            "path": path,
            "languages": languages,
            "matrix": matrix,
            "escape_noise": escape_noise,
        }
    return out


def analyze_anc_tbls_alignment(exp4: dict, tbls: dict) -> Tuple[List[dict], List[dict]]:
    rows: List[dict] = []
    best_rows: List[dict] = []
    for model_key in MODEL_ORDER:
        if model_key not in exp4:
            continue
        exp = exp4[model_key]
        t = tbls[model_key]
        common = [lang for lang in exp["languages"] if lang in set(t["languages"])]
        tbls_vec = upper_triangle_vector(t["matrix"], t["languages"], common)
        best = None
        for layer_idx, layer in enumerate(exp["layers"]):
            vec = upper_triangle_vector(exp["anc"][layer_idx], exp["languages"], common)
            rho = spearman(vec, tbls_vec)
            row = {
                "model": model_key,
                "model_label": MODEL_LABEL[model_key],
                "method": "anc",
                "layer": layer,
                "relative_depth": layer / max(exp["layers"]),
                "spearman_rsa_to_tbls": rho,
                "num_languages": len(common),
                "num_pairs": len(tbls_vec),
            }
            rows.append(row)
            if best is None or (math.isfinite(rho) and rho > best["spearman_rsa_to_tbls"]):
                best = row
        if best is not None:
            best_rows.append(dict(best))
    return rows, best_rows


def method_stack(model_key: str, method: str, exp4: dict, exp3: dict, tbls: dict) -> dict:
    if method == "anc":
        return {
            "languages": exp4[model_key]["languages"],
            "layers": exp4[model_key]["layers"],
            "matrix": exp4[model_key]["anc"],
        }
    if method in {"centroid", "centered"}:
        return {
            "languages": exp3[model_key]["languages"],
            "layers": exp3[model_key]["layers"],
            "matrix": exp3[model_key][method],
        }
    if method == "TBLS":
        return {
            "languages": tbls[model_key]["languages"],
            "layers": [],
            "matrix": tbls[model_key]["matrix"],
        }
    raise ValueError(method)


def analyze_cross_model_consistency(exp4: dict, exp3: dict, tbls: dict) -> Tuple[List[dict], List[dict]]:
    pair_rows: List[dict] = []
    depth_rows: List[dict] = []
    best_rows: List[dict] = []
    methods = ["anc", "centroid", "centered"]
    for method in methods:
        available = [m for m in MODEL_ORDER if (m in exp4 if method == "anc" else m in exp3)]
        stack_data = {
            model_key: method_stack(model_key, method, exp4, exp3, tbls)
            for model_key in available
        }
        best = None
        for depth, idx_by_model in grid_relative_depth_indices(stack_data, available):
            rhos: List[float] = []
            layer_by_model = {model: stack_data[model]["layers"][idx] for model, idx in idx_by_model.items()}
            for a, b in combinations(available, 2):
                sa = stack_data[a]
                sb = stack_data[b]
                i = idx_by_model[a]
                j = idx_by_model[b]
                common = [lang for lang in sa["languages"] if lang in set(sb["languages"])]
                va = upper_triangle_vector(sa["matrix"][i], sa["languages"], common)
                vb = upper_triangle_vector(sb["matrix"][j], sb["languages"], common)
                rho = spearman(va, vb)
                rhos.append(rho)
                pair_rows.append({
                    "method": method,
                    "method_label": METHOD_LABEL[method],
                    "global_relative_depth": float(depth),
                    "model_a": a,
                    "model_b": b,
                    "model_a_label": MODEL_LABEL[a],
                    "model_b_label": MODEL_LABEL[b],
                    "layer_a": sa["layers"][i],
                    "layer_b": sb["layers"][j],
                    "spearman_rsa": rho,
                    "num_languages": len(common),
                    "num_pairs": len(va),
                })
            finite = [x for x in rhos if math.isfinite(x)]
            row = {
                "method": method,
                "method_label": METHOD_LABEL[method],
                "global_relative_depth": float(depth),
                "mean_pairwise_spearman_rsa": mean(finite) if finite else float("nan"),
                "min_pairwise_spearman_rsa": min(finite) if finite else float("nan"),
                "max_pairwise_spearman_rsa": max(finite) if finite else float("nan"),
                "num_model_pairs": len(finite),
                "layers_by_model": json.dumps(layer_by_model, sort_keys=True),
            }
            depth_rows.append(row)
            if best is None or (math.isfinite(row["mean_pairwise_spearman_rsa"]) and row["mean_pairwise_spearman_rsa"] > best["mean_pairwise_spearman_rsa"]):
                best = row
        if best is not None:
            best_rows.append(dict(best))

    tbls_rhos: List[float] = []
    for a, b in combinations(MODEL_ORDER, 2):
        ta = tbls[a]
        tb = tbls[b]
        common = [lang for lang in ta["languages"] if lang in set(tb["languages"])]
        va = upper_triangle_vector(ta["matrix"], ta["languages"], common)
        vb = upper_triangle_vector(tb["matrix"], tb["languages"], common)
        rho = spearman(va, vb)
        tbls_rhos.append(rho)
        pair_rows.append({
            "method": "TBLS",
            "method_label": METHOD_LABEL["TBLS"],
            "global_relative_depth": "",
            "model_a": a,
            "model_b": b,
            "model_a_label": MODEL_LABEL[a],
            "model_b_label": MODEL_LABEL[b],
            "layer_a": "",
            "layer_b": "",
            "spearman_rsa": rho,
            "num_languages": len(common),
            "num_pairs": len(va),
        })
    finite_tbls = [x for x in tbls_rhos if math.isfinite(x)]
    best_rows.append({
        "method": "TBLS",
        "method_label": METHOD_LABEL["TBLS"],
        "global_relative_depth": "",
        "mean_pairwise_spearman_rsa": mean(finite_tbls) if finite_tbls else float("nan"),
        "min_pairwise_spearman_rsa": min(finite_tbls) if finite_tbls else float("nan"),
        "max_pairwise_spearman_rsa": max(finite_tbls) if finite_tbls else float("nan"),
        "num_model_pairs": len(finite_tbls),
        "layers_by_model": "",
    })
    return pair_rows, depth_rows, best_rows


def summarize(best_tbls: List[dict], cross_best: List[dict]) -> dict:
    by_method: Dict[str, List[float]] = {}
    for row in cross_best:
        by_method.setdefault(row["method"], []).append(float(row["mean_pairwise_spearman_rsa"]))
    return {
        "anc_best_tbls_alignment_mean": mean([float(r["spearman_rsa_to_tbls"]) for r in best_tbls]) if best_tbls else float("nan"),
        "best_cross_model_consistency_mean_by_method": {
            method: mean(vals) if vals else float("nan")
            for method, vals in by_method.items()
        },
        "completed_models": sorted({row["model"] for row in best_tbls}),
    }


def write_markdown(path: str, summary: dict, best_tbls: List[dict], cross_best: List[dict]) -> None:
    by_model = {row["model"]: row for row in best_tbls}
    lines = [
        "# Exp4 ANC-Sim Analysis Summary",
        "",
        "ANC-Sim is Average Neuron-Wise Correlation on FLORES sentence-level pooled representations.",
        "",
        "## Best ANC Alignment To TBLS",
        "",
        "| Model | Best rho | Layer | Relative depth |",
        "|---|---:|---:|---:|",
    ]
    for model in MODEL_ORDER:
        row = by_model.get(model)
        if row is None:
            lines.append(f"| {MODEL_LABEL[model]} | pending | pending | pending |")
        else:
            lines.append(
                f"| {MODEL_LABEL[model]} | {float(row['spearman_rsa_to_tbls']):.3f} | "
                f"{row['layer']} | {float(row['relative_depth']):.3f} |"
            )
    lines.extend([
        "",
        f"Mean best ANC-TBLS RSA over completed models: {summary['anc_best_tbls_alignment_mean']:.3f}",
        "",
        "## Cross-Model Consistency",
        "",
        "Best global common-depth cross-model RSA. For representation baselines, all five models use the same relative depth before pairwise RSA is averaged:",
        "",
    ])
    for method in ["TBLS", "anc", "centered", "centroid"]:
        rows = [row for row in cross_best if row["method"] == method]
        if rows:
            row = rows[0]
            depth = row["global_relative_depth"]
            depth_text = "" if depth == "" else f" at relative depth {float(depth):.3f}"
            lines.append(f"- {METHOD_LABEL[method]}: {float(row['mean_pairwise_spearman_rsa']):.3f}{depth_text}")
    lines.extend([
        "",
        "## Notes",
        "",
        "- RSA means rank RSA: Spearman correlation over upper-triangle language-pair similarities.",
        "- Cross-model representation comparisons use a global common-depth rule: all five models are evaluated at the same relative depth.",
        "- ANC does not save per-sentence hidden states; it accumulates neuron-wise Pearson-correlation statistics online.",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", default="revision/results/exp4_anc")
    parser.add_argument("--exp3-root", default="revision/results/exp3_centroid_centered")
    parser.add_argument("--repo-root", default=".")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = os.path.abspath(args.repo_root)
    analysis_dir = os.path.join(args.result_root, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    exp4 = load_exp4(args.result_root)
    exp3 = load_exp3(args.exp3_root)
    tbls = load_tbls(repo_root)

    anc_rows, best_anc = analyze_anc_tbls_alignment(exp4, tbls)
    cross_pair_rows, cross_depth_rows, cross_best = analyze_cross_model_consistency(exp4, exp3, tbls)
    summary = summarize(best_anc, cross_best)

    write_csv(
        os.path.join(analysis_dir, "anc_tbls_alignment_by_layer.csv"),
        anc_rows,
        ["model", "model_label", "method", "layer", "relative_depth", "spearman_rsa_to_tbls", "num_languages", "num_pairs"],
    )
    write_csv(
        os.path.join(analysis_dir, "anc_tbls_alignment_best_layers.csv"),
        best_anc,
        ["model", "model_label", "method", "layer", "relative_depth", "spearman_rsa_to_tbls", "num_languages", "num_pairs"],
    )
    write_csv(
        os.path.join(analysis_dir, "cross_model_pairs_by_global_depth.csv"),
        cross_pair_rows,
        ["method", "method_label", "global_relative_depth", "model_a", "model_b", "model_a_label", "model_b_label", "layer_a", "layer_b", "spearman_rsa", "num_languages", "num_pairs"],
    )
    write_csv(
        os.path.join(analysis_dir, "cross_model_by_global_depth.csv"),
        cross_depth_rows,
        ["method", "method_label", "global_relative_depth", "mean_pairwise_spearman_rsa", "min_pairwise_spearman_rsa", "max_pairwise_spearman_rsa", "num_model_pairs", "layers_by_model"],
    )
    write_csv(
        os.path.join(analysis_dir, "cross_model_best_layers.csv"),
        cross_best,
        ["method", "method_label", "global_relative_depth", "mean_pairwise_spearman_rsa", "min_pairwise_spearman_rsa", "max_pairwise_spearman_rsa", "num_model_pairs", "layers_by_model"],
    )
    write_json(os.path.join(analysis_dir, "summary.json"), summary)
    write_markdown(os.path.join(analysis_dir, "summary.md"), summary, best_anc, cross_best)
    print(f"[Done] Wrote Exp4 analysis to {analysis_dir}")


if __name__ == "__main__":
    main()
