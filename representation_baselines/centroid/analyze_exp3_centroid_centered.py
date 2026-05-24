"""Analyze Exp3 CentroidSim/CenteredSim outputs.

The script reads the saved representation-similarity matrices from
revision/results/exp3_centroid_centered and compares them to paper-style TBLS
FLORES matrices from Models_LPD. It does not run model inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from fractions import Fraction
from itertools import combinations
from statistics import mean
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


MODEL_ORDER = ["mgpt", "xlmr", "mt5", "qwen3", "apertus"]
MODEL_LABEL = {
    "mgpt": "mGPT",
    "xlmr": "XLM-R",
    "mt5": "mT5",
    "qwen3": "Qwen3",
    "apertus": "Apertus",
}
TBLS_FLORES_PATHS = {
    "mgpt": "Models_LPD/mGPT/flores-st-mc4-45/language_similarity_mgpt_switchN2.json",
    "xlmr": "Models_LPD/XLM-L/flores45/language_similarity_xlmr.json",
    "mt5": "Models_LPD/mt5/flores-st-mc4-45/language_similarity_mt5.json",
    "qwen3": "Models_LPD/Qwen3/Flores45/language_similarity_qwen.json",
    "apertus": "Models_LPD/Apertus/Flores45/language_similarity_apertus.json",
}
METHODS = ["centroid", "centered"]


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(path: str, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def rankdata(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 2:
        return float("nan")
    aa, bb = zip(*pairs)
    ma = sum(aa) / len(aa)
    mb = sum(bb) / len(bb)
    da = [x - ma for x in aa]
    db = [y - mb for y in bb]
    denom = math.sqrt(sum(x * x for x in da)) * math.sqrt(sum(y * y for y in db))
    if denom == 0.0:
        return float("nan")
    return sum(x * y for x, y in zip(da, db)) / denom


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 2:
        return float("nan")
    aa, bb = zip(*pairs)
    return pearson(rankdata(aa), rankdata(bb))


def upper_triangle_vector(mat: np.ndarray, languages: Sequence[str], common_languages: Sequence[str]) -> List[float]:
    idx = {lang: i for i, lang in enumerate(languages)}
    present = [lang for lang in common_languages if lang in idx]
    out: List[float] = []
    for a, b in combinations(present, 2):
        out.append(float(mat[idx[a], idx[b]]))
    return out


def build_tbls_matrix(data: dict) -> Tuple[List[str], np.ndarray, Dict[str, float]]:
    languages = list(data.get("target_languages") or [])
    if not languages:
        raise ValueError("Missing target_languages")
    n = len(languages)
    mat = np.eye(n, dtype=np.float64)
    half = data.get("half_similarity") or {}
    full = data.get("full_similarity") or {}

    for i, li in enumerate(languages):
        for j in range(i + 1, n):
            lj = languages[j]
            if half:
                vij = float(half.get(li, {}).get(lj, 0.0))
                vji = float(half.get(lj, {}).get(li, 0.0))
                value = min(vij, vji)
            else:
                key1 = f"{li}__{lj}"
                key2 = f"{lj}__{li}"
                value = float(full.get(key1, full.get(key2, 0.0)))
            mat[i, j] = value
            mat[j, i] = value

    escape_noise: Dict[str, float] = {}
    raw_escape = data.get("language_escape_noise") or data.get("escape_noise") or data.get("escape_sigma") or {}
    for lang, value in raw_escape.items():
        try:
            escape_noise[lang] = float(value)
        except (TypeError, ValueError):
            pass
    return languages, mat, escape_noise


def load_exp3_model(result_root: str, model_key: str) -> dict:
    model_dir = os.path.join(result_root, model_key)
    meta = read_json(os.path.join(model_dir, "metadata.json"))
    centroid = np.load(os.path.join(model_dir, "centroid_similarity.npz"), allow_pickle=True)
    centered = np.load(os.path.join(model_dir, "centered_similarity.npz"), allow_pickle=True)
    spread = np.load(os.path.join(model_dir, "language_spread.npz"), allow_pickle=True)
    languages = [str(x) for x in centroid["languages"].tolist()]
    return {
        "model_dir": model_dir,
        "metadata": meta,
        "languages": languages,
        "layers": [int(x) for x in centroid["layers"].tolist()],
        "centroid": np.asarray(centroid["similarity"], dtype=np.float64),
        "centered": np.asarray(centered["similarity"], dtype=np.float64),
        "spread": np.asarray(spread["spread"], dtype=np.float64),
    }


def load_all(result_root: str, repo_root: str) -> Tuple[dict, dict]:
    exp3 = {}
    tbls = {}
    for model_key in MODEL_ORDER:
        exp3[model_key] = load_exp3_model(result_root, model_key)
        tbls_path = os.path.join(repo_root, TBLS_FLORES_PATHS[model_key])
        t_langs, t_mat, escape_noise = build_tbls_matrix(read_json(tbls_path))
        tbls[model_key] = {
            "path": tbls_path,
            "languages": t_langs,
            "matrix": t_mat,
            "escape_noise": escape_noise,
        }
    return exp3, tbls


def analyze_tbls_alignment(exp3: dict, tbls: dict) -> Tuple[List[dict], List[dict]]:
    rows: List[dict] = []
    best_rows: List[dict] = []
    for model_key in MODEL_ORDER:
        exp = exp3[model_key]
        t = tbls[model_key]
        common = [lang for lang in exp["languages"] if lang in set(t["languages"])]
        tbls_vec = upper_triangle_vector(t["matrix"], t["languages"], common)
        for method in METHODS:
            mat_stack = exp[method]
            best = None
            for layer_idx, layer in enumerate(exp["layers"]):
                vec = upper_triangle_vector(mat_stack[layer_idx], exp["languages"], common)
                rho = spearman(vec, tbls_vec)
                row = {
                    "model": model_key,
                    "model_label": MODEL_LABEL[model_key],
                    "method": method,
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


def analyze_centroid_centered_relation(exp3: dict) -> List[dict]:
    rows: List[dict] = []
    for model_key in MODEL_ORDER:
        exp = exp3[model_key]
        langs = exp["languages"]
        for layer_idx, layer in enumerate(exp["layers"]):
            c_vec = upper_triangle_vector(exp["centroid"][layer_idx], langs, langs)
            z_vec = upper_triangle_vector(exp["centered"][layer_idx], langs, langs)
            rows.append({
                "model": model_key,
                "model_label": MODEL_LABEL[model_key],
                "layer": layer,
                "relative_depth": layer / max(exp["layers"]),
                "spearman_centroid_vs_centered": spearman(c_vec, z_vec),
            })
    return rows


def matched_relative_depth_pairs(layers_a: Sequence[int], layers_b: Sequence[int]) -> List[Tuple[int, int, Fraction]]:
    max_a = max(layers_a)
    max_b = max(layers_b)
    depth_to_a: Dict[Fraction, int] = {Fraction(layer, max_a): i for i, layer in enumerate(layers_a)}
    depth_to_b: Dict[Fraction, int] = {Fraction(layer, max_b): i for i, layer in enumerate(layers_b)}
    depths = sorted(set(depth_to_a).intersection(depth_to_b))
    return [(depth_to_a[d], depth_to_b[d], d) for d in depths]


def grid_relative_depth_indices(
    exp_data: dict,
    models: Sequence[str],
    num_depths: int = 24,
) -> List[Tuple[Fraction, Dict[str, int]]]:
    """Map a shared 24-point relative-depth grid to each model's layer index.

    Depth k/24 maps to floor((k/24) * num_layers), clamped to [1, num_layers].
    This makes 24-layer models use every layer and deeper models use the
    corresponding relative-depth layer.
    """
    out: List[Tuple[Fraction, Dict[str, int]]] = []
    layer_to_idx: Dict[str, Dict[int, int]] = {}
    for model_key in models:
        layers = exp_data[model_key]["layers"]
        layer_to_idx[model_key] = {int(layer): i for i, layer in enumerate(layers)}
    for k in range(1, num_depths + 1):
        depth = Fraction(k, num_depths)
        idx_by_model: Dict[str, int] = {}
        for model_key in models:
            layers = exp_data[model_key]["layers"]
            max_layer = max(layers)
            mapped_layer = math.floor(float(depth) * max_layer)
            mapped_layer = max(1, min(max_layer, mapped_layer))
            idx_by_model[model_key] = layer_to_idx[model_key][mapped_layer]
        out.append((depth, idx_by_model))
    return out


def analyze_cross_model_consistency(exp3: dict, tbls: dict) -> Tuple[List[dict], List[dict], List[dict]]:
    pair_rows: List[dict] = []
    depth_rows: List[dict] = []
    best_rows: List[dict] = []
    for method in METHODS:
        best = None
        for depth, idx_by_model in grid_relative_depth_indices(exp3, MODEL_ORDER):
            rhos: List[float] = []
            layer_by_model = {model: exp3[model]["layers"][idx] for model, idx in idx_by_model.items()}
            for a, b in combinations(MODEL_ORDER, 2):
                exp_a = exp3[a]
                exp_b = exp3[b]
                i = idx_by_model[a]
                j = idx_by_model[b]
                common = [lang for lang in exp_a["languages"] if lang in set(exp_b["languages"])]
                va = upper_triangle_vector(exp_a[method][i], exp_a["languages"], common)
                vb = upper_triangle_vector(exp_b[method][j], exp_b["languages"], common)
                rho = spearman(va, vb)
                rhos.append(rho)
                pair_rows.append({
                    "method": method,
                    "global_relative_depth": float(depth),
                    "model_a": a,
                    "model_b": b,
                    "model_a_label": MODEL_LABEL[a],
                    "model_b_label": MODEL_LABEL[b],
                    "layer_a": exp_a["layers"][i],
                    "layer_b": exp_b["layers"][j],
                    "spearman_rsa": rho,
                    "num_languages": len(common),
                    "num_pairs": len(va),
                })
            finite = [x for x in rhos if math.isfinite(x)]
            row = {
                "method": method,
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
        "global_relative_depth": "",
        "mean_pairwise_spearman_rsa": mean(finite_tbls) if finite_tbls else float("nan"),
        "min_pairwise_spearman_rsa": min(finite_tbls) if finite_tbls else float("nan"),
        "max_pairwise_spearman_rsa": max(finite_tbls) if finite_tbls else float("nan"),
        "num_model_pairs": len(finite_tbls),
        "layers_by_model": "",
    })
    return pair_rows, depth_rows, best_rows


def analyze_spread_escape(exp3: dict, tbls: dict) -> Tuple[List[dict], List[dict]]:
    rows: List[dict] = []
    best_rows: List[dict] = []
    for model_key in MODEL_ORDER:
        exp = exp3[model_key]
        escape = tbls[model_key]["escape_noise"]
        common = [lang for lang in exp["languages"] if lang in escape]
        lang_idx = {lang: i for i, lang in enumerate(exp["languages"])}
        esc_vec = [escape[lang] for lang in common]
        best = None
        for layer_idx, layer in enumerate(exp["layers"]):
            spread_vec = [float(exp["spread"][layer_idx, lang_idx[lang]]) for lang in common]
            rho = spearman(spread_vec, esc_vec)
            row = {
                "model": model_key,
                "model_label": MODEL_LABEL[model_key],
                "layer": layer,
                "relative_depth": layer / max(exp["layers"]),
                "spearman_spread_vs_escape_noise": rho,
                "mean_spread": mean(spread_vec) if spread_vec else float("nan"),
                "num_languages": len(common),
            }
            rows.append(row)
            abs_rho = abs(rho) if math.isfinite(rho) else -1.0
            best_abs = abs(best["spearman_spread_vs_escape_noise"]) if best is not None and math.isfinite(best["spearman_spread_vs_escape_noise"]) else -1.0
            if best is None or abs_rho > best_abs:
                best = row
        if best is not None:
            best_rows.append(dict(best))
    return rows, best_rows


def summarize(best_tbls: List[dict], cross_best: List[dict], spread_best: List[dict]) -> dict:
    by_method = {method: [] for method in METHODS}
    for row in best_tbls:
        by_method[row["method"]].append(float(row["spearman_rsa_to_tbls"]))
    cross_by_method: Dict[str, List[float]] = {}
    for row in cross_best:
        cross_by_method.setdefault(row["method"], []).append(float(row["mean_pairwise_spearman_rsa"]))
    return {
        "best_tbls_alignment_mean_by_method": {
            method: mean(vals) if vals else float("nan")
            for method, vals in by_method.items()
        },
        "best_cross_model_consistency_mean_by_method": {
            method: mean(vals) if vals else float("nan")
            for method, vals in cross_by_method.items()
        },
        "spread_escape_best_by_model": spread_best,
    }


def write_markdown(path: str, summary: dict, best_tbls: List[dict], cross_best: List[dict], spread_best: List[dict]) -> None:
    lines = [
        "# Exp3 Analysis Summary",
        "",
        "This file summarizes CentroidSim/CenteredSim analyses against TBLS-FLORES.",
        "",
        "## Best TBLS Alignment",
        "",
        "| Model | Centroid best rho | Centroid layer | Centered best rho | Centered layer |",
        "|---|---:|---:|---:|---:|",
    ]
    by_model_method = {(row["model"], row["method"]): row for row in best_tbls}
    for model in MODEL_ORDER:
        c = by_model_method.get((model, "centroid"), {})
        z = by_model_method.get((model, "centered"), {})
        lines.append(
            f"| {MODEL_LABEL[model]} | {float(c.get('spearman_rsa_to_tbls', float('nan'))):.3f} | "
            f"{c.get('layer', '')} | {float(z.get('spearman_rsa_to_tbls', float('nan'))):.3f} | {z.get('layer', '')} |"
        )
    lines.extend([
        "",
        "Mean best RSA to TBLS:",
        "",
    ])
    for method, value in summary["best_tbls_alignment_mean_by_method"].items():
        lines.append(f"- {method}: {value:.3f}")

    lines.extend([
        "",
        "## Cross-Model Consistency",
        "",
        "Best global common-depth cross-model RSA. For representation baselines, all five models use the same relative depth before pairwise RSA is averaged:",
        "",
    ])
    for row in cross_best:
        depth = row["global_relative_depth"]
        depth_text = "" if depth == "" else f" at relative depth {float(depth):.3f}"
        lines.append(f"- {row['method']}: {float(row['mean_pairwise_spearman_rsa']):.3f}{depth_text}")

    lines.extend([
        "",
        "## Spread vs Escape Noise",
        "",
        "| Model | Best rho | Layer | Mean spread at best layer |",
        "|---|---:|---:|---:|",
    ])
    for row in spread_best:
        lines.append(
            f"| {row['model_label']} | {float(row['spearman_spread_vs_escape_noise']):.3f} | "
            f"{row['layer']} | {float(row['mean_spread']):.3f} |"
        )

    lines.extend([
        "",
        "## Notes",
        "",
        "- Qwen3 in this run used 8-bit bitsandbytes quantization; interpret its comparisons with this caveat.",
        "- mT5 uses decoder hidden states only.",
        "- All analyses use 997 FLORES dev sentences and the 45-language TBLS set.",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", default="revision/results/exp3_centroid_centered")
    parser.add_argument("--repo-root", default=".")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_root = args.result_root
    repo_root = os.path.abspath(args.repo_root)
    analysis_dir = os.path.join(result_root, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    exp3, tbls = load_all(result_root, repo_root)
    tbls_rows, best_tbls = analyze_tbls_alignment(exp3, tbls)
    centroid_centered_rows = analyze_centroid_centered_relation(exp3)
    cross_pair_rows, cross_depth_rows, cross_best = analyze_cross_model_consistency(exp3, tbls)
    spread_rows, spread_best = analyze_spread_escape(exp3, tbls)
    summary = summarize(best_tbls, cross_best, spread_best)

    write_csv(
        os.path.join(analysis_dir, "tbls_alignment_by_layer.csv"),
        tbls_rows,
        ["model", "model_label", "method", "layer", "relative_depth", "spearman_rsa_to_tbls", "num_languages", "num_pairs"],
    )
    write_csv(
        os.path.join(analysis_dir, "tbls_alignment_best_layers.csv"),
        best_tbls,
        ["model", "model_label", "method", "layer", "relative_depth", "spearman_rsa_to_tbls", "num_languages", "num_pairs"],
    )
    write_csv(
        os.path.join(analysis_dir, "centroid_vs_centered_by_layer.csv"),
        centroid_centered_rows,
        ["model", "model_label", "layer", "relative_depth", "spearman_centroid_vs_centered"],
    )
    write_csv(
        os.path.join(analysis_dir, "cross_model_best_layers.csv"),
        cross_best,
        ["method", "global_relative_depth", "mean_pairwise_spearman_rsa", "min_pairwise_spearman_rsa", "max_pairwise_spearman_rsa", "num_model_pairs", "layers_by_model"],
    )
    write_csv(
        os.path.join(analysis_dir, "cross_model_by_global_depth.csv"),
        cross_depth_rows,
        ["method", "global_relative_depth", "mean_pairwise_spearman_rsa", "min_pairwise_spearman_rsa", "max_pairwise_spearman_rsa", "num_model_pairs", "layers_by_model"],
    )
    write_csv(
        os.path.join(analysis_dir, "cross_model_pairs_by_global_depth.csv"),
        cross_pair_rows,
        ["method", "global_relative_depth", "model_a", "model_b", "model_a_label", "model_b_label", "layer_a", "layer_b", "spearman_rsa", "num_languages", "num_pairs"],
    )
    write_csv(
        os.path.join(analysis_dir, "spread_escape_by_layer.csv"),
        spread_rows,
        ["model", "model_label", "layer", "relative_depth", "spearman_spread_vs_escape_noise", "mean_spread", "num_languages"],
    )
    write_csv(
        os.path.join(analysis_dir, "spread_escape_best_layers.csv"),
        spread_best,
        ["model", "model_label", "layer", "relative_depth", "spearman_spread_vs_escape_noise", "mean_spread", "num_languages"],
    )
    write_json(os.path.join(analysis_dir, "summary.json"), summary)
    write_markdown(os.path.join(analysis_dir, "summary.md"), summary, best_tbls, cross_best, spread_best)
    print(f"[Done] Wrote Exp3 analysis to {analysis_dir}")


if __name__ == "__main__":
    main()
