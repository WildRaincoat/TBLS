"""Exp16: XLM-R TBLS variants, baselines, and all-layer escape removals."""

from __future__ import annotations

import csv
import html
import argparse
import json
import math
import os
import sys
from statistics import mean, median
from typing import Dict, Iterable, List, Sequence, Tuple


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from revision.exp6_transfer.analyze_source_subset_baselines import (
    LANGUAGES,
    SOURCE_ORDER,
    TARGET_LANGUAGES,
    TASKS,
    TASK_METRIC,
    available_targets,
    finite,
    load_layered,
    load_tbls,
    load_transfer,
    rankdata,
    row_values,
    spearman,
)


OUT_DIR = os.path.join(PROJECT_ROOT, "revision/results/exp16_layer_block_transfer")
TRANSFER_DIR = os.path.join(PROJECT_ROOT, "revision/results/exp6_transferability")
TRANSFER_SUFFIX = "12xmax"
BASE_EXCLUDED = {"Basque"}
MAX_REMOVE_K = 22
RESOURCE_PATH = os.path.join(PROJECT_ROOT, "revision/exp12_escape_diagnostics/Language-resource.json")

TASK_LABEL = {
    "massive": "MASSIVE",
    "ner": "WikiAnn NER",
    "pos": "UD POS",
    "xnli": "XNLI",
}

TBLS_SETTINGS = {
    "TBLS-all-layers": {
        "similarity": os.path.join(PROJECT_ROOT, "Models_LPD/XLM-L/flores45/language_similarity_xlmr.json"),
        "escape": os.path.join(PROJECT_ROOT, "Models_LPD/XLM-L/flores45/escape_noise_xlmr.json"),
    },
    "TBLS-early-layers": {
        "similarity": os.path.join(
            PROJECT_ROOT,
            "revision/results/exp13_layer_block_tbls/xlmr/flores/early/language_similarity_xlmr_early.json",
        ),
        "escape": os.path.join(
            PROJECT_ROOT,
            "revision/results/exp13_layer_block_tbls/xlmr/flores/early/escape_noise_xlmr_early.json",
        ),
    },
    "TBLS-middle-layers": {
        "similarity": os.path.join(
            PROJECT_ROOT,
            "revision/results/exp13_layer_block_tbls/xlmr/flores/middle/language_similarity_xlmr_middle.json",
        ),
        "escape": os.path.join(
            PROJECT_ROOT,
            "revision/results/exp13_layer_block_tbls/xlmr/flores/middle/escape_noise_xlmr_middle.json",
        ),
    },
    "TBLS-late-layers": {
        "similarity": os.path.join(
            PROJECT_ROOT,
            "revision/results/exp13_layer_block_tbls/xlmr/flores/late/language_similarity_xlmr_late.json",
        ),
        "escape": os.path.join(
            PROJECT_ROOT,
            "revision/results/exp13_layer_block_tbls/xlmr/flores/late/escape_noise_xlmr_late.json",
        ),
    },
}

BASELINES = {
    "REP": os.path.join(PROJECT_ROOT, "revision/results/exp6_transferability/xlmr_rep_similarity_45.npz"),
    "CentroidSim": os.path.join(PROJECT_ROOT, "revision/results/exp3_centroid_centered/xlmr/centroid_similarity.npz"),
    "ANC": os.path.join(PROJECT_ROOT, "revision/results/exp4_anc/xlmr/anc_similarity.npz"),
}

METHOD_ORDER = list(TBLS_SETTINGS.keys()) + list(BASELINES.keys())
COLORS = {
    "TBLS-all-layers": "#1b4e9b",
    "TBLS-early-layers": "#e07a1f",
    "TBLS-middle-layers": "#238443",
    "TBLS-late-layers": "#b2182b",
    "REP": "#6a51a3",
    "CentroidSim": "#8c6d31",
    "ANC": "#006d77",
}


def task_filename(task: str) -> str:
    return f"{task}_zero_shot_{TRANSFER_SUFFIX}.csv"


def write_csv(path: str, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    if value == "" or value is None:
        return ""
    value = float(value)
    return "" if not math.isfinite(value) else f"{value:.4f}"


def load_escape(path: str) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8") as f:
        return {str(k): float(v) for k, v in json.load(f).items()}


def read_transfers() -> Dict[str, Tuple[Dict[Tuple[str, str], float], Dict[str, str]]]:
    target_name_base = {code: meta["name"] for code, meta in TARGET_LANGUAGES.items()}
    out = {}
    for task in TASKS:
        transfer, file_target_names = load_transfer(
            os.path.join(TRANSFER_DIR, task_filename(task)),
            TASK_METRIC[task],
        )
        target_names = dict(target_name_base)
        target_names.update(file_target_names)
        out[task] = (transfer, target_names)
    return out


def finite_mean(values: Iterable[float]) -> float:
    vals = finite(values)
    return mean(vals) if vals else float("nan")


def finite_median(values: Iterable[float]) -> float:
    vals = finite(values)
    return median(vals) if vals else float("nan")


def source_codes_after_exclusion(source_excluded_names: set[str]) -> List[str]:
    return [code for code in SOURCE_ORDER if LANGUAGES[code]["name"] not in source_excluded_names]


def source_rhos_for_matrix_custom(
    transfer: Dict[Tuple[str, str], float],
    target_names: Dict[str, str],
    matrix_langs: Sequence[str],
    mat: List[List[float]],
    sources: Sequence[str],
    target_excluded_names: set[str],
) -> Dict[str, float]:
    out = {}
    for src in sources:
        targets = available_targets(transfer, matrix_langs, src, target_names, target_excluded_names)
        transfer_vec = [transfer[(src, t)] for t in targets]
        sim_vec = row_values(
            mat,
            matrix_langs,
            LANGUAGES[src]["name"],
            [target_names.get(t) or TARGET_LANGUAGES[t]["name"] for t in targets],
        )
        out[src] = spearman(transfer_vec, sim_vec)
    return out


def matrix_score(
    transfer: Dict[Tuple[str, str], float],
    target_names: Dict[str, str],
    langs: Sequence[str],
    mat: List[List[float]],
    source_excluded_names: set[str],
    target_excluded_names: set[str],
) -> dict:
    sources = source_codes_after_exclusion(source_excluded_names)
    rhos = source_rhos_for_matrix_custom(transfer, target_names, langs, mat, sources, target_excluded_names)
    vals = finite(rhos.values())
    return {
        "mean_rsa": mean(vals) if vals else float("nan"),
        "median_source_rsa": median(vals) if vals else float("nan"),
        "num_sources": len(vals),
        "source_codes": sources,
        "source_rhos": rhos,
    }


def layered_score(
    transfer: Dict[Tuple[str, str], float],
    target_names: Dict[str, str],
    langs: Sequence[str],
    layers: Sequence[int],
    mats: Sequence[List[List[float]]],
    source_excluded_names: set[str],
    target_excluded_names: set[str],
) -> dict:
    per_layer = []
    for layer, mat in zip(layers, mats):
        score = matrix_score(transfer, target_names, langs, mat, source_excluded_names, target_excluded_names)
        per_layer.append({
            "layer": int(layer),
            "rsa": score["mean_rsa"],
            "median_source_rsa": score["median_source_rsa"],
            "num_sources": score["num_sources"],
        })
    vals = [r["rsa"] for r in per_layer if math.isfinite(float(r["rsa"]))]
    if not vals:
        return {
            "mean_rsa": float("nan"),
            "median_source_rsa": float("nan"),
            "min_layer": "",
            "min_layer_rsa": float("nan"),
            "max_layer": "",
            "max_layer_rsa": float("nan"),
            "num_sources": 0,
            "per_layer": per_layer,
        }
    min_row = min(per_layer, key=lambda r: 1e9 if not math.isfinite(float(r["rsa"])) else r["rsa"])
    max_row = max(per_layer, key=lambda r: -1e9 if not math.isfinite(float(r["rsa"])) else r["rsa"])
    return {
        "mean_rsa": mean(vals),
        "median_source_rsa": finite_median(r["median_source_rsa"] for r in per_layer),
        "min_layer": min_row["layer"],
        "min_layer_rsa": min_row["rsa"],
        "max_layer": max_row["layer"],
        "max_layer_rsa": max_row["rsa"],
        "num_sources": max((r["num_sources"] for r in per_layer), default=0),
        "per_layer": per_layer,
    }


def all_layer_removal_order(all_escape: Dict[str, float]) -> List[str]:
    return [
        name
        for name, _ in sorted(all_escape.items(), key=lambda item: (float(item[1]), item[0]))
        if name not in BASE_EXCLUDED
    ]


def xlmr_low_resource_order(path: str = RESOURCE_PATH) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    high_to_low = data["XLM-R"]
    return [name for name in reversed(high_to_low) if name not in BASE_EXCLUDED]


def removal_sets(order: Sequence[str], k: int, removal_setting: str) -> Tuple[set[str], set[str], List[str]]:
    removed = list(order[:k])
    target_excluded = set(BASE_EXCLUDED) | set(removed)
    if removal_setting == "source_and_target":
        source_excluded = set(BASE_EXCLUDED) | set(removed)
    elif removal_setting == "target_only":
        source_excluded = set(BASE_EXCLUDED)
    else:
        raise ValueError(removal_setting)
    return source_excluded, target_excluded, removed


def set_base_excluded(extra_excluded: Sequence[str]) -> None:
    BASE_EXCLUDED.update(name.strip() for name in extra_excluded if name.strip())


def escape_rank_rsa_rows(escapes: Dict[str, Dict[str, float]]) -> List[dict]:
    rows = []
    names = list(escapes.keys())
    for left in names:
        for right in names:
            common = sorted((set(escapes[left]) & set(escapes[right])) - set(BASE_EXCLUDED))
            rho = spearman([escapes[left][x] for x in common], [escapes[right][x] for x in common])
            rows.append({
                "left_setting": left,
                "right_setting": right,
                "num_languages": len(common),
                "escape_rank_spearman": rho,
            })
    return rows


def build_result_rows(
    transfers,
    tbls,
    baselines,
    removal_order: Sequence[str],
) -> List[dict]:
    rows = []
    for removal_setting in ["target_only", "source_and_target"]:
        for task in TASKS:
            transfer, target_names = transfers[task]
            for k in range(MAX_REMOVE_K + 1):
                source_excluded, target_excluded, removed = removal_sets(removal_order, k, removal_setting)
                source_codes = source_codes_after_exclusion(source_excluded)
                common_fields = {
                    "removal_setting": removal_setting,
                    "task": task,
                    "removed_low_escape_k": k,
                    "removed_low_escape_languages": "; ".join(removed),
                    "target_excluded_languages": "; ".join(sorted(target_excluded)),
                    "source_excluded_languages": "; ".join(sorted(source_excluded)),
                    "remaining_source_codes": " ".join(source_codes),
                    "remaining_source_names": "; ".join(LANGUAGES[c]["name"] for c in source_codes),
                }
                for method, (langs, mat, _escape) in tbls.items():
                    score = matrix_score(transfer, target_names, langs, mat, source_excluded, target_excluded)
                    rows.append({
                        **common_fields,
                        "method": method,
                        "method_type": "TBLS",
                        "rsa": score["mean_rsa"],
                        "mean_layer_rsa": "",
                        "median_source_rsa": score["median_source_rsa"],
                        "min_layer": "",
                        "min_layer_rsa": "",
                        "max_layer": "",
                        "max_layer_rsa": "",
                        "num_sources": score["num_sources"],
                        "per_layer_rsa_json": "",
                    })
                for method, (langs, layers, mats) in baselines.items():
                    score = layered_score(transfer, target_names, langs, layers, mats, source_excluded, target_excluded)
                    rows.append({
                        **common_fields,
                        "method": method,
                        "method_type": "layered_baseline",
                        "rsa": score["mean_rsa"],
                        "mean_layer_rsa": score["mean_rsa"],
                        "median_source_rsa": score["median_source_rsa"],
                        "min_layer": score["min_layer"],
                        "min_layer_rsa": score["min_layer_rsa"],
                        "max_layer": score["max_layer"],
                        "max_layer_rsa": score["max_layer_rsa"],
                        "num_sources": score["num_sources"],
                        "per_layer_rsa_json": json.dumps(score["per_layer"], ensure_ascii=False),
                    })
    return rows


def setting_comparison_rows(rows: List[dict]) -> List[dict]:
    out = []
    for removal_setting in ["target_only", "source_and_target"]:
        margins = []
        positive = 0
        best_row = None
        earliest_positive = None
        for task in TASKS:
            for k in range(MAX_REMOVE_K + 1):
                chunk = [r for r in rows if r["removal_setting"] == removal_setting and r["task"] == task and int(r["removed_low_escape_k"]) == k]
                tbls = [r for r in chunk if r["method_type"] == "TBLS"]
                bases = [r for r in chunk if r["method_type"] == "layered_baseline"]
                best_tbls = max(tbls, key=lambda r: float(r["rsa"]))
                best_base = max(bases, key=lambda r: float(r["rsa"]))
                margin = float(best_tbls["rsa"]) - float(best_base["rsa"])
                margins.append(margin)
                if margin > 0:
                    positive += 1
                    if earliest_positive is None or k < int(earliest_positive["removed_low_escape_k"]):
                        earliest_positive = {**best_tbls, "best_baseline": best_base["method"], "best_baseline_rsa": best_base["rsa"], "margin": margin}
                candidate = {**best_tbls, "best_baseline": best_base["method"], "best_baseline_rsa": best_base["rsa"], "margin": margin}
                if best_row is None or margin > float(best_row["margin"]):
                    best_row = candidate
        out.append({
            "removal_setting": removal_setting,
            "mean_best_tbls_minus_best_baseline": mean(margins),
            "median_best_tbls_minus_best_baseline": median(margins),
            "positive_task_k_count": positive,
            "total_task_k_count": len(margins),
            "best_margin": best_row["margin"],
            "best_margin_task": best_row["task"],
            "best_margin_k": best_row["removed_low_escape_k"],
            "best_margin_tbls_method": best_row["method"],
            "best_margin_best_baseline": best_row["best_baseline"],
            "best_margin_tbls_rsa": best_row["rsa"],
            "best_margin_baseline_rsa": best_row["best_baseline_rsa"],
            "earliest_positive_task": "" if earliest_positive is None else earliest_positive["task"],
            "earliest_positive_k": "" if earliest_positive is None else earliest_positive["removed_low_escape_k"],
            "earliest_positive_tbls_method": "" if earliest_positive is None else earliest_positive["method"],
            "earliest_positive_margin": "" if earliest_positive is None else earliest_positive["margin"],
        })
    return out


def choose_better_setting(comparison: List[dict]) -> str:
    return max(
        comparison,
        key=lambda r: (
            int(r["positive_task_k_count"]),
            float(r["mean_best_tbls_minus_best_baseline"]),
            float(r["best_margin"]),
        ),
    )["removal_setting"]


def y_bounds(task_rows: List[dict]) -> Tuple[float, float]:
    vals = []
    for row in task_rows:
        vals.append(float(row["rsa"]))
        if row["method_type"] == "layered_baseline":
            vals.append(float(row["min_layer_rsa"]))
            vals.append(float(row["max_layer_rsa"]))
    vals = [v for v in vals if math.isfinite(v)]
    lo = math.floor((min(vals) - 0.04) * 10) / 10
    hi = math.ceil((max(vals) + 0.04) * 10) / 10
    return lo, hi


def plot_task_svg(
    rows: List[dict],
    task: str,
    removal_setting: str,
    removal_label: str,
    path: str,
) -> None:
    task_rows = [r for r in rows if r["task"] == task and r["removal_setting"] == removal_setting]
    width, height = 1200, 760
    margin_l, margin_r, margin_t, margin_b = 82, 250, 58, 72
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    y_min, y_max = y_bounds(task_rows)

    def x(k: int) -> float:
        return margin_l + (k / MAX_REMOVE_K) * plot_w

    def y(v: float) -> float:
        return margin_t + (y_max - v) / (y_max - y_min) * plot_h

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="21">{html.escape(TASK_LABEL[task])}: {html.escape(removal_setting)} removal ({html.escape(removal_label)})</text>',
        f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{margin_l + plot_w}" y2="{margin_t + plot_h}" stroke="#333"/>',
        f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#333"/>',
    ]
    for k in range(0, MAX_REMOVE_K + 1, 2):
        tick_len = 7 if k % 4 == 0 else 4
        svg.append(f'<line x1="{x(k):.1f}" y1="{margin_t + plot_h}" x2="{x(k):.1f}" y2="{margin_t + plot_h + tick_len}" stroke="#333"/>')
        if k % 4 == 0 or k == MAX_REMOVE_K:
            svg.append(f'<text x="{x(k):.1f}" y="{margin_t + plot_h + 24}" text-anchor="middle" font-family="Arial" font-size="12">{k}</text>')
    tick = y_min
    while tick <= y_max + 1e-9:
        yy = y(tick)
        svg.append(f'<line x1="{margin_l - 6}" y1="{yy:.1f}" x2="{margin_l}" y2="{yy:.1f}" stroke="#333"/>')
        svg.append(f'<line x1="{margin_l}" y1="{yy:.1f}" x2="{margin_l + plot_w}" y2="{yy:.1f}" stroke="#e9e9e9"/>')
        svg.append(f'<text x="{margin_l - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick:.1f}</text>')
        tick += 0.1
    svg.append(f'<text x="{margin_l + plot_w/2}" y="{height - 22}" text-anchor="middle" font-family="Arial" font-size="14">top-k {html.escape(removal_label)} languages removed</text>')
    svg.append(f'<text x="22" y="{margin_t + plot_h/2}" transform="rotate(-90 22 {margin_t + plot_h/2})" text-anchor="middle" font-family="Arial" font-size="14">mean source-wise rank Spearman RSA</text>')

    for method in METHOD_ORDER:
        method_rows = [r for r in task_rows if r["method"] == method]
        method_rows.sort(key=lambda r: int(r["removed_low_escape_k"]))
        color = COLORS[method]
        if not method_rows:
            continue
        if method_rows[0]["method_type"] == "layered_baseline":
            for row in method_rows:
                k = int(row["removed_low_escape_k"])
                yy1 = y(float(row["min_layer_rsa"]))
                yy2 = y(float(row["max_layer_rsa"]))
                xx = x(k)
                svg.append(f'<line x1="{xx:.1f}" y1="{yy1:.1f}" x2="{xx:.1f}" y2="{yy2:.1f}" stroke="{color}" stroke-width="1.1" opacity="0.28"/>')
                svg.append(f'<line x1="{xx - 3:.1f}" y1="{yy1:.1f}" x2="{xx + 3:.1f}" y2="{yy1:.1f}" stroke="{color}" stroke-width="1.1" opacity="0.38"/>')
                svg.append(f'<line x1="{xx - 3:.1f}" y1="{yy2:.1f}" x2="{xx + 3:.1f}" y2="{yy2:.1f}" stroke="{color}" stroke-width="1.1" opacity="0.38"/>')
        points = " ".join(f"{x(int(r['removed_low_escape_k'])):.1f},{y(float(r['rsa'])):.1f}" for r in method_rows)
        width_attr = "3" if method.startswith("TBLS") else "2.4"
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width_attr}"/>')

    legend_x = margin_l + plot_w + 26
    legend_y = margin_t + 10
    svg.append(f'<text x="{legend_x}" y="{legend_y}" font-family="Arial" font-size="13" font-weight="bold">Methods</text>')
    legend_y += 22
    for method in METHOD_ORDER:
        color = COLORS[method]
        svg.append(f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 32}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        label = method.replace("TBLS-", "TBLS ")
        svg.append(f'<text x="{legend_x + 42}" y="{legend_y + 4}" font-family="Arial" font-size="13">{html.escape(label)}</text>')
        legend_y += 22
    legend_y += 14
    svg.append(f'<text x="{legend_x}" y="{legend_y}" font-family="Arial" font-size="12" fill="#555">Baseline vertical bars:</text>')
    legend_y += 17
    svg.append(f'<text x="{legend_x}" y="{legend_y}" font-family="Arial" font-size="12" fill="#555">min-to-max layer RSA.</text>')
    svg.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg) + "\n")


def markdown_summary(
    rows: List[dict],
    comparison: List[dict],
    escape_rows: List[dict],
    better_setting: str,
    removal_label: str,
) -> str:
    lines = [
        f"# Exp16 Revised: {removal_label.title()} Removal",
        "",
        f"Fixed-excluded languages: {', '.join(sorted(BASE_EXCLUDED))}. Removals use the XLM-R {removal_label} order for every method.",
        "TBLS variants use directional source_to_target similarity. REP, CentroidSim, and ANC are layer-wise baselines summarized by mean layer RSA, with min/max layer RSA saved.",
        "",
        "## Escape-Noise Rank RSA",
        "",
        "| Left | Right | Languages | Spearman |",
        "|---|---|---:|---:|",
    ]
    for row in escape_rows:
        lines.append(
            f"| {row['left_setting']} | {row['right_setting']} | {row['num_languages']} | {fmt(row['escape_rank_spearman'])} |"
        )
    lines.extend([
        "",
        "## Removal Setting Comparison",
        "",
        "| Removal setting | Mean best-TBLS minus best-baseline | Positive task-k count | Best margin | Best case | Earliest positive |",
        "|---|---:|---:|---:|---|---|",
    ])
    for row in comparison:
        best_case = f"{row['best_margin_task']} k={row['best_margin_k']} {row['best_margin_tbls_method']} vs {row['best_margin_best_baseline']}"
        if row["earliest_positive_k"] == "":
            earliest = "none"
        else:
            earliest = f"{row['earliest_positive_task']} k={row['earliest_positive_k']} {row['earliest_positive_tbls_method']}"
        lines.append(
            f"| {row['removal_setting']} | {fmt(row['mean_best_tbls_minus_best_baseline'])} | "
            f"{row['positive_task_k_count']}/{row['total_task_k_count']} | {fmt(row['best_margin'])} | "
            f"{best_case} | {earliest} |"
        )
    lines.append("")
    lines.append(f"Better setting by positive count, then mean margin, then best margin: `{better_setting}`.")
    lines.extend(["", "## k=0 Baseline Rows", "", "| Task | Method | RSA | Min layer | Min RSA | Max layer | Max RSA |", "|---|---|---:|---:|---:|---:|---:|"])
    for task in TASKS:
        for method in METHOD_ORDER:
            row = next(
                r for r in rows
                if r["removal_setting"] == "target_only"
                and r["task"] == task
                and int(r["removed_low_escape_k"]) == 0
                and r["method"] == method
            )
            lines.append(
                f"| {TASK_LABEL[task]} | {method} | {fmt(row['rsa'])} | {row['min_layer']} | "
                f"{fmt(row['min_layer_rsa'])} | {row['max_layer']} | {fmt(row['max_layer_rsa'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--removal-basis",
        choices=["all_layer_escape", "xlmr_resource"],
        default="all_layer_escape",
    )
    parser.add_argument(
        "--output-prefix",
        default="",
        help="Prefix for generated result filenames, e.g. resource_.",
    )
    parser.add_argument(
        "--extra-excluded-languages",
        default="",
        help="Comma-separated language names to fixed-exclude in addition to Basque.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_base_excluded([x.strip() for x in args.extra_excluded_languages.split(",") if x.strip()])
    os.makedirs(OUT_DIR, exist_ok=True)
    transfers = read_transfers()
    tbls = {name: (*load_tbls(paths["similarity"]), load_escape(paths["escape"])) for name, paths in TBLS_SETTINGS.items()}
    baselines = {name: load_layered(path) for name, path in BASELINES.items()}
    escapes = {name: payload[2] for name, payload in tbls.items()}
    if args.removal_basis == "all_layer_escape":
        removal_order = all_layer_removal_order(escapes["TBLS-all-layers"])
        removal_order_name = "all_layer_escape_removal_order"
        removal_label = "lowest all-layer escape-noise"
    else:
        removal_order = xlmr_low_resource_order()
        removal_order_name = "xlmr_low_resource_removal_order"
        removal_label = "lowest-resource"

    escape_rows = escape_rank_rsa_rows(escapes)
    rows = build_result_rows(transfers, tbls, baselines, removal_order)
    comparison = setting_comparison_rows(rows)
    better_setting = choose_better_setting(comparison)

    all_fields = [
        "removal_setting", "task", "removed_low_escape_k", "removed_low_escape_languages",
        "target_excluded_languages", "source_excluded_languages", "remaining_source_codes",
        "remaining_source_names", "method", "method_type", "rsa", "mean_layer_rsa",
        "median_source_rsa", "min_layer", "min_layer_rsa", "max_layer", "max_layer_rsa",
        "num_sources", "per_layer_rsa_json",
    ]
    prefix = args.output_prefix
    write_csv(os.path.join(OUT_DIR, f"{prefix}topk_removal_all_methods.csv"), rows, all_fields)
    write_csv(
        os.path.join(OUT_DIR, f"{prefix}escape_noise_rank_rsa.csv"),
        escape_rows,
        ["left_setting", "right_setting", "num_languages", "escape_rank_spearman"],
    )
    write_csv(
        os.path.join(OUT_DIR, f"{prefix}removal_setting_comparison.csv"),
        comparison,
        [
            "removal_setting", "mean_best_tbls_minus_best_baseline",
            "median_best_tbls_minus_best_baseline", "positive_task_k_count",
            "total_task_k_count", "best_margin", "best_margin_task", "best_margin_k",
            "best_margin_tbls_method", "best_margin_best_baseline", "best_margin_tbls_rsa",
            "best_margin_baseline_rsa", "earliest_positive_task", "earliest_positive_k",
            "earliest_positive_tbls_method", "earliest_positive_margin",
        ],
    )
    with open(os.path.join(OUT_DIR, f"{prefix}{removal_order_name}.json"), "w", encoding="utf-8") as f:
        json.dump(removal_order, f, ensure_ascii=False, indent=2)

    for task in TASKS:
        plot_task_svg(
            rows,
            task,
            better_setting,
            removal_label,
            os.path.join(OUT_DIR, f"{prefix}plot_{task}_{better_setting}.svg"),
        )

    summary = markdown_summary(rows, comparison, escape_rows, better_setting, removal_label)
    with open(os.path.join(OUT_DIR, f"{prefix}summary_revised.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
