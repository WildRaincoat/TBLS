"""Exp12: escape-noise diagnostics.

This script reads cached TBLS language_similarity_*.json files and analyzes
escape noise as a language-level stability signal.  It does not run model
inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Iterable, Sequence


PAPER_45_RUNS = {
    "mGPT-FLORES": "Models_LPD/mGPT/flores-st-mc4-45/language_similarity_mgpt_switchN2.json",
    "mGPT-TATOEBA": "Models_LPD/mGPT/tatoeba-st-mc4-45/language_similarity_mgpt_switchN2.json",
    "mT5-FLORES": "Models_LPD/mt5/flores-st-mc4-45/language_similarity_mt5.json",
    "mT5-TATOEBA": "Models_LPD/mt5/tatoeba-st-mc4-45/language_similarity_mt5.json",
    "XLM-R-FLORES": "Models_LPD/XLM-L/flores45/language_similarity_xlmr.json",
    "XLM-R-TATOEBA": "Models_LPD/XLM-L/tatoeba45/language_similarity_xlmr.json",
    "Qwen3-FLORES": "Models_LPD/Qwen3/Flores45/language_similarity_qwen.json",
    "Qwen3-TATOEBA": "Models_LPD/Qwen3/tatoeba45/language_similarity_qwen.json",
    "Apertus-FLORES": "Models_LPD/Apertus/Flores45/language_similarity_apertus.json",
    "Apertus-TATOEBA": "Models_LPD/Apertus/Tatoeba45/language_similarity_apertus.json",
}


MGPT_FIGURE1_TOKEN_RANK_ORDER = [
    "English",
    "Russian",
    "German",
    "Spanish",
    "French",
    "Italian",
    "Portuguese",
    "Turkish",
    "Vietnamese",
    "Japanese",
    "Romanian",
    "Polish",
    "Swedish",
    "Hungarian",
    "Ukrainian",
    "Danish",
    "Indonesian",
    "Chinese",
    "Bulgarian",
    "Belarusian",
    "Persian",
    "Hindi",
    "Korean",
    "Arabic",
    "Basque",
    "Malay",
    "Finnish",
    "Greek",
    "Thai",
    "Lithuanian",
    "Kyrgyz",
    "Swahili",
    "Marathi",
    "Burmese",
    "Uzbek",
    "Latvian",
    "Bengali",
    "Azerbaijani",
    "Kazakh",
    "Malayalam",
    "Afrikaans",
    "Mongolian",
    "Yoruba",
]


def resource_bins() -> dict[str, str]:
    out = {}
    for rank, lang in enumerate(MGPT_FIGURE1_TOKEN_RANK_ORDER, start=1):
        if rank <= 15:
            out[lang] = "high"
        elif rank <= 29:
            out[lang] = "mid"
        else:
            out[lang] = "low"
    return out


RESOURCE_RANK = {"low": 1.0, "mid": 2.0, "high": 3.0}
BIN_ORDER = ["low", "mid", "high"]


def read_json(path: Path) -> dict:
    return json.load(path.open("r", encoding="utf-8"))


def write_csv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def rankdata(values: Sequence[float]) -> list[float]:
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
    if len(a) != len(b) or len(a) < 3:
        return float("nan")
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    da = [x - ma for x in a]
    db = [y - mb for y in b]
    va = sum(x * x for x in da)
    vb = sum(y * y for y in db)
    if va <= 0 or vb <= 0:
        return float("nan")
    return sum(x * y for x, y in zip(da, db)) / math.sqrt(va * vb)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return float("nan")
    aa, bb = zip(*pairs)
    return pearson(rankdata(aa), rankdata(bb))


def fmt(v: float) -> str:
    if not math.isfinite(float(v)):
        return "nan"
    return f"{float(v):.3f}"


def percentile_ranks(values: dict[str, float]) -> dict[str, float]:
    langs = sorted(values)
    ranks = rankdata([values[l] for l in langs])
    n = len(langs)
    if n <= 1:
        return {l: float("nan") for l in langs}
    return {lang: (rank - 1.0) / (n - 1.0) for lang, rank in zip(langs, ranks)}


def split_run_id(run_id: str) -> tuple[str, str]:
    for suffix in ("-FLORES", "-TATOEBA"):
        if run_id.endswith(suffix):
            return run_id[: -len(suffix)], suffix[1:]
    return run_id, "unknown"


def load_escape_rows(root: Path) -> tuple[list[dict], dict[str, dict[str, float]], dict[str, dict]]:
    bins = resource_bins()
    rows = []
    per_run = {}
    meta_by_run = {}
    for run_id, rel in PAPER_45_RUNS.items():
        path = root / rel
        obj = read_json(path)
        escape = {str(k): float(v) for k, v in obj.get("escape_sigma", {}).items() if v is not None}
        sigma_grid = [float(x) for x in obj.get("sigma_grid", [])]
        first_sigma = min(sigma_grid) if sigma_grid else float("nan")
        max_sigma = max(sigma_grid) if sigma_grid else float("nan")
        pct = percentile_ranks(escape)
        sorted_vals = sorted(escape.values())
        n = len(sorted_vals)
        low_cut = sorted_vals[max(0, math.ceil(0.10 * n) - 1)]
        high_cut = sorted_vals[min(n - 1, math.floor(0.90 * n))]
        model, corpus = split_run_id(run_id)
        per_run[run_id] = escape
        meta_by_run[run_id] = {
            "model": model,
            "corpus": corpus,
            "first_sigma": first_sigma,
            "max_sigma": max_sigma,
            "low_cut": low_cut,
            "high_cut": high_cut,
        }
        for lang, value in sorted(escape.items()):
            rows.append({
                "run_id": run_id,
                "model": model,
                "corpus": corpus,
                "language": lang,
                "resource_bin": bins.get(lang, "excluded"),
                "escape_noise": value,
                "escape_percentile": pct[lang],
                "first_sigma": first_sigma,
                "max_sigma": max_sigma,
                "near_zero_escape": int(value <= first_sigma + 1e-12),
                "bottom_10pct_escape": int(value <= low_cut + 1e-12),
                "top_10pct_escape": int(value >= high_cut - 1e-12),
                "ceiling_escape": int(value >= max_sigma - 1e-12),
            })
    return rows, per_run, meta_by_run


def summarize_resource(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["resource_bin"] == "excluded":
            continue
        grouped[(row["run_id"], row["model"], row["corpus"], row["resource_bin"])].append(row)
    out = []
    for (run_id, model, corpus, bin_name), items in sorted(grouped.items()):
        vals = [float(x["escape_noise"]) for x in items]
        pct = [float(x["escape_percentile"]) for x in items]
        out.append({
            "run_id": run_id,
            "model": model,
            "corpus": corpus,
            "resource_bin": bin_name,
            "n": len(items),
            "mean_escape_noise": mean(vals),
            "median_escape_noise": median(vals),
            "std_escape_noise": pstdev(vals) if len(vals) > 1 else 0.0,
            "mean_escape_percentile": mean(pct),
            "median_escape_percentile": median(pct),
            "near_zero_count": sum(int(x["near_zero_escape"]) for x in items),
            "bottom_10pct_count": sum(int(x["bottom_10pct_escape"]) for x in items),
            "top_10pct_count": sum(int(x["top_10pct_escape"]) for x in items),
            "ceiling_count": sum(int(x["ceiling_escape"]) for x in items),
        })
    return out


def resource_correlations(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["resource_bin"] == "excluded":
            continue
        grouped[(row["run_id"], row["model"], row["corpus"])].append(row)
    out = []
    for (run_id, model, corpus), items in sorted(grouped.items()):
        x = [RESOURCE_RANK[x["resource_bin"]] for x in items]
        raw = [float(x["escape_noise"]) for x in items]
        pct = [float(x["escape_percentile"]) for x in items]
        out.append({
            "run_id": run_id,
            "model": model,
            "corpus": corpus,
            "n": len(items),
            "spearman_resource_vs_escape_noise": spearman(x, raw),
            "pearson_resource_vs_escape_noise": pearson(x, raw),
            "spearman_resource_vs_escape_percentile": spearman(x, pct),
            "pearson_resource_vs_escape_percentile": pearson(x, pct),
        })
    return out


def rank_consistency(per_run: dict[str, dict[str, float]]) -> tuple[list[dict], list[dict]]:
    pair_rows = []
    for a, b in combinations(sorted(per_run), 2):
        langs = sorted(set(per_run[a]) & set(per_run[b]))
        x = [per_run[a][l] for l in langs]
        y = [per_run[b][l] for l in langs]
        model_a, corpus_a = split_run_id(a)
        model_b, corpus_b = split_run_id(b)
        pair_rows.append({
            "run_a": a,
            "run_b": b,
            "model_a": model_a,
            "corpus_a": corpus_a,
            "model_b": model_b,
            "corpus_b": corpus_b,
            "n": len(langs),
            "spearman_escape_rank": spearman(x, y),
            "pearson_escape_noise": pearson(x, y),
        })

    bins = resource_bins()
    pct_by_run = {run: percentile_ranks(vals) for run, vals in per_run.items()}
    lang_rows = []
    all_langs = sorted(set().union(*(set(v) for v in per_run.values())))
    for lang in all_langs:
        vals = [per_run[run][lang] for run in sorted(per_run) if lang in per_run[run]]
        pcts = [pct_by_run[run][lang] for run in sorted(per_run) if lang in pct_by_run[run]]
        bottom_count = 0
        top_count = 0
        for run, run_vals in per_run.items():
            if lang not in run_vals:
                continue
            sorted_vals = sorted(run_vals.values())
            n = len(sorted_vals)
            low_cut = sorted_vals[max(0, math.ceil(0.10 * n) - 1)]
            high_cut = sorted_vals[min(n - 1, math.floor(0.90 * n))]
            bottom_count += int(run_vals[lang] <= low_cut + 1e-12)
            top_count += int(run_vals[lang] >= high_cut - 1e-12)
        lang_rows.append({
            "language": lang,
            "resource_bin": bins.get(lang, "excluded"),
            "num_runs": len(vals),
            "mean_escape_noise": mean(vals) if vals else float("nan"),
            "mean_escape_percentile": mean(pcts) if pcts else float("nan"),
            "median_escape_percentile": median(pcts) if pcts else float("nan"),
            "bottom_10pct_count": bottom_count,
            "top_10pct_count": top_count,
        })
    return pair_rows, sorted(lang_rows, key=lambda r: (float(r["mean_escape_percentile"]), r["language"]))


def same_model_corpus_consistency(pair_rows: list[dict], per_run: dict[str, dict[str, float]]) -> list[dict]:
    rows = []
    for row in pair_rows:
        if row["model_a"] != row["model_b"]:
            continue
        if {row["corpus_a"], row["corpus_b"]} != {"FLORES", "TATOEBA"}:
            continue
        run_flores = row["run_a"] if row["corpus_a"] == "FLORES" else row["run_b"]
        run_tatoeba = row["run_b"] if row["corpus_b"] == "TATOEBA" else row["run_a"]
        flores = per_run[run_flores]
        tatoeba = per_run[run_tatoeba]
        langs = sorted(set(flores) & set(tatoeba))
        exact_equal_count = sum(int(flores[l] == tatoeba[l]) for l in langs)
        rows.append({
            "model": row["model_a"],
            "run_flores": run_flores,
            "run_tatoeba": run_tatoeba,
            "n": row["n"],
            "spearman_escape_rank": row["spearman_escape_rank"],
            "pearson_escape_noise": row["pearson_escape_noise"],
            "exact_equal_count": exact_equal_count,
            "exact_equal_fraction": exact_equal_count / len(langs) if langs else float("nan"),
            "all_escape_values_identical": int(exact_equal_count == len(langs)),
        })
    return sorted(rows, key=lambda r: r["model"])


def plot_resource_box(rows: list[dict], out_path: Path) -> None:
    run_ids = sorted({r["run_id"] for r in rows})
    colors = {"low": "#4C78A8", "mid": "#F58518", "high": "#54A24B"}
    width, height = 1320, 620
    margin_l, margin_t = 70, 55
    panel_w, panel_h = 240, 220
    gap_x, gap_y = 18, 55

    def q(vals: list[float], p: float) -> float:
        vals = sorted(vals)
        if not vals:
            return float("nan")
        pos = (len(vals) - 1) * p
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return vals[lo]
        return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)

    def y(panel_y: float, v: float) -> float:
        return panel_y + panel_h - v * panel_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="660" y="28" text-anchor="middle" font-family="Arial" font-size="18">Escape Noise by Resource Bin</text>',
    ]
    for idx, run_id in enumerate(run_ids):
        col = idx % 5
        row = idx // 5
        x0 = margin_l + col * (panel_w + gap_x)
        y0 = margin_t + row * (panel_h + gap_y)
        parts.append(f'<text x="{x0 + panel_w/2:.1f}" y="{y0 - 10:.1f}" text-anchor="middle" font-family="Arial" font-size="13">{run_id}</text>')
        for tick in [0, 0.25, 0.5, 0.75, 1.0]:
            yy = y(y0, tick)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + panel_w}" y2="{yy:.1f}" stroke="#dddddd" stroke-width="1"/>')
            if col == 0:
                parts.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:g}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#444"/>')
        items = [r for r in rows if r["run_id"] == run_id and r["resource_bin"] != "excluded"]
        for bi, bin_name in enumerate(BIN_ORDER):
            vals = [float(r["escape_percentile"]) for r in items if r["resource_bin"] == bin_name]
            cx = x0 + 45 + bi * 75
            bw = 34
            if vals:
                vmin, q1, med, q3, vmax = min(vals), q(vals, 0.25), q(vals, 0.5), q(vals, 0.75), max(vals)
                parts.append(f'<line x1="{cx}" y1="{y(y0, vmin):.1f}" x2="{cx}" y2="{y(y0, vmax):.1f}" stroke="#333"/>')
                parts.append(f'<line x1="{cx - bw/3:.1f}" y1="{y(y0, vmin):.1f}" x2="{cx + bw/3:.1f}" y2="{y(y0, vmin):.1f}" stroke="#333"/>')
                parts.append(f'<line x1="{cx - bw/3:.1f}" y1="{y(y0, vmax):.1f}" x2="{cx + bw/3:.1f}" y2="{y(y0, vmax):.1f}" stroke="#333"/>')
                parts.append(f'<rect x="{cx - bw/2:.1f}" y="{y(y0, q3):.1f}" width="{bw}" height="{max(1, y(y0, q1)-y(y0, q3)):.1f}" fill="{colors[bin_name]}" fill-opacity="0.75" stroke="#333"/>')
                parts.append(f'<line x1="{cx - bw/2:.1f}" y1="{y(y0, med):.1f}" x2="{cx + bw/2:.1f}" y2="{y(y0, med):.1f}" stroke="#111" stroke-width="2"/>')
            parts.append(f'<text x="{cx}" y="{y0 + panel_h + 18}" text-anchor="middle" font-family="Arial" font-size="11">{bin_name}</text>')
    parts.append('<text x="20" y="330" transform="rotate(-90 20,330)" text-anchor="middle" font-family="Arial" font-size="13">Escape percentile within run</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def plot_pairwise_heatmap(pair_rows: list[dict], out_path: Path) -> None:
    run_ids = sorted(set([r["run_a"] for r in pair_rows] + [r["run_b"] for r in pair_rows]))
    idx = {r: i for i, r in enumerate(run_ids)}
    mat = [[1.0 if i == j else float("nan") for j in range(len(run_ids))] for i in range(len(run_ids))]
    for row in pair_rows:
        i = idx[row["run_a"]]
        j = idx[row["run_b"]]
        mat[i][j] = mat[j][i] = float(row["spearman_escape_rank"])
    def color(v: float) -> str:

        v = max(-1.0, min(1.0, v))
        if v >= 0:
            t = v
            r = int(245 * (1 - t) + 178 * t)
            g = int(245 * (1 - t) + 24 * t)
            b = int(245 * (1 - t) + 43 * t)
        else:
            t = -v
            r = int(245 * (1 - t) + 33 * t)
            g = int(245 * (1 - t) + 102 * t)
            b = int(245 * (1 - t) + 172 * t)
        return f"#{r:02x}{g:02x}{b:02x}"

    n = len(run_ids)
    cell = 46
    left, top = 170, 55
    width = left + n * cell + 120
    height = top + n * cell + 190
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-family="Arial" font-size="18">Escape-Rank Consistency Across Model-Corpus Runs</text>',
    ]
    for i, run_id in enumerate(run_ids):
        parts.append(f'<text x="{left - 8}" y="{top + i*cell + cell*0.65:.1f}" text-anchor="end" font-family="Arial" font-size="12">{run_id}</text>')
        tx = left + i * cell + cell * 0.5
        ty = top + n * cell + 10
        parts.append(f'<text x="{tx:.1f}" y="{ty:.1f}" transform="rotate(45 {tx:.1f},{ty:.1f})" text-anchor="start" font-family="Arial" font-size="12">{run_id}</text>')
        for j in range(n):
            v = mat[i][j]
            parts.append(f'<rect x="{left + j*cell}" y="{top + i*cell}" width="{cell}" height="{cell}" fill="{color(v)}" stroke="white"/>')
            parts.append(f'<text x="{left + j*cell + cell/2:.1f}" y="{top + i*cell + cell*0.62:.1f}" text-anchor="middle" font-family="Arial" font-size="9" fill="#222">{fmt(v)}</text>')

    lx, ly = left + n * cell + 35, top
    for k in range(101):
        v = 1 - 2 * k / 100
        parts.append(f'<rect x="{lx}" y="{ly + k*2}" width="18" height="2" fill="{color(v)}"/>')
    for label, v in [("1", 1), ("0", 0), ("-1", -1)]:
        yy = ly + (1 - v) / 2 * 200
        parts.append(f'<text x="{lx + 25}" y="{yy + 4:.1f}" font-family="Arial" font-size="11">{label}</text>')
    parts.append(f'<text x="{lx}" y="{ly + 222}" font-family="Arial" font-size="11">Spearman</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_summary(
    path: Path,
    escape_rows: list[dict],
    resource_summary: list[dict],
    resource_corr: list[dict],
    pair_rows: list[dict],
    language_rows: list[dict],
) -> None:
    near_zero = [r for r in escape_rows if int(r["near_zero_escape"])]
    ceiling = [r for r in escape_rows if int(r["ceiling_escape"])]
    corr_vals = [float(r["spearman_resource_vs_escape_percentile"]) for r in resource_corr]
    pair_vals = [float(r["spearman_escape_rank"]) for r in pair_rows]
    bottom = sorted(language_rows, key=lambda r: float(r["mean_escape_percentile"]))[:10]
    top = sorted(language_rows, key=lambda r: float(r["mean_escape_percentile"]), reverse=True)[:10]
    same_model_rows = same_model_corpus_consistency(pair_rows, {

        run_id: {r["language"]: float(r["escape_noise"]) for r in escape_rows if r["run_id"] == run_id}
        for run_id in sorted({r["run_id"] for r in escape_rows})
    })
    identical_models = [r["model"] for r in same_model_rows if int(r["all_escape_values_identical"])]

    lines = [
        "# Exp12 Escape Noise Diagnostics",
        "",
        "This analysis reads cached TBLS outputs and treats escape noise as a language-level stability diagnostic.",
        "",
        "## Main Checks",
        "",
        f"- Runs: {len(set(r['run_id'] for r in escape_rows))} paper-style model-corpus pairs.",
        f"- Languages per run: {len(set(r['language'] for r in escape_rows if r['run_id'] == escape_rows[0]['run_id']))}.",
        "- Resource proxy: mGPT public pretraining token-count rank tertiles, reused from Exp1.",
        f"- Near-zero escape cases (`escape <= first sigma`): {len(near_zero)}.",
        f"- Ceiling escape cases (`escape >= max sigma`): {len(ceiling)}.",
        f"- Mean Spearman(resource rank, escape percentile): {fmt(mean(corr_vals))}; range {fmt(min(corr_vals))} to {fmt(max(corr_vals))}.",
        f"- Mean pairwise Spearman escape-rank consistency: {fmt(mean(pair_vals))}; range {fmt(min(pair_vals))} to {fmt(max(pair_vals))}.",
        f"- Same-model FLORES/Tatoeba escape values are exactly identical for: {', '.join(identical_models) if identical_models else 'none'}.",
        "",
        "## Resource Bin Summary",
        "",
        "| Run | Low mean pct | Mid mean pct | High mean pct | Spearman resource-vs-escape pct |",
        "|---|---:|---:|---:|---:|",
    ]
    by_run_bin = defaultdict(dict)
    for r in resource_summary:
        by_run_bin[r["run_id"]][r["resource_bin"]] = r
    corr_by_run = {r["run_id"]: r for r in resource_corr}
    for run_id in sorted(by_run_bin):
        b = by_run_bin[run_id]
        lines.append(
            f"| {run_id} | {fmt(b['low']['mean_escape_percentile'])} | "
            f"{fmt(b['mid']['mean_escape_percentile'])} | {fmt(b['high']['mean_escape_percentile'])} | "
            f"{fmt(corr_by_run[run_id]['spearman_resource_vs_escape_percentile'])} |"
        )
    lines += [
        "",
        "## FLORES vs Tatoeba Escape Consistency Within Each Model",
        "",
        "| Model | Spearman escape rank | Pearson escape noise | Exact equal count | All identical? |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in same_model_rows:
        lines.append(
            f"| {r['model']} | {fmt(r['spearman_escape_rank'])} | {fmt(r['pearson_escape_noise'])} | "
            f"{r['exact_equal_count']}/{r['n']} | {r['all_escape_values_identical']} |"
        )
    lines += [
        "",
        "## Lowest Average Escape Percentile",
        "",
        "| Language | Resource bin | Mean percentile | Bottom-10% count |",
        "|---|---|---:|---:|",
    ]
    for r in bottom:
        lines.append(f"| {r['language']} | {r['resource_bin']} | {fmt(r['mean_escape_percentile'])} | {r['bottom_10pct_count']} |")
    lines += [
        "",
        "## Highest Average Escape Percentile",
        "",
        "| Language | Resource bin | Mean percentile | Top-10% count |",
        "|---|---|---:|---:|",
    ]
    for r in top:
        lines.append(f"| {r['language']} | {r['resource_bin']} | {fmt(r['mean_escape_percentile'])} | {r['top_10pct_count']} |")
    lines += [
        "",
        "## Interpretation",
        "",
        "Near-zero escape is not observed under the stored sigma grids, so the cached TBLS runs do not show languages that have already escaped at the first perturbation level. Resource effects are positive on average but model-dependent: high-resource languages tend to have larger escape percentiles in several runs, while some runs show weak or negative separation. The same-model FLORES/Tatoeba comparison must be interpreted carefully: for mGPT, mT5, XLM-R, and Qwen3, the stored escape_sigma values are exactly identical across corpora, strongly suggesting that one corpus reused the other's escape noise. Apertus is the only pair with independently different escape values; its rank correlation remains high.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--out-root", default="revision/results/exp12_escape_diagnostics")
    args = parser.parse_args()

    root = Path(args.root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    escape_rows, per_run, _ = load_escape_rows(root)
    resource_summary = summarize_resource(escape_rows)
    resource_corr = resource_correlations(escape_rows)
    pair_rows, language_rows = rank_consistency(per_run)
    same_model_rows = same_model_corpus_consistency(pair_rows, per_run)

    write_csv(out_root / "escape_noise_by_language_run.csv", escape_rows, [
        "run_id", "model", "corpus", "language", "resource_bin", "escape_noise",
        "escape_percentile", "first_sigma", "max_sigma", "near_zero_escape",
        "bottom_10pct_escape", "top_10pct_escape", "ceiling_escape",
    ])
    write_csv(out_root / "escape_resource_summary.csv", resource_summary, [
        "run_id", "model", "corpus", "resource_bin", "n", "mean_escape_noise",
        "median_escape_noise", "std_escape_noise", "mean_escape_percentile",
        "median_escape_percentile", "near_zero_count", "bottom_10pct_count",
        "top_10pct_count", "ceiling_count",
    ])
    write_csv(out_root / "escape_resource_correlations.csv", resource_corr, [
        "run_id", "model", "corpus", "n", "spearman_resource_vs_escape_noise",
        "pearson_resource_vs_escape_noise", "spearman_resource_vs_escape_percentile",
        "pearson_resource_vs_escape_percentile",
    ])
    write_csv(out_root / "escape_rank_consistency.csv", pair_rows, [
        "run_a", "run_b", "model_a", "corpus_a", "model_b", "corpus_b",
        "n", "spearman_escape_rank", "pearson_escape_noise",
    ])
    write_csv(out_root / "escape_flores_tatoeba_consistency.csv", same_model_rows, [
        "model", "run_flores", "run_tatoeba", "n", "spearman_escape_rank", "pearson_escape_noise",
        "exact_equal_count", "exact_equal_fraction", "all_escape_values_identical",
    ])
    write_csv(out_root / "escape_language_average_ranks.csv", language_rows, [
        "language", "resource_bin", "num_runs", "mean_escape_noise",
        "mean_escape_percentile", "median_escape_percentile",
        "bottom_10pct_count", "top_10pct_count",
    ])
    plot_resource_box(escape_rows, out_root / "escape_by_resource_bin.svg")
    plot_pairwise_heatmap(pair_rows, out_root / "escape_rank_consistency_heatmap.svg")
    write_summary(out_root / "summary.md", escape_rows, resource_summary, resource_corr, pair_rows, language_rows)
    print(f"[Done] Exp12 escape diagnostics -> {out_root}")


if __name__ == "__main__":
    main()
