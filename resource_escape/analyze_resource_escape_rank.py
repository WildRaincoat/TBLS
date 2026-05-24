"""Compare model-specific training-resource ranks with escape-noise ranks."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parents[2]
RESOURCE_PATH = ROOT / "revision" / "exp12_escape_diagnostics" / "Language-resource.json"
OUT_DIR = ROOT / "revision" / "results" / "exp12_escape_diagnostics"

ESCAPE_PATHS = {
    "mGPT": ROOT / "Models_LPD" / "mGPT" / "flores-st-mc4-45" / "escape_noise_mgpt.json",
    "XLM-R": ROOT / "Models_LPD" / "XLM-L" / "flores45" / "escape_noise_xlmr.json",
    "mT5": ROOT / "Models_LPD" / "mt5" / "flores-st-mc4-45-noisyv3" / "escape_noise_mt5.json",
}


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
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return float("nan")
    aa, bb = zip(*pairs)
    ma = sum(aa) / len(aa)
    mb = sum(bb) / len(bb)
    da = [x - ma for x in aa]
    db = [y - mb for y in bb]
    va = sum(x * x for x in da)
    vb = sum(y * y for y in db)
    if va <= 0.0 or vb <= 0.0:
        return float("nan")
    return sum(x * y for x, y in zip(da, db)) / math.sqrt(va * vb)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return float("nan")
    aa, bb = zip(*pairs)
    return pearson(rankdata(aa), rankdata(bb))


def write_csv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def first_occurrence_ranks(languages: Sequence[str]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for lang in languages:
        if lang not in ranks:
            ranks[lang] = len(ranks) + 1
    return ranks


def main() -> None:
    resource = json.loads(RESOURCE_PATH.read_text(encoding="utf-8"))
    summary_rows = []
    detail_rows = []
    outlier_rows = []

    for model, escape_path in ESCAPE_PATHS.items():
        raw_resource_rank = first_occurrence_ranks(resource[model])
        escape = {str(k): float(v) for k, v in json.loads(escape_path.read_text(encoding="utf-8")).items()}
        resource_order = [lang for lang in resource[model] if lang in escape]
        deduped_order = []
        seen = set()
        for lang in resource_order:
            if lang not in seen:
                seen.add(lang)
                deduped_order.append(lang)
        resource_rank = {lang: i + 1 for i, lang in enumerate(deduped_order)}
        languages = sorted(set(resource_rank) & set(escape))
        escape_sorted = sorted(languages, key=lambda lang: escape[lang])
        escape_rank = {lang: i + 1 for i, lang in enumerate(escape_sorted)}
        n = len(languages)

        r_resource = [float(resource_rank[lang]) for lang in languages]
        r_escape = [float(escape_rank[lang]) for lang in languages]
        rho = spearman(r_resource, r_escape)

        summary_rows.append({
            "model": model,
            "num_languages": n,
            "num_resource_languages_raw": len(resource[model]),
            "num_duplicate_or_missing_resource_entries": len(resource[model]) - n,
            "resource_rank_direction": "1=most training resource",
            "escape_rank_direction": "1=lowest escape noise",
            "spearman_resource_rank_vs_escape_rank": rho,
            "escape_path": str(escape_path.relative_to(ROOT)),
            "resource_path": str(RESOURCE_PATH.relative_to(ROOT)),
        })

        rows_for_model = []
        for lang in languages:
            rr = resource_rank[lang]
            er = escape_rank[lang]
            if n > 1:
                resource_pct = (rr - 1.0) / (n - 1.0)
                escape_pct = (er - 1.0) / (n - 1.0)
            else:
                resource_pct = float("nan")
                escape_pct = float("nan")
            diff = escape_pct - resource_pct
            row = {
                "model": model,
                "language": lang,
                "resource_rank": rr,
                "escape_rank_low_to_high": er,
                "escape_noise": escape[lang],
                "resource_percentile_low_means_more_resource": resource_pct,
                "escape_percentile_low_means_lower_escape": escape_pct,
                "escape_minus_resource_percentile": diff,
                "abs_percentile_gap": abs(diff),
            }
            rows_for_model.append(row)
            detail_rows.append(row)

        for rank, row in enumerate(sorted(rows_for_model, key=lambda r: r["abs_percentile_gap"], reverse=True)[:10], start=1):
            outlier = dict(row)
            outlier["outlier_rank"] = rank
            outlier_rows.append(outlier)

    write_csv(
        OUT_DIR / "resource_escape_rank_spearman.csv",
        summary_rows,
        [
            "model",
            "num_languages",
            "num_resource_languages_raw",
            "num_duplicate_or_missing_resource_entries",
            "resource_rank_direction",
            "escape_rank_direction",
            "spearman_resource_rank_vs_escape_rank",
            "escape_path",
            "resource_path",
        ],
    )
    write_csv(
        OUT_DIR / "resource_escape_rank_by_language.csv",
        detail_rows,
        [
            "model",
            "language",
            "resource_rank",
            "escape_rank_low_to_high",
            "escape_noise",
            "resource_percentile_low_means_more_resource",
            "escape_percentile_low_means_lower_escape",
            "escape_minus_resource_percentile",
            "abs_percentile_gap",
        ],
    )
    write_csv(
        OUT_DIR / "resource_escape_rank_top10_outliers.csv",
        outlier_rows,
        [
            "model",
            "outlier_rank",
            "language",
            "resource_rank",
            "escape_rank_low_to_high",
            "escape_noise",
            "resource_percentile_low_means_more_resource",
            "escape_percentile_low_means_lower_escape",
            "escape_minus_resource_percentile",
            "abs_percentile_gap",
        ],
    )

    print("| Model | n | Spearman(resource rank, escape rank) |")
    print("|---|---:|---:|")
    for row in summary_rows:
        print(f"| {row['model']} | {row['num_languages']} | {float(row['spearman_resource_rank_vs_escape_rank']):.4f} |")

    print("\nTop-10 outliers saved to:")
    print(OUT_DIR / "resource_escape_rank_top10_outliers.csv")


if __name__ == "__main__":
    main()
