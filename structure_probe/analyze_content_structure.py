"""Aggregate content/function-word perturbation probes across models.

The raw probe files store, for each model, perturbation records at several
fractions of each language's escape noise. This script converts those raw JSON
records into one compact CSV for downstream analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _iter_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    meta = data.get("meta", {})
    model = meta.get("model") or path.parent.name
    records = data.get("records", {})

    for mult_label, by_language in records.items():
        for language, entries in by_language.items():
            for entry in entries:
                prompt_level = entry.get("prompt_level", {})
                yield {
                    "source_file": str(path),
                    "model": model,
                    "language": language,
                    "sigma_multiplier": mult_label,
                    "escape_noise": entry.get("escape_noise"),
                    "sigma_noisy": entry.get("sigma_noisy"),
                    "ratio_content": prompt_level.get("ratio_content"),
                    "ratio_function": prompt_level.get("ratio_function"),
                    "content_edits": prompt_level.get("content_edits"),
                    "function_edits": prompt_level.get("function_edits"),
                    "other_edits": prompt_level.get("other_edits"),
                    "total_content_function_edits": prompt_level.get("denominator"),
                }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=str(Path(__file__).resolve().parent / "raw"))
    parser.add_argument("--out-csv", default=str(Path(__file__).resolve().parent / "results" / "content_structure_probe.csv"))
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    rows = []
    for path in sorted(raw_dir.glob("*_story/a3_records*.json")):
        rows.extend(_iter_rows(path))

    fieldnames = [
        "source_file",
        "model",
        "language",
        "sigma_multiplier",
        "escape_noise",
        "sigma_noisy",
        "ratio_content",
        "ratio_function",
        "content_edits",
        "function_edits",
        "other_edits",
        "total_content_function_edits",
    ]
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}
    for row in rows:
        key = (row["model"], row["language"])
        grouped.setdefault(key, []).append(row)
    summary_path = out.with_name(out.stem + "_by_language.csv")
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "language",
                "n_records",
                "mean_ratio_content",
                "mean_ratio_function",
            ],
        )
        writer.writeheader()
        for (model, language), items in sorted(grouped.items()):
            content = [_as_float(x["ratio_content"]) for x in items]
            function = [_as_float(x["ratio_function"]) for x in items]
            content = [x for x in content if x is not None]
            function = [x for x in function if x is not None]
            writer.writerow(
                {
                    "model": model,
                    "language": language,
                    "n_records": len(items),
                    "mean_ratio_content": mean(content) if content else "",
                    "mean_ratio_function": mean(function) if function else "",
                }
            )

    print(f"Wrote {len(rows)} records to {out}")
    print(f"Wrote language summary to {summary_path}")


if __name__ == "__main__":
    main()
