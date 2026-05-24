"""Combine Exp17 per-language shard outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", default="revision/results/exp17_mt5_activation_escape/shards")
    parser.add_argument("--out-dir", default="revision/results/exp17_mt5_activation_escape")
    args = parser.parse_args()

    shards_dir = Path(args.shards_dir)
    out_dir = Path(args.out_dir)
    escape = {}
    baseline_rows = []
    progress_rows = []
    per_sample_rows = []
    summaries = []

    for shard in sorted(p for p in shards_dir.glob("shard_*") if p.is_dir()):
        escape_path = shard / "escape_noise_mt5_activation.json"
        if escape_path.exists():
            with escape_path.open("r", encoding="utf-8") as f:
                for lang, value in json.load(f).items():
                    escape[lang] = value
        for row in read_csv(shard / "baseline_sample_counts.csv"):
            row["shard"] = shard.name
            baseline_rows.append(row)
        for row in read_csv(shard / "stage1_progress.csv"):
            row["shard"] = shard.name
            progress_rows.append(row)
        for row in read_csv(shard / "per_sample_first_confuse.csv"):
            row["shard"] = shard.name
            per_sample_rows.append(row)
        summary_path = shard / "summary.json"
        if summary_path.exists():
            with summary_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)
            summary["shard"] = shard.name
            summaries.append(summary)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "escape_noise_mt5_activation.json").open("w", encoding="utf-8") as f:
        json.dump(dict(sorted(escape.items())), f, ensure_ascii=False, indent=2)
    write_csv(out_dir / "baseline_sample_counts.csv", baseline_rows)
    write_csv(out_dir / "stage1_progress.csv", progress_rows)
    write_csv(out_dir / "per_sample_first_confuse.csv", per_sample_rows)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "num_languages": len(escape),
                "escape_path": str(out_dir / "escape_noise_mt5_activation.json"),
                "num_shards": len(summaries),
                "shards": summaries,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Combined {len(escape)} languages from {len(summaries)} shards into {out_dir}")


if __name__ == "__main__":
    main()
