"""Compute ANC language similarity matrices on FLORES/Tatoeba.

ANC (Average Neuron-Wise Correlation) is computed online from sentence-level
pooled representations. The script does not save per-sentence hidden states.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from itertools import combinations
from typing import List, Sequence, Tuple

import numpy as np
import torch

from revision.exp3_centroid_centered.compute_centroid_centered_similarity import (
    LANGUAGE_ORDER,
    MODEL_SPECS,
    RawColumn,
    atomic_save_json,
    atomic_save_npz,
    combine_raw_to_languages,
    extract_sentence_reps,
    load_dataset_columns,
    load_model_and_tokenizer,
)


def write_matrix_csv(path: str, languages: Sequence[str], mat: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["language"] + list(languages))
        for lang, row in zip(languages, mat):
            writer.writerow([lang] + [f"{float(v):.10g}" for v in row])


def batch_raw_texts_chunk(ds, raw_cols: Sequence[RawColumn], start: int, end: int) -> List[str]:
    texts: List[str] = []
    for sent_idx in range(start, end):
        row = ds[sent_idx]
        for rc in raw_cols:
            text = row[rc.column]
            texts.append(text if isinstance(text, str) else "")
    return texts


def combine_raw_chunk_to_languages(
    raw_reps: np.ndarray,
    raw_cols: Sequence[RawColumn],
    num_langs: int,
    chunk_size: int,
) -> np.ndarray:
    """Convert flattened raw-column reps to [sentences, languages, layers, dim]."""
    raw_reps = raw_reps.reshape(chunk_size, len(raw_cols), raw_reps.shape[1], raw_reps.shape[2])
    out = []
    for sent_idx in range(chunk_size):
        out.append(combine_raw_to_languages(raw_reps[sent_idx], raw_cols, num_langs))
    return np.stack(out, axis=0).astype(np.float32)


def upper_pair_indices(num_langs: int) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    pairs = list(combinations(range(num_langs), 2))
    return (
        np.asarray([i for i, _ in pairs], dtype=np.int64),
        np.asarray([j for _, j in pairs], dtype=np.int64),
        pairs,
    )


def compute(model_key: str, args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    spec = MODEL_SPECS[model_key]
    out_dir = os.path.join(args.out_root, model_key)
    os.makedirs(out_dir, exist_ok=True)

    languages = LANGUAGE_ORDER
    ds, raw_cols, label_to_codes = load_dataset_columns(args, languages)
    total_sentences = len(ds) if args.max_sentences <= 0 else min(len(ds), args.max_sentences)
    batch_size = args.batch_size or int(spec["default_batch_size"])
    sentence_chunk_size = max(1, int(args.sentence_chunk_size))

    tokenizer, model = load_model_and_tokenizer(model_key)

    probe_texts = batch_raw_texts_chunk(ds, raw_cols, 0, 1)
    probe_raw = extract_sentence_reps(model_key, tokenizer, model, probe_texts, batch_size, args.max_length)
    probe_lang = combine_raw_to_languages(probe_raw, raw_cols, len(languages))
    num_layers = probe_lang.shape[1]
    hidden_dim = probe_lang.shape[2]
    print(
        f"[Model] layers={num_layers}, hidden_dim={hidden_dim}, "
        f"batch_size={batch_size}, sentence_chunk_size={sentence_chunk_size}"
    )

    meta = {
        "experiment": "exp4_anc_similarity",
        "model_key": model_key,
        "model_display": spec["display"],
        "hf_name": spec["hf_name"],
        "model_kind": spec["kind"],
        "representation_side": spec["representation_side"],
        "dataset": args.dataset.upper(),
        "flores_dir": args.flores_dir,
        "flores_split": args.flores_split,
        "tatoeba_dir": args.tatoeba_dir,
        "tatoeba_split": args.tatoeba_split,
        "num_sentences": total_sentences,
        "languages": languages,
        "label_to_codes": label_to_codes,
        "raw_columns": [rc.__dict__ for rc in raw_cols],
        "pooling": "mean over non-padding tokens",
        "layers": list(range(1, num_layers + 1)),
        "hidden_dim": hidden_dim,
        "max_length": args.max_length,
        "sentence_chunk_size": sentence_chunk_size,
        "tatoeba_note": "Tatoeba samples are random per language, not parallel aligned." if args.dataset.lower() == "tatoeba" else None,
        "statistic": "Average Neuron-Wise Correlation (mean absolute Pearson correlation over hidden dimensions)",
        "mT5_setting": "decoder hidden states only" if model_key == "mt5" else None,
    }
    atomic_save_json(os.path.join(out_dir, "metadata.json"), meta)

    pair_i, pair_j, pairs = upper_pair_indices(len(languages))
    num_pairs = len(pairs)

    sums = np.zeros((num_layers, len(languages), hidden_dim), dtype=np.float64)
    sq_sums = np.zeros((num_layers, len(languages), hidden_dim), dtype=np.float64)
    pair_cross_sums = np.zeros((num_pairs, num_layers, hidden_dim), dtype=np.float64)

    processed = 0
    for start in range(0, total_sentences, sentence_chunk_size):
        end = min(start + sentence_chunk_size, total_sentences)
        actual_chunk = end - start
        texts = batch_raw_texts_chunk(ds, raw_cols, start, end)
        raw_reps = extract_sentence_reps(model_key, tokenizer, model, texts, batch_size, args.max_length)
        lang_reps = combine_raw_chunk_to_languages(raw_reps, raw_cols, len(languages), actual_chunk)

        reps = np.transpose(lang_reps, (0, 2, 1, 3)).astype(np.float64, copy=False)

        sums += reps.sum(axis=0)
        sq_sums += np.square(reps).sum(axis=0)
        for layer_idx in range(num_layers):

            cross = np.einsum("bid,bjd->ijd", reps[:, layer_idx, :, :], reps[:, layer_idx, :, :], optimize=True)
            pair_cross_sums[:, layer_idx, :] += cross[pair_i, pair_j, :]

        processed = end
        if processed % args.log_every == 0 or processed == total_sentences:
            print(f"[ANC] processed {processed}/{total_sentences}")

    n = float(total_sentences)
    anc = np.eye(len(languages), dtype=np.float32)[None, :, :].repeat(num_layers, axis=0)
    for pair_idx, (i, j) in enumerate(pairs):
        numerator = n * pair_cross_sums[pair_idx] - sums[:, i, :] * sums[:, j, :]
        denom_i = n * sq_sums[:, i, :] - np.square(sums[:, i, :])
        denom_j = n * sq_sums[:, j, :] - np.square(sums[:, j, :])
        denom = np.sqrt(np.maximum(denom_i, 0.0) * np.maximum(denom_j, 0.0))
        corr = np.divide(numerator, denom, out=np.zeros_like(numerator), where=denom > args.eps)
        corr = np.clip(corr, -1.0, 1.0)
        value = np.mean(np.abs(corr), axis=1).astype(np.float32)
        anc[:, i, j] = value
        anc[:, j, i] = value

    atomic_save_npz(
        os.path.join(out_dir, "anc_similarity.npz"),
        similarity=anc,
        languages=np.array(languages),
        layers=np.arange(1, num_layers + 1),
    )

    readable_dir = os.path.join(out_dir, "matrices_csv")
    os.makedirs(readable_dir, exist_ok=True)
    for layer_idx in range(num_layers):
        write_matrix_csv(
            os.path.join(readable_dir, f"layer_{layer_idx + 1:02d}_anc_similarity.csv"),
            languages,
            anc[layer_idx],
        )

    atomic_save_json(
        os.path.join(out_dir, "progress.json"),
        {
            "status": "done",
            "processed_sentences": processed,
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "num_languages": len(languages),
            "num_pairs": num_pairs,
        },
    )
    print(f"[Done] Wrote ANC matrices to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS))
    parser.add_argument("--dataset", choices=["flores", "tatoeba"], default="flores")
    parser.add_argument("--flores-dir", default="revision/data/flores")
    parser.add_argument("--flores-split", default="flores_all_dev")
    parser.add_argument("--tatoeba-dir", default="revision/data/tatoeba")
    parser.add_argument("--tatoeba-split", default="tatoeba_45_2000_seed13")
    parser.add_argument("--out-root", default="revision/results/exp4_anc")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--sentence-chunk-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-sentences", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compute(args.model, args)


if __name__ == "__main__":
    main()
