"""Compute XLM-R layer-wise REP language similarity for Exp6 languages.

REP here follows the paper's representation baseline: for aligned FLORES
sentences, mean-pool each sentence representation, compute pairwise cosine
similarity between languages for the same sentence, then average over
sentences. The output is a layer-wise language similarity matrix.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from revision.compute_centroid_centered_similarity import RawColumn, mean_pool
from revision.exp6_transfer.train_xlmr_task import LANGUAGES, SOURCE_ORDER
from utils.common45 import LANG_CODE_TO_LID_LABEL


LANGUAGE_ORDER_45 = [
    "English",
    "German",
    "Danish",
    "Swedish",
    "Afrikaans",
    "French",
    "Italian",
    "Spanish",
    "Portuguese",
    "Romanian",
    "Russian",
    "Ukrainian",
    "Belarusian",
    "Bulgarian",
    "Polish",
    "Greek",
    "Lithuanian",
    "Latvian",
    "Hindi",
    "Marathi",
    "Bengali",
    "Persian",
    "Finnish",
    "Hungarian",
    "Estonian",
    "Turkish",
    "Azerbaijani",
    "Uzbek",
    "Kazakh",
    "Kyrgyz",
    "Arabic",
    "Indonesian",
    "Malay",
    "Javanese",
    "Malayalam",
    "Chinese",
    "Burmese",
    "Japanese",
    "Korean",
    "Thai",
    "Mongolian",
    "Vietnamese",
    "Swahili",
    "Yoruba",
    "Basque",
]


def atomic_save_npz(path: str, **arrays) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_columns(flores_path: str, languages: Sequence[str]):
    ds = load_from_disk(flores_path)
    sentence_cols = [c for c in ds.column_names if c.startswith("sentence_")]
    clean_to_orig = {c.replace("sentence_", ""): c for c in sentence_cols}

    label_to_codes: Dict[str, List[str]] = {lang: [] for lang in languages}
    for code, label in LANG_CODE_TO_LID_LABEL.items():
        if label in label_to_codes and code in clean_to_orig:
            label_to_codes[label].append(code)

    raw_cols: List[RawColumn] = []
    missing: List[str] = []
    for lang_idx, lang in enumerate(languages):
        codes = label_to_codes.get(lang, [])
        if not codes:
            missing.append(lang)
            continue
        for code in codes:
            raw_cols.append(RawColumn(language=lang, code=code, column=clean_to_orig[code], lang_index=lang_idx))
    if missing:
        raise RuntimeError(f"Missing FLORES columns for: {missing}")
    return ds, raw_cols, label_to_codes


def combine_raw_batch(raw_reps: np.ndarray, raw_cols: Sequence[RawColumn], num_langs: int) -> np.ndarray:
    """Average raw FLORES columns into canonical languages.

    raw_reps shape: [batch, raw_columns, layers, dim]
    returns: [batch, languages, layers, dim]
    """
    batch, _, layers, dim = raw_reps.shape
    sums = np.zeros((batch, num_langs, layers, dim), dtype=np.float32)
    counts = np.zeros((num_langs,), dtype=np.float32)
    for raw_idx, rc in enumerate(raw_cols):
        sums[:, rc.lang_index] += raw_reps[:, raw_idx]
        counts[rc.lang_index] += 1.0
    counts = np.maximum(counts, 1.0)
    return sums / counts[None, :, None, None]


@torch.no_grad()
def extract_xlmr(tokenizer, model, texts: Sequence[str], batch_size: int, max_length: int) -> np.ndarray:
    chunks: List[np.ndarray] = []
    device = next(model.parameters()).device
    for start in range(0, len(texts), batch_size):
        sub = list(texts[start : start + batch_size])
        enc = tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True, return_dict=True)
        pooled = [mean_pool(h, enc["attention_mask"]) for h in out.hidden_states[1:]]
        reps = torch.stack(pooled, dim=1).float().cpu().numpy()
        chunks.append(reps)
        del enc, out, pooled, reps
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0)


def compute(args: argparse.Namespace) -> None:
    if args.language_set == "source12":
        language_names = [LANGUAGES[code]["name"] for code in SOURCE_ORDER]
        language_codes = list(SOURCE_ORDER)
    else:
        language_names = list(LANGUAGE_ORDER_45)
        language_codes = [name.lower().replace(" ", "_") for name in language_names]
    ds, raw_cols, label_to_codes = load_columns(args.flores_path, language_names)
    total = len(ds) if args.max_sentences <= 0 else min(len(ds), args.max_sentences)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModel.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
    )
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()

    probe_texts = [ds[0][rc.column] for rc in raw_cols]
    probe = extract_xlmr(tokenizer, model, probe_texts, args.batch_size, args.max_length)
    num_layers = probe.shape[1]
    num_langs = len(language_names)
    sums = np.zeros((num_layers, num_langs, num_langs), dtype=np.float64)
    processed = 0

    for start in range(0, total, args.sentence_batch_size):
        end = min(total, start + args.sentence_batch_size)
        texts: List[str] = []
        for sent_idx in range(start, end):
            row = ds[sent_idx]
            texts.extend([row[rc.column] if isinstance(row[rc.column], str) else "" for rc in raw_cols])
        raw = extract_xlmr(tokenizer, model, texts, args.batch_size, args.max_length)
        raw = raw.reshape(end - start, len(raw_cols), num_layers, -1)
        reps = combine_raw_batch(raw, raw_cols, num_langs)

        for b in range(reps.shape[0]):

            layer_reps = np.transpose(reps[b], (1, 0, 2)).astype(np.float64)
            norms = np.linalg.norm(layer_reps, axis=2, keepdims=True)
            normalized = layer_reps / np.maximum(norms, 1e-12)
            sums += np.matmul(normalized, np.transpose(normalized, (0, 2, 1)))
        processed = end
        if processed % args.save_every == 0 or processed == total:
            sim = (sums / float(processed)).astype(np.float32)
            atomic_save_npz(
                args.out_path,
                similarity=sim,
                languages=np.array(language_names),
                language_codes=np.array(language_codes),
                layers=np.arange(1, num_layers + 1),
                processed_sentences=np.array(processed, dtype=np.int64),
            )
            print(f"[REP] processed {processed}/{total}", flush=True)

    meta = {
        "method": "REP",
        "model": args.model_name,
        "dataset": "FLORES dev",
        "flores_path": args.flores_path,
        "language_set": args.language_set,
        "languages": language_names,
        "language_codes": language_codes,
        "label_to_codes": label_to_codes,
        "pooling": "mean over non-padding tokens",
        "similarity": "mean aligned sentence cosine similarity",
        "num_sentences": total,
        "layers": list(range(1, num_layers + 1)),
    }
    atomic_save_json(os.path.splitext(args.out_path)[0] + ".metadata.json", meta)
    print(f"[Done] Saved {args.out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="xlm-roberta-large")
    parser.add_argument("--flores-path", default="revision/data/flores/flores_all_dev")
    parser.add_argument("--out-path", default="revision/results/exp6_transferability/xlmr_rep_similarity_12.npz")
    parser.add_argument("--language-set", choices=["source12", "full45"], default="source12")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sentence-batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-sentences", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    compute(parse_args())


if __name__ == "__main__":
    main()
