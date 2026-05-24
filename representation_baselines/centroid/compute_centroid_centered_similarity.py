"""Compute CentroidSim, CenteredSim, and language spread on FLORES/Tatoeba.

This script is designed for Slurm/Singularity execution. It reuses the 45
language set from the TBLS experiments and saves layer-wise matrices for one
model per run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from datasets import Dataset, load_dataset, load_from_disk
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.common45 import LANG_CODE_TO_LID_LABEL, ensure_pad_token


LANGUAGE_ORDER = [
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


MODEL_SPECS = {
    "mgpt": {
        "display": "mGPT",
        "hf_name": "ai-forever/mGPT",
        "kind": "causal",
        "default_batch_size": 16,
        "representation_side": "decoder",
    },
    "xlmr": {
        "display": "XLM-R-LARGE",
        "hf_name": "xlm-roberta-large",
        "kind": "encoder",
        "default_batch_size": 16,
        "representation_side": "encoder",
    },
    "mt5": {
        "display": "mT5-LARGE",
        "hf_name": "google/mt5-large",
        "kind": "seq2seq_decoder",
        "default_batch_size": 8,
        "representation_side": "decoder",
    },
    "qwen3": {
        "display": "Qwen3-8B",
        "hf_name": "Qwen/Qwen3-8B",
        "kind": "causal_auto",
        "default_batch_size": 2,
        "representation_side": "decoder",
    },
    "apertus": {
        "display": "Apertus-8B",
        "hf_name": "swiss-ai/Apertus-8B-2509",
        "kind": "causal_auto",
        "default_batch_size": 2,
        "representation_side": "decoder",
    },
}


@dataclass
class RawColumn:
    language: str
    code: str
    column: str
    lang_index: int


def atomic_save_npz(path: str, **arrays) -> None:
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_save_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def write_matrix_csv(path: str, languages: Sequence[str], mat: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["language"] + list(languages))
        for lang, row in zip(languages, mat):
            writer.writerow([lang] + [f"{float(v):.10g}" for v in row])


def write_spread_csv(path: str, languages: Sequence[str], spread: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "language", "spread"])
        for layer_idx in range(spread.shape[0]):
            for lang_idx, lang in enumerate(languages):
                writer.writerow([layer_idx + 1, lang, f"{float(spread[layer_idx, lang_idx]):.10g}"])


def cosine_matrix(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    xn = x / norms
    out = xn @ xn.T
    out = np.clip(out, -1.0, 1.0)
    return out


def mean_pool(hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    mask = attn_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return summed / denom


def first_parameter_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_flores_from_hf(ds_path: str, codes: Sequence[str]) -> object:
    print("[Data] Local FLORES cache not found; downloading needed configs from facebook/flores")
    data: Dict[str, List[str]] = {}
    expected_len: Optional[int] = None
    for code in codes:
        print(f"[Data] Downloading facebook/flores config={code}, split=dev")
        part = load_dataset("facebook/flores", code, split="dev", trust_remote_code=True)
        sentences = [str(x["sentence"]) for x in part]
        if expected_len is None:
            expected_len = len(sentences)
        elif len(sentences) != expected_len:
            raise RuntimeError(f"FLORES config {code} has length {len(sentences)}, expected {expected_len}")
        data[f"sentence_{code}"] = sentences
    ds = Dataset.from_dict(data)
    os.makedirs(os.path.dirname(ds_path), exist_ok=True)
    print(f"[Data] Saving local FLORES cache to {ds_path}")
    ds.save_to_disk(ds_path)
    return ds


def load_flores_columns(flores_dir: str, split: str, languages: Sequence[str]) -> Tuple[object, List[RawColumn], Dict[str, List[str]]]:
    ds_path = os.path.join(flores_dir, split)
    print(f"[Data] Loading FLORES from {ds_path}")
    needed_codes = [
        code
        for code, label in LANG_CODE_TO_LID_LABEL.items()
        if label in set(languages)
    ]
    if os.path.exists(ds_path):
        ds = load_from_disk(ds_path)
    else:
        ds = build_flores_from_hf(ds_path, needed_codes)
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
        raise RuntimeError(f"Missing FLORES columns for languages: {missing}")

    print(f"[Data] Languages={len(languages)}, raw columns={len(raw_cols)}, sentences={len(ds)}")
    for lang, codes in label_to_codes.items():
        if len(codes) > 1:
            print(f"[Data] Multi-column language: {lang} -> {codes}")
    return ds, raw_cols, label_to_codes


def load_tatoeba_columns(tatoeba_dir: str, split: str, languages: Sequence[str]) -> Tuple[object, List[RawColumn], Dict[str, List[str]]]:
    ds_path = os.path.join(tatoeba_dir, split)
    print(f"[Data] Loading Tatoeba sample cache from {ds_path}")
    if not os.path.exists(ds_path):
        raise RuntimeError(
            f"Missing Tatoeba cache: {ds_path}. "
            "Run revision/prepare_tatoeba_cache.py first."
        )
    ds = load_from_disk(ds_path)
    label_to_codes: Dict[str, List[str]] = {lang: [lang] for lang in languages}
    raw_cols: List[RawColumn] = []
    missing: List[str] = []
    for lang_idx, lang in enumerate(languages):
        col = f"sentence_{lang}"
        if col not in ds.column_names:
            missing.append(lang)
            continue
        raw_cols.append(RawColumn(language=lang, code=lang, column=col, lang_index=lang_idx))
    if missing:
        raise RuntimeError(f"Missing Tatoeba columns for languages: {missing}")
    print(f"[Data] Languages={len(languages)}, raw columns={len(raw_cols)}, sentences={len(ds)}")
    return ds, raw_cols, label_to_codes


def load_dataset_columns(args: argparse.Namespace, languages: Sequence[str]) -> Tuple[object, List[RawColumn], Dict[str, List[str]]]:
    dataset = args.dataset.lower()
    if dataset == "flores":
        return load_flores_columns(args.flores_dir, args.flores_split, languages)
    if dataset == "tatoeba":
        return load_tatoeba_columns(args.tatoeba_dir, args.tatoeba_split, languages)
    raise ValueError(f"Unknown dataset: {args.dataset}")


def batch_raw_texts(ds, raw_cols: Sequence[RawColumn], sent_idx: int) -> List[str]:
    row = ds[sent_idx]
    texts = []
    for rc in raw_cols:
        text = row[rc.column]
        texts.append(text if isinstance(text, str) else "")
    return texts


def batch_raw_texts_chunk(ds, raw_cols: Sequence[RawColumn], start: int, end: int) -> List[str]:
    texts: List[str] = []
    for sent_idx in range(start, end):
        row = ds[sent_idx]
        for rc in raw_cols:
            text = row[rc.column]
            texts.append(text if isinstance(text, str) else "")
    return texts


def combine_raw_to_languages(raw_reps: np.ndarray, raw_cols: Sequence[RawColumn], num_langs: int) -> np.ndarray:

    layers = raw_reps.shape[1]
    dim = raw_reps.shape[2]
    sums = np.zeros((num_langs, layers, dim), dtype=np.float64)
    counts = np.zeros((num_langs,), dtype=np.float64)
    for raw_idx, rc in enumerate(raw_cols):
        sums[rc.lang_index] += raw_reps[raw_idx].astype(np.float64)
        counts[rc.lang_index] += 1.0
    counts = np.maximum(counts, 1.0)
    return (sums / counts[:, None, None]).astype(np.float32)


def combine_raw_chunk_to_languages(
    raw_reps: np.ndarray,
    raw_cols: Sequence[RawColumn],
    num_langs: int,
    chunk_size: int,
) -> np.ndarray:
    raw_reps = raw_reps.reshape(chunk_size, len(raw_cols), raw_reps.shape[1], raw_reps.shape[2])
    out = []
    for sent_idx in range(chunk_size):
        out.append(combine_raw_to_languages(raw_reps[sent_idx], raw_cols, num_langs))
    return np.stack(out, axis=0).astype(np.float32)


def load_model_and_tokenizer(model_key: str):
    spec = MODEL_SPECS[model_key]
    hf_name = spec["hf_name"]
    kind = spec["kind"]
    print(f"[Model] Loading {spec['display']} ({hf_name}) as {kind}")

    tokenizer_kwargs = {"use_fast": True}
    if model_key == "mt5":
        tokenizer_kwargs["use_fast"] = False
    tokenizer = AutoTokenizer.from_pretrained(hf_name, **tokenizer_kwargs)
    tokenizer = ensure_pad_token(tokenizer)
    tokenizer.padding_side = "right"

    if kind == "encoder":
        model = AutoModel.from_pretrained(
            hf_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
        )
        if torch.cuda.is_available():
            model.to("cuda")
    elif kind == "seq2seq_decoder":
        model = AutoModelForSeq2SeqLM.from_pretrained(
            hf_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
        )
        if torch.cuda.is_available():
            model.to("cuda")
    elif kind == "causal_8bit":
        if BitsAndBytesConfig is None:
            raise RuntimeError("BitsAndBytesConfig is unavailable; cannot load qwen3 in 8-bit mode.")
        quant_config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=True)
        model = AutoModelForCausalLM.from_pretrained(
            hf_name,
            quantization_config=quant_config,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
    elif kind == "causal_auto":
        model = AutoModelForCausalLM.from_pretrained(
            hf_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
        )
        if not torch.cuda.is_available():
            model.to("cpu")
    elif kind == "causal":
        model = AutoModelForCausalLM.from_pretrained(
            hf_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
        )
        if torch.cuda.is_available():
            model.to("cuda")
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    model.eval()
    return tokenizer, model


@torch.no_grad()
def extract_sentence_reps(
    model_key: str,
    tokenizer,
    model,
    texts: Sequence[str],
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    spec = MODEL_SPECS[model_key]
    kind = spec["kind"]
    chunks: List[np.ndarray] = []
    input_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if kind in {"causal_8bit", "causal_auto"}:
        input_device = first_parameter_device(model)
        if input_device.type == "cpu" and torch.cuda.is_available():
            input_device = torch.device("cuda:0")

    for start in range(0, len(texts), batch_size):
        sub_texts = list(texts[start : start + batch_size])
        enc = tokenizer(
            sub_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        enc = {k: v.to(input_device) for k, v in enc.items()}

        if kind == "seq2seq_decoder":
            decoder_input_ids = model._shift_right(enc["input_ids"])
            decoder_attention_mask = enc["attention_mask"]
            out = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hidden_states = out.decoder_hidden_states[1:]
            pooled = [mean_pool(h, decoder_attention_mask) for h in hidden_states]
        else:
            out = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hidden_states = out.hidden_states[1:]
            pooled = [mean_pool(h, enc["attention_mask"]) for h in hidden_states]


        reps = torch.stack(pooled, dim=1).detach().float().cpu().numpy()
        chunks.append(reps)

        del enc, out, pooled, reps
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return np.concatenate(chunks, axis=0)


def checkpoint_path(out_dir: str) -> str:
    return os.path.join(out_dir, "progress.json")


def load_progress(out_dir: str) -> dict:
    path = checkpoint_path(out_dir)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_progress(out_dir: str, obj: dict) -> None:
    atomic_save_json(checkpoint_path(out_dir), obj)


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


    probe_texts = batch_raw_texts(ds, raw_cols, 0)
    probe_raw = extract_sentence_reps(model_key, tokenizer, model, probe_texts, batch_size, args.max_length)
    probe_lang = combine_raw_to_languages(probe_raw, raw_cols, len(languages))
    num_layers = probe_lang.shape[1]
    hidden_dim = probe_lang.shape[2]
    print(f"[Model] layers={num_layers}, hidden_dim={hidden_dim}, batch_size={batch_size}")

    meta = {
        "model_key": model_key,
        "model_display": spec["display"],
        "hf_name": spec["hf_name"],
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
        "mT5_setting": "decoder hidden states only" if model_key == "mt5" else None,
    }
    atomic_save_json(os.path.join(out_dir, "metadata.json"), meta)

    centroid_sum_path = os.path.join(out_dir, "centroid_sums.npz")
    if os.path.exists(centroid_sum_path) and not args.force:
        data = np.load(centroid_sum_path)
        centroid_sums = data["centroid_sums"]
        counts = data["counts"]
        start_idx = int(data["processed_sentences"])
        print(f"[Pass1] Resuming from {start_idx}/{total_sentences}")
    else:
        centroid_sums = np.zeros((num_layers, len(languages), hidden_dim), dtype=np.float64)
        counts = np.zeros((len(languages),), dtype=np.float64)
        start_idx = 0


    for start in range(start_idx, total_sentences, sentence_chunk_size):
        end = min(start + sentence_chunk_size, total_sentences)
        actual_chunk = end - start
        texts = batch_raw_texts_chunk(ds, raw_cols, start, end)
        raw_reps = extract_sentence_reps(model_key, tokenizer, model, texts, batch_size, args.max_length)
        lang_reps = combine_raw_chunk_to_languages(raw_reps, raw_cols, len(languages), actual_chunk)

        reps = np.transpose(lang_reps, (0, 2, 1, 3)).astype(np.float64, copy=False)
        centroid_sums += reps.sum(axis=0)
        counts += float(actual_chunk)

        if end % args.save_every == 0 or end == total_sentences:
            atomic_save_npz(
                centroid_sum_path,
                centroid_sums=centroid_sums,
                counts=counts,
                processed_sentences=np.array(end, dtype=np.int64),
            )
            print(f"[Pass1] processed {end}/{total_sentences}")

    centroids = centroid_sums / counts[None, :, None]
    atomic_save_npz(os.path.join(out_dir, "centroids.npz"), centroids=centroids, languages=np.array(languages))

    centroid_sim = np.zeros((num_layers, len(languages), len(languages)), dtype=np.float32)
    for layer_idx in range(num_layers):
        centroid_sim[layer_idx] = cosine_matrix(centroids[layer_idx]).astype(np.float32)
    atomic_save_npz(
        os.path.join(out_dir, "centroid_similarity.npz"),
        similarity=centroid_sim,
        languages=np.array(languages),
        layers=np.arange(1, num_layers + 1),
    )


    centered_sum_path = os.path.join(out_dir, "centered_sums.npz")
    if os.path.exists(centered_sum_path) and not args.force:
        data = np.load(centered_sum_path)
        centered_sums = data["centered_sums"]
        spread_sums = data["spread_sums"]
        spread_counts = data["spread_counts"]
        start_idx = int(data["processed_sentences"])
        print(f"[Pass2] Resuming from {start_idx}/{total_sentences}")
    else:
        centered_sums = np.zeros((num_layers, len(languages), len(languages)), dtype=np.float64)
        spread_sums = np.zeros((num_layers, len(languages)), dtype=np.float64)
        spread_counts = np.zeros((len(languages),), dtype=np.float64)
        start_idx = 0

    for start in range(start_idx, total_sentences, sentence_chunk_size):
        end = min(start + sentence_chunk_size, total_sentences)
        actual_chunk = end - start
        texts = batch_raw_texts_chunk(ds, raw_cols, start, end)
        raw_reps = extract_sentence_reps(model_key, tokenizer, model, texts, batch_size, args.max_length)
        lang_reps = combine_raw_chunk_to_languages(raw_reps, raw_cols, len(languages), actual_chunk)
        reps = np.transpose(lang_reps, (0, 2, 1, 3)).astype(np.float64, copy=False)
        centered = reps - centroids[None, :, :, :]

        for sent_offset in range(actual_chunk):
            for layer_idx in range(num_layers):
                centered_sums[layer_idx] += cosine_matrix(centered[sent_offset, layer_idx])
                spread_sums[layer_idx] += np.linalg.norm(centered[sent_offset, layer_idx], axis=1)
        spread_counts += float(actual_chunk)

        if end % args.save_every == 0 or end == total_sentences:
            atomic_save_npz(
                centered_sum_path,
                centered_sums=centered_sums,
                spread_sums=spread_sums,
                spread_counts=spread_counts,
                processed_sentences=np.array(end, dtype=np.int64),
            )
            print(f"[Pass2] processed {end}/{total_sentences}")

    centered_sim = (centered_sums / float(total_sentences)).astype(np.float32)
    spread = (spread_sums / spread_counts[None, :]).astype(np.float32)
    atomic_save_npz(
        os.path.join(out_dir, "centered_similarity.npz"),
        similarity=centered_sim,
        languages=np.array(languages),
        layers=np.arange(1, num_layers + 1),
    )
    atomic_save_npz(
        os.path.join(out_dir, "language_spread.npz"),
        spread=spread,
        languages=np.array(languages),
        layers=np.arange(1, num_layers + 1),
    )
    write_spread_csv(os.path.join(out_dir, "language_spread.csv"), languages, spread)

    readable_dir = os.path.join(out_dir, "matrices_csv")
    os.makedirs(readable_dir, exist_ok=True)
    for layer_idx in range(num_layers):
        write_matrix_csv(
            os.path.join(readable_dir, f"layer_{layer_idx + 1:02d}_centroid_similarity.csv"),
            languages,
            centroid_sim[layer_idx],
        )
        write_matrix_csv(
            os.path.join(readable_dir, f"layer_{layer_idx + 1:02d}_centered_similarity.csv"),
            languages,
            centered_sim[layer_idx],
        )

    save_progress(
        out_dir,
        {
            "status": "completed",
            "model_key": model_key,
            "num_sentences": total_sentences,
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
        },
    )
    print(f"[Done] Saved outputs to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--dataset", choices=["flores", "tatoeba"], default="flores")
    parser.add_argument("--flores-dir", default="revision/data/flores")
    parser.add_argument("--flores-split", default="flores_all_dev")
    parser.add_argument("--tatoeba-dir", default="revision/data/tatoeba")
    parser.add_argument("--tatoeba-split", default="tatoeba_45_2000_seed13")
    parser.add_argument("--out-root", default="revision/results/exp3_centroid_centered")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--sentence-chunk-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-sentences", type=int, default=0, help="Debug/sample limit. <=0 means all sentences.")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compute(args.model, args)


if __name__ == "__main__":
    main()
