"""Exp17: recompute mT5 FLORES escape noise with activation-output noise.

This is escape-only: no Stage2 TBLS computation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_from_disk
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.common45 import (
    LANG_CODE_TO_LID_LABEL,
    TARGET_LID_LABELS,
    SYMBOL_LANG_LABEL,
    canonicalize_lid_label,
    detect_language,
    ensure_pad_token,
    get_special_token_ids,
    is_short_latin_fragment,
    is_symbol_or_digit_only,
    load_lid_model,
)
from utils.noisy_mt5_v2 import add_activation_noise_to_t5_ffn


MODEL_NAME = "google/mt5-large"
LID_MODEL_NAME = "juliensimon/xlm-v-base-language-id"
EXCLUDED_LANGUAGES = {"Basque"}
DEFAULT_SIGMAS = [round(i / 100.0, 2) for i in range(1, 31)]


def make_sigma_grid(start: float, end: float, step: float) -> List[float]:
    values = []
    cur = float(start)
    while cur <= float(end) + 1e-12:
        values.append(round(cur, 10))
        cur += float(step)
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flores-path", default=str(PROJECT_ROOT / "revision/data/flores/flores_all_dev"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "revision/results/exp17_mt5_activation_escape"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-lang", type=int, default=100)
    parser.add_argument("--max-baseline-tries-mult", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--mt5-batch-size", type=int, default=24)
    parser.add_argument("--lid-batch-size", type=int, default=64)
    parser.add_argument("--sigma-start", type=float, default=0.01)
    parser.add_argument("--sigma-end", type=float, default=0.30)
    parser.add_argument("--sigma-step", type=float, default=0.01)
    parser.add_argument("--pick-baseline", action="store_true")
    parser.add_argument("--languages", default="")
    parser.add_argument("--skip-noise-sanity", action="store_true")
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--sanity-languages", default="English,German")
    parser.add_argument("--sanity-samples-per-lang", type=int, default=2)
    parser.add_argument("--sanity-sigmas", default="0.01,0.05")
    return parser.parse_args()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_escape(path: Path, languages: List[str]) -> Dict[str, Optional[float]]:
    out = {lang: None for lang in languages}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for lang, value in data.items():
            if lang in out and value is not None:
                out[lang] = float(value)
    return out


def _get_extra_id0(tokenizer) -> int:
    tid = tokenizer.convert_tokens_to_ids("<extra_id_0>")
    if tid is not None and tid != tokenizer.unk_token_id:
        return int(tid)
    for token in getattr(tokenizer, "additional_special_tokens", []) or []:
        if "extra_id_0" in token:
            tid = tokenizer.convert_tokens_to_ids(token)
            if tid is not None and tid != tokenizer.unk_token_id:
                return int(tid)
    return int(tokenizer.vocab_size - 1)


def _pad_1d_sequences(seqs: List[torch.Tensor], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(int(s.numel()) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, seq in enumerate(seqs):
        n = int(seq.numel())
        input_ids[i, :n] = seq
        attention_mask[i, :n] = 1
    return input_ids, attention_mask


@torch.no_grad()
def decode_first_fill_token(tokenizer, model, device, input_ids_1d: torch.Tensor, attention_mask_1d: Optional[torch.Tensor]) -> int:
    input_ids = input_ids_1d.unsqueeze(0).to(device)
    attn = attention_mask_1d.unsqueeze(0).to(device) if attention_mask_1d is not None else None
    dec_start_id = model.config.decoder_start_token_id
    if dec_start_id is None:
        dec_start_id = tokenizer.pad_token_id
    extra0_id = _get_extra_id0(tokenizer)
    decoder_input_ids = torch.tensor([[int(dec_start_id), int(extra0_id)]], device=device)
    logits = model(input_ids=input_ids, attention_mask=attn, decoder_input_ids=decoder_input_ids).logits
    return int(torch.argmax(logits[0, -1].float().cpu()).item())


@torch.no_grad()
def decode_first_fill_tokens_batch(tokenizer, model, device, input_ids_2d: torch.Tensor, attention_mask_2d: torch.Tensor) -> List[int]:
    input_ids = input_ids_2d.to(device)
    attn = attention_mask_2d.to(device)
    dec_start_id = model.config.decoder_start_token_id
    if dec_start_id is None:
        dec_start_id = tokenizer.pad_token_id
    extra0_id = _get_extra_id0(tokenizer)
    decoder_input_ids = torch.tensor(
        [[int(dec_start_id), int(extra0_id)]] * input_ids.size(0),
        device=device,
        dtype=torch.long,
    )
    logits = model(input_ids=input_ids, attention_mask=attn, decoder_input_ids=decoder_input_ids).logits
    pred = torch.argmax(logits[:, -1, :].float(), dim=-1).detach().cpu().tolist()
    return [int(x) for x in pred]


def pseudo_reply_mt5_full_sentence_sequential(tokenizer, model, device, text: str, max_length: int) -> str:
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"][0]
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask[0]

    special_ids = get_special_token_ids(tokenizer)
    extra0_id = _get_extra_id0(tokenizer)
    ids = input_ids.clone()
    for pos in range(ids.size(0)):
        if int(ids[pos].item()) in special_ids:
            continue
        masked = ids.clone()
        masked[pos] = extra0_id
        ids[pos] = decode_first_fill_token(tokenizer, model, device, masked, attention_mask)
    return (tokenizer.decode(ids.tolist(), skip_special_tokens=True) or "").strip()


def pseudo_reply_mt5_full_sentence_batch(
    tokenizer,
    model,
    device,
    texts: List[str],
    max_length: int,
    batch_size: int,
) -> List[str]:
    if not texts:
        return []
    special_ids = get_special_token_ids(tokenizer)
    extra0_id = _get_extra_id0(tokenizer)
    encoded = [
        tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        for text in texts
    ]
    ids_list = [enc["input_ids"][0].clone() for enc in encoded]
    max_seq_len = max(int(ids.numel()) for ids in ids_list)

    for pos in range(max_seq_len):
        work = []
        for sample_idx, ids in enumerate(ids_list):
            if pos >= ids.numel() or int(ids[pos].item()) in special_ids:
                continue
            masked = ids.clone()
            masked[pos] = extra0_id
            work.append((sample_idx, masked))

        for start in range(0, len(work), max(1, batch_size)):
            chunk = work[start:start + max(1, batch_size)]
            masked_batch, attn_batch = _pad_1d_sequences(
                [masked for _, masked in chunk],
                pad_id=tokenizer.pad_token_id,
            )
            pred_ids = decode_first_fill_tokens_batch(tokenizer, model, device, masked_batch, attn_batch)
            for (sample_idx, _), pred_id in zip(chunk, pred_ids):
                ids_list[sample_idx][pos] = int(pred_id)

    return [
        (tokenizer.decode(ids.tolist(), skip_special_tokens=True) or "").strip()
        for ids in ids_list
    ]


def detect_text_lang_label(text: str, lid_tokenizer, lid_model, lid_id2label, lid_device) -> str:
    label, _ = detect_language(
        text,
        lid_tokenizer,
        lid_model,
        lid_id2label,
        lid_device,
        short_latin_max_len=2,
        top1_top2_margin=0.1,
    )
    return label


@torch.no_grad()
def detect_text_lang_labels_batch(
    texts: List[str],
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    batch_size: int,
) -> List[str]:
    labels = ["unknown"] * len(texts)
    pending_indices = []
    pending_texts = []
    for i, text in enumerate(texts):
        clean = (text or "").strip()
        if not clean:
            continue
        if is_symbol_or_digit_only(clean):
            labels[i] = SYMBOL_LANG_LABEL
            continue
        if is_short_latin_fragment(clean, max_len=2):
            continue
        pending_indices.append(i)
        pending_texts.append(clean)

    for start in range(0, len(pending_texts), max(1, batch_size)):
        chunk_texts = pending_texts[start:start + max(1, batch_size)]
        chunk_indices = pending_indices[start:start + max(1, batch_size)]
        try:
            inputs = lid_tokenizer(chunk_texts, return_tensors="pt", truncation=True, padding=True)
            inputs = {k: v.to(lid_device) for k, v in inputs.items()}
            logits = lid_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            topk = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1)
            for row, out_idx in enumerate(chunk_indices):
                top1_idx = int(topk.indices[row, 0].item())
                top1_prob = float(topk.values[row, 0].item())
                top1_label = canonicalize_lid_label(lid_id2label[top1_idx])
                if topk.indices.size(1) > 1:
                    top2_prob = float(topk.values[row, 1].item())
                    if top1_prob - top2_prob < 0.1:
                        labels[out_idx] = "unknown"
                        continue
                labels[out_idx] = top1_label
        except Exception:
            continue
    return labels


def load_texts(flores_path: str) -> Dict[str, List[str]]:
    ds = load_from_disk(flores_path)
    sentence_cols = [c for c in ds.column_names if c.startswith("sentence_")]
    clean_to_orig = {c.replace("sentence_", ""): c for c in sentence_cols}
    lang_to_texts = {label: [] for label in TARGET_LID_LABELS if label not in EXCLUDED_LANGUAGES}
    for code, label in LANG_CODE_TO_LID_LABEL.items():
        if label in EXCLUDED_LANGUAGES or code not in clean_to_orig:
            continue
        col = clean_to_orig[code]
        lang_to_texts.setdefault(label, [])
        lang_to_texts[label].extend(row[col].strip() for row in ds if isinstance(row[col], str) and row[col].strip())
    return {lang: texts for lang, texts in lang_to_texts.items() if texts}


def build_model(device):
    print(f"[Model] Loading {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    tokenizer = ensure_pad_token(tokenizer)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    patched = add_activation_noise_to_t5_ffn(model, 0.0)
    print(f"[Model] activation-noise patched_count={patched}")
    model.to(device)
    model.eval()
    return tokenizer, model, patched


@torch.no_grad()
def sanity_check_noise(tokenizer, model, device, sigmas: List[float], out_dir: Path) -> List[dict]:
    rows = []
    enc = tokenizer("hello world", return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn = enc.get("attention_mask")
    if attn is not None:
        attn = attn.to(device)
    extra0_id = _get_extra_id0(tokenizer)
    dec_start = model.config.decoder_start_token_id
    if dec_start is None:
        dec_start = tokenizer.pad_token_id
    decoder_input_ids = torch.tensor([[int(dec_start), int(extra0_id)]], device=device)
    for sigma in [0.0] + sigmas:
        patched = add_activation_noise_to_t5_ffn(model, sigma)
        out1 = model(input_ids=input_ids, attention_mask=attn, decoder_input_ids=decoder_input_ids).logits
        out2 = model(input_ids=input_ids, attention_mask=attn, decoder_input_ids=decoder_input_ids).logits
        diff = float((out1[0, -1].float() - out2[0, -1].float()).abs().mean().item())
        rows.append({"sigma": sigma, "patched_count": patched, "mean_abs_logit_diff_two_passes": diff})
        print(f"[Sanity] sigma={sigma:.4f} patched={patched} mean_abs_logit_diff={diff:.6e}")
    write_csv(out_dir / "sanity_noise_check.csv", rows, ["sigma", "patched_count", "mean_abs_logit_diff_two_passes"])
    return rows


def pick_baseline_consistent_samples(
    src_lang: str,
    all_texts: List[str],
    needed: int,
    max_tries_mult: int,
    tokenizer,
    model,
    device,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    max_length: int,
) -> Tuple[List[str], int]:
    picked = []
    tries = 0
    for text in all_texts:
        if len(picked) >= needed:
            break
        tries += 1
        if tries > max(needed * max_tries_mult, needed):
            break
        reply = pseudo_reply_mt5_full_sentence_sequential(tokenizer, model, device, text, max_length)
        if not reply:
            continue
        out_lang = detect_text_lang_label(reply, lid_tokenizer, lid_model, lid_id2label, lid_device)
        if out_lang == src_lang:
            picked.append(text)
    print(f"[Baseline] {src_lang}: picked {len(picked)}/{needed}, tries={tries}, pool={len(all_texts)}")
    return picked, tries


def compute_escape_round_robin(
    langs: List[str],
    baseline_samples_by_lang: Dict[str, List[str]],
    sigmas: List[float],
    tokenizer,
    model,
    device,
    lid_tokenizer,
    lid_model,
    lid_id2label,
    lid_device,
    escape_sigma: Dict[str, Optional[float]],
    out_dir: Path,
    escape_path: Path,
    max_length: int,
    mt5_batch_size: int,
    lid_batch_size: int,
) -> Tuple[Dict[str, Optional[float]], List[dict]]:
    first_confuse: Dict[str, List[Optional[float]]] = {}
    active = []
    progress_rows = []
    for lang in langs:
        samples = baseline_samples_by_lang.get(lang, [])
        if not samples:
            escape_sigma[lang] = sigmas[-1]
            continue
        first_confuse[lang] = [None] * len(samples)
        active.append(lang)

    def write_per_sample(path: Path) -> None:
        rows = []
        for lang in sorted(first_confuse):
            samples = baseline_samples_by_lang.get(lang, [])
            slots = first_confuse[lang]
            for i, value in enumerate(slots):
                rows.append({
                    "language": lang,
                    "sample_index": i,
                    "first_confuse_sigma": "" if value is None else value,
                    "censored": value is None,
                    "text": samples[i] if i < len(samples) else "",
                })
        write_csv(
            path,
            rows,
            ["language", "sample_index", "first_confuse_sigma", "censored", "text"],
        )

    print(f"[RR] Start round-robin sigma search, active_langs={len(active)}")
    for sigma in sigmas:
        if not active:
            break
        patched = add_activation_noise_to_t5_ffn(model, sigma)
        print(f"[RR] sigma={sigma:.4f}, active_langs={len(active)}, patched={patched}")
        next_active = []
        for lang in active:
            samples = baseline_samples_by_lang[lang]
            slots = first_confuse[lang]
            newly = 0
            pending = [(i, text) for i, text in enumerate(samples) if slots[i] is None]
            for start in range(0, len(pending), max(1, mt5_batch_size)):
                chunk = pending[start:start + max(1, mt5_batch_size)]
                replies = pseudo_reply_mt5_full_sentence_batch(
                    tokenizer,
                    model,
                    device,
                    [text for _, text in chunk],
                    max_length,
                    mt5_batch_size,
                )
                out_langs = detect_text_lang_labels_batch(
                    replies,
                    lid_tokenizer,
                    lid_model,
                    lid_id2label,
                    lid_device,
                    lid_batch_size,
                )
                for (i, _), out_lang in zip(chunk, out_langs):
                    if out_lang != lang:
                        slots[i] = float(sigma)
                        newly += 1
            total = sum(1 for x in slots if x is not None)
            progress_rows.append({
                "sigma": sigma,
                "language": lang,
                "newly_confused": newly,
                "total_confused": total,
                "baseline_n": len(slots),
            })
            if total >= len(slots):
                escape_sigma[lang] = float(sum(slots) / len(slots))
                print(f"[RR][Done] {lang}: escape={escape_sigma[lang]:.4f}, baseline_n={len(slots)}")
                write_json(escape_path, {k: v for k, v in escape_sigma.items() if v is not None})
            else:
                next_active.append(lang)
        active = next_active
        write_csv(out_dir / "stage1_progress.csv", progress_rows, ["sigma", "language", "newly_confused", "total_confused", "baseline_n"])
        write_per_sample(out_dir / "per_sample_first_confuse.csv")

    for lang in active:
        slots = first_confuse[lang]
        for i, value in enumerate(slots):
            if value is None:
                slots[i] = sigmas[-1]
        escape_sigma[lang] = float(sum(slots) / len(slots))
        print(f"[RR][Fallback] {lang}: escape={escape_sigma[lang]:.4f}")
    write_per_sample(out_dir / "per_sample_first_confuse.csv")
    return escape_sigma, progress_rows


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lid_device = torch.device("cpu")
    print(f"[Main] device={device}, lid_device={lid_device}, sanity={args.sanity}")

    lid_tokenizer, lid_model, lid_id2label = load_lid_model(LID_MODEL_NAME)
    lid_model.to(lid_device)
    lid_model.eval()

    lang_to_texts = load_texts(args.flores_path)
    for texts in lang_to_texts.values():
        random.shuffle(texts)
    langs = sorted(lang_to_texts)
    if args.sanity:
        wanted = {x.strip() for x in args.sanity_languages.split(",") if x.strip()}
        langs = [x for x in langs if x in wanted]
        samples_per_lang = args.sanity_samples_per_lang
        sigmas = [float(x) for x in args.sanity_sigmas.split(",") if x.strip()]
    else:
        samples_per_lang = args.samples_per_lang
        sigmas = make_sigma_grid(args.sigma_start, args.sigma_end, args.sigma_step)
        if args.languages.strip():
            wanted = {x.strip() for x in args.languages.split(",") if x.strip()}
            langs = [x for x in langs if x in wanted]

    print(f"[Main] languages={len(langs)}: {langs}")
    print(f"[Main] samples_per_lang={samples_per_lang}, sigmas={sigmas[0]}..{sigmas[-1]} n={len(sigmas)}")
    tokenizer, model, patched = build_model(device)
    if args.skip_noise_sanity:
        print("[Sanity] skipped by --skip-noise-sanity")
    else:
        sanity_rows = sanity_check_noise(tokenizer, model, device, sigmas[:2], out_dir)
        if not sanity_rows or sanity_rows[-1]["mean_abs_logit_diff_two_passes"] <= 0.0:
            raise RuntimeError("Activation noise sanity check failed: stochastic logits did not change.")

    baseline_samples_by_lang = {}
    baseline_rows = []
    for lang in langs:
        pool = lang_to_texts[lang]
        if args.pick_baseline:
            add_activation_noise_to_t5_ffn(model, 0.0)
            picked, tries = pick_baseline_consistent_samples(
                lang,
                pool,
                samples_per_lang,
                args.max_baseline_tries_mult,
                tokenizer,
                model,
                device,
                lid_tokenizer,
                lid_model,
                lid_id2label,
                lid_device,
                args.max_length,
            )
            mode = "sigma0_lid_filtered"
        else:
            picked = pool[:samples_per_lang]
            tries = len(picked)
            mode = "direct_flores_first_n"
            print(f"[Baseline] {lang}: direct {len(picked)}/{samples_per_lang}, pool={len(pool)}")
        baseline_samples_by_lang[lang] = picked
        baseline_rows.append({"language": lang, "baseline_n": len(picked), "tries": tries, "pool_n": len(pool), "mode": mode})
    write_csv(out_dir / "baseline_sample_counts.csv", baseline_rows, ["language", "baseline_n", "tries", "pool_n", "mode"])

    escape_path = out_dir / ("escape_noise_mt5_activation_sanity.json" if args.sanity else "escape_noise_mt5_activation.json")
    escape_sigma = load_escape(escape_path, langs)
    needing = [lang for lang in langs if escape_sigma[lang] is None]
    escape_sigma, progress_rows = compute_escape_round_robin(
        needing,
        baseline_samples_by_lang,
        sigmas,
        tokenizer,
        model,
        device,
        lid_tokenizer,
        lid_model,
        lid_id2label,
        lid_device,
        escape_sigma,
        out_dir,
        escape_path,
        args.max_length,
        args.mt5_batch_size,
        args.lid_batch_size,
    )
    write_json(escape_path, {k: v for k, v in escape_sigma.items() if v is not None})
    summary = {
        "model": MODEL_NAME,
        "noise_mode": "activation output noise via utils.noisy_mt5_v2.add_activation_noise_to_t5_ffn",
        "excluded_languages": sorted(EXCLUDED_LANGUAGES),
        "samples_per_lang": samples_per_lang,
        "baseline_mode": "sigma0_lid_filtered" if args.pick_baseline else "direct_flores_first_n",
        "mt5_batch_size": int(args.mt5_batch_size),
        "lid_batch_size": int(args.lid_batch_size),
        "sigma_start": float(sigmas[0]) if sigmas else None,
        "sigma_end": float(sigmas[-1]) if sigmas else None,
        "sigma_step": None if len(sigmas) < 2 else float(sigmas[1] - sigmas[0]),
        "sigma_grid": sigmas,
        "num_languages": len(langs),
        "sanity": bool(args.sanity),
        "escape_path": str(escape_path),
    }
    write_json(out_dir / ("summary_sanity.json" if args.sanity else "summary.json"), summary)
    print("[Done] Escape noise saved:", escape_path)


if __name__ == "__main__":
    main()
