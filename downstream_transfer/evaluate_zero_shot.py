"""Evaluate Exp6 fine-tuned XLM-R models on source-12 or max target sets."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from datasets import disable_progress_bar, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

try:
    from .train_xlmr_task import LANGUAGES, SOURCE_ORDER, TASK_DEFAULTS, load_xnli_dataset, tokenize_and_align
except ImportError:
    from train_xlmr_task import LANGUAGES, SOURCE_ORDER, TASK_DEFAULTS, load_xnli_dataset, tokenize_and_align

disable_progress_bar()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


TASK_DIR = {
    "massive": "massive_intent",
    "ner": "wikiann_ner",
    "pos": "ud_pos",
    "xnli": "xnli_nli",
}


TARGET_LANGUAGES: Dict[str, Dict[str, Any]] = {
    "en": {"name": "English", "massive": "en-US", "wikiann": "en", "xnli": "en", "ud": "en_ewt"},
    "de": {"name": "German", "massive": "de-DE", "wikiann": "de", "xnli": "de", "ud": "de_gsd"},
    "da": {"name": "Danish", "massive": "da-DK", "wikiann": "da", "xnli": None, "ud": "da_ddt"},
    "sv": {"name": "Swedish", "massive": "sv-SE", "wikiann": "sv", "xnli": None, "ud": "sv_talbanken"},
    "af": {"name": "Afrikaans", "massive": "af-ZA", "wikiann": "af", "xnli": None, "ud": "af_afribooms"},
    "fr": {"name": "French", "massive": "fr-FR", "wikiann": "fr", "xnli": "fr", "ud": "fr_gsd"},
    "it": {"name": "Italian", "massive": "it-IT", "wikiann": "it", "xnli": None, "ud": "it_isdt"},
    "es": {"name": "Spanish", "massive": "es-ES", "wikiann": "es", "xnli": "es", "ud": "es_ancora"},
    "pt": {"name": "Portuguese", "massive": "pt-PT", "wikiann": "pt", "xnli": None, "ud": "pt_bosque"},
    "ro": {"name": "Romanian", "massive": "ro-RO", "wikiann": "ro", "xnli": None, "ud": "ro_rrt"},
    "ru": {"name": "Russian", "massive": "ru-RU", "wikiann": "ru", "xnli": "ru", "ud": "ru_syntagrus"},
    "uk": {"name": "Ukrainian", "massive": None, "wikiann": "uk", "xnli": None, "ud": "uk_iu"},
    "be": {"name": "Belarusian", "massive": None, "wikiann": "be", "xnli": None, "ud": "be_hse"},
    "bg": {"name": "Bulgarian", "massive": None, "wikiann": "bg", "xnli": "bg", "ud": "bg_btb"},
    "pl": {"name": "Polish", "massive": "pl-PL", "wikiann": "pl", "xnli": None, "ud": "pl_pdb"},
    "el": {"name": "Greek", "massive": "el-GR", "wikiann": "el", "xnli": "el", "ud": "el_gdt"},
    "lt": {"name": "Lithuanian", "massive": None, "wikiann": "lt", "xnli": None, "ud": "lt_alksnis"},
    "lv": {"name": "Latvian", "massive": "lv-LV", "wikiann": "lv", "xnli": None, "ud": "lv_lvtb"},
    "hi": {"name": "Hindi", "massive": "hi-IN", "wikiann": "hi", "xnli": "hi", "ud": "hi_hdtb"},
    "mr": {"name": "Marathi", "massive": None, "wikiann": "mr", "xnli": None, "ud": "mr_ufal"},
    "bn": {"name": "Bengali", "massive": "bn-BD", "wikiann": "bn", "xnli": None, "ud": "bn_bru"},
    "fa": {"name": "Persian", "massive": "fa-IR", "wikiann": "fa", "xnli": None, "ud": "fa_seraji"},
    "fi": {"name": "Finnish", "massive": "fi-FI", "wikiann": "fi", "xnli": None, "ud": "fi_tdt"},
    "hu": {"name": "Hungarian", "massive": "hu-HU", "wikiann": "hu", "xnli": None, "ud": "hu_szeged"},
    "et": {"name": "Estonian", "massive": None, "wikiann": "et", "xnli": None, "ud": "et_edt"},
    "tr": {"name": "Turkish", "massive": "tr-TR", "wikiann": "tr", "xnli": "tr", "ud": "tr_imst"},
    "az": {"name": "Azerbaijani", "massive": "az-AZ", "wikiann": "az", "xnli": None, "ud": "az_imst"},
    "uz": {"name": "Uzbek", "massive": None, "wikiann": "uz", "xnli": None, "ud": "tr_imst"},
    "kk": {"name": "Kazakh", "massive": None, "wikiann": "kk", "xnli": None, "ud": "kk_ktb"},
    "ky": {"name": "Kyrgyz", "massive": None, "wikiann": "ky", "xnli": None, "ud": "ky_ktmu"},
    "ar": {"name": "Arabic", "massive": "ar-SA", "wikiann": "ar", "xnli": "ar", "ud": "ar_padt"},
    "id": {"name": "Indonesian", "massive": "id-ID", "wikiann": "id", "xnli": None, "ud": "id_gsd"},
    "ms": {"name": "Malay", "massive": "ms-MY", "wikiann": "ms", "xnli": None, "ud": "id_gsd"},
    "jv": {"name": "Javanese", "massive": "jv-ID", "wikiann": "jv", "xnli": None, "ud": "id_gsd"},
    "ml": {"name": "Malayalam", "massive": "ml-IN", "wikiann": "ml", "xnli": None, "ud": "ml_mufal"},
    "zh": {"name": "Chinese", "massive": "zh-CN", "wikiann": "zh", "xnli": "zh", "ud": "zh_gsd"},
    "my": {"name": "Burmese", "massive": "my-MM", "wikiann": "my", "xnli": None, "ud": "my_alt"},
    "ja": {"name": "Japanese", "massive": "ja-JP", "wikiann": "ja", "xnli": None, "ud": "ja_gsd"},
    "ko": {"name": "Korean", "massive": "ko-KR", "wikiann": "ko", "xnli": None, "ud": "ko_gsd"},
    "th": {"name": "Thai", "massive": "th-TH", "wikiann": "th", "xnli": "th", "ud": "th_pud"},
    "mn": {"name": "Mongolian", "massive": "mn-MN", "wikiann": "mn", "xnli": None, "ud": "bxr_bdt"},
    "vi": {"name": "Vietnamese", "massive": "vi-VN", "wikiann": "vi", "xnli": "vi", "ud": "vi_vtb"},
    "sw": {"name": "Swahili", "massive": "sw-KE", "wikiann": "sw", "xnli": "sw", "ud": "swl_sslc"},
    "yo": {"name": "Yoruba", "massive": None, "wikiann": "yo", "xnli": None, "ud": "yo_ytb"},
    "eu": {"name": "Basque", "massive": None, "wikiann": "eu", "xnli": None, "ud": "eu_bdt"},
}

FULL45_ORDER = list(TARGET_LANGUAGES.keys())


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_rows(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    fieldnames = [
        "task",
        "source",
        "source_name",
        "target",
        "target_name",
        "target_config",
        "metric",
        "value",
        "status",
        "num_examples",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with path.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def compute_accuracy(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float(np.mean(preds == labels))}


def compute_token_accuracy(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    mask = labels != -100
    if int(mask.sum()) == 0:
        return {"token_accuracy": 0.0}
    return {"token_accuracy": float((preds[mask] == labels[mask]).mean())}


def load_done(model_dir: Path) -> bool:
    return (model_dir / "TRAIN_DONE.json").exists()


def build_eval_args(output_dir: Path, batch_size: int, no_fp16: bool) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(output_dir),
        per_device_eval_batch_size=batch_size,
        disable_tqdm=True,
        report_to="none",
        fp16=torch.cuda.is_available() and not no_fp16,
    )


def unavailable_target(task: str, lang: str, reason: str) -> dict:
    return {
        "config": None,
        "dataset": None,
        "num_examples": 0,
        "metric": "accuracy" if task in {"massive", "xnli"} else "token_accuracy",
        "status": reason,
    }


def prepare_massive_targets(tokenizer, max_length: int, max_samples: int, target_order: List[str]) -> Dict[str, dict]:
    out = {}
    for lang in target_order:
        cfg = TARGET_LANGUAGES[lang].get("massive")
        if not cfg:
            out[lang] = unavailable_target("massive", lang, "skipped_no_config")
            continue
        try:
            ds = load_dataset("AmazonScience/massive", cfg)["test"]
        except Exception as exc:
            out[lang] = unavailable_target("massive", lang, f"skipped_load_error:{type(exc).__name__}")
            continue
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

        def tok(batch):
            encoded = tokenizer(batch["utt"], truncation=True, max_length=max_length)
            encoded["labels"] = batch["intent"]
            return encoded

        out[lang] = {
            "config": cfg,
            "dataset": ds.map(tok, batched=True, remove_columns=ds.column_names),
            "num_examples": len(ds),
            "metric": "accuracy",
            "status": "ok",
        }
    return out


def prepare_xnli_targets(tokenizer, max_length: int, max_samples: int, target_order: List[str]) -> Dict[str, dict]:
    out = {}
    for lang in target_order:
        cfg = TARGET_LANGUAGES[lang].get("xnli")
        if not cfg:
            out[lang] = unavailable_target("xnli", lang, "skipped_no_config")
            continue
        try:
            ds_all = load_xnli_dataset(cfg)
        except Exception as exc:
            out[lang] = unavailable_target("xnli", lang, f"skipped_load_error:{type(exc).__name__}")
            continue
        split = "test" if "test" in ds_all else ("validation" if "validation" in ds_all else "validation_matched")
        ds = ds_all[split]
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

        def tok(batch):
            encoded = tokenizer(batch["premise"], batch["hypothesis"], truncation=True, max_length=max_length)
            encoded["labels"] = batch["label"]
            return encoded

        out[lang] = {
            "config": cfg,
            "dataset": ds.map(tok, batched=True, remove_columns=ds.column_names),
            "num_examples": len(ds),
            "metric": "accuracy",
            "status": "ok",
        }
    return out


def prepare_ner_targets(tokenizer, max_length: int, max_samples: int, target_order: List[str]) -> Dict[str, dict]:
    out = {}
    for lang in target_order:
        cfg = TARGET_LANGUAGES[lang].get("wikiann")
        if not cfg:
            out[lang] = unavailable_target("ner", lang, "skipped_no_config")
            continue
        try:
            ds = load_dataset("unimelb-nlp/wikiann", cfg)["test"]
        except Exception as exc:
            out[lang] = unavailable_target("ner", lang, f"skipped_load_error:{type(exc).__name__}")
            continue
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

        def tok(batch):
            return tokenize_and_align(batch, tokenizer, "ner_tags", max_length, False)

        out[lang] = {
            "config": cfg,
            "dataset": ds.map(tok, batched=True, remove_columns=ds.column_names),
            "num_examples": len(ds),
            "metric": "token_accuracy",
            "status": "ok",
        }
    return out


def prepare_pos_targets(tokenizer, max_length: int, max_samples: int, target_order: List[str]) -> Dict[str, dict]:
    out = {}
    for lang in target_order:
        cfg = TARGET_LANGUAGES[lang].get("ud")
        if not cfg:
            out[lang] = unavailable_target("pos", lang, "skipped_no_config")
            continue
        try:
            ds_all = load_dataset("universal-dependencies/universal_dependencies", cfg, trust_remote_code=True)
        except Exception as exc:
            out[lang] = unavailable_target("pos", lang, f"skipped_load_error:{type(exc).__name__}")
            continue
        if "test" not in ds_all:
            out[lang] = {"config": cfg, "dataset": None, "num_examples": 0, "metric": "token_accuracy", "status": "skipped_no_test_split"}
            continue
        ds = ds_all["test"]
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

        def tok(batch):
            return tokenize_and_align(batch, tokenizer, "upos", max_length, False)

        out[lang] = {
            "config": cfg,
            "dataset": ds.map(tok, batched=True, remove_columns=ds.column_names),
            "num_examples": len(ds),
            "metric": "token_accuracy",
            "status": "ok",
        }
    return out


def prepare_targets(task: str, tokenizer, max_length: int, max_samples: int, target_order: List[str]) -> Dict[str, dict]:
    if task == "massive":
        return prepare_massive_targets(tokenizer, max_length, max_samples, target_order)
    if task == "xnli":
        return prepare_xnli_targets(tokenizer, max_length, max_samples, target_order)
    if task == "ner":
        return prepare_ner_targets(tokenizer, max_length, max_samples, target_order)
    if task == "pos":
        return prepare_pos_targets(tokenizer, max_length, max_samples, target_order)
    raise ValueError(task)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASK_DIR), required=True)
    parser.add_argument("--model_root", default="revision/exp6_transfer/models")
    parser.add_argument("--output_root", default="revision/results/exp6_transferability")
    parser.add_argument("--max_length", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--target_set", choices=["source12", "full45"], default="source12")
    parser.add_argument("--output_suffix", default="")
    args = parser.parse_args()

    task_cfg = TASK_DEFAULTS[args.task]
    max_length = args.max_length or task_cfg["max_length"]
    task_dir = TASK_DIR[args.task]
    model_root = Path(args.model_root) / task_dir
    output_root = Path(args.output_root)
    ensure_dir(output_root / "tmp")

    first_model = None
    for src in SOURCE_ORDER:
        candidate = model_root / src
        if load_done(candidate):
            first_model = candidate
            break
    if first_model is None:
        raise RuntimeError(f"No completed models under {model_root}")

    tokenizer = AutoTokenizer.from_pretrained(first_model, use_fast=True)
    target_order = SOURCE_ORDER if args.target_set == "source12" else FULL45_ORDER
    print(f"[prepare] task={args.task} target_set={args.target_set} targets={target_order}")
    targets = prepare_targets(args.task, tokenizer, max_length, args.max_samples, target_order)

    rows: List[dict] = []
    suffix = args.output_suffix or ("12x12" if args.target_set == "source12" else "12xmax")
    out_csv = output_root / f"{args.task}_zero_shot_{suffix}.csv"

    for src in SOURCE_ORDER:
        model_dir = model_root / src
        if not load_done(model_dir):
            print(f"[skip-source] missing TRAIN_DONE: {model_dir}")
            continue

        print(f"[source] {args.task}/{src} model={model_dir}")
        if args.task in {"massive", "xnli"}:
            model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            collator = DataCollatorWithPadding(tokenizer=tokenizer)
            compute_metrics = compute_accuracy
        else:
            model = AutoModelForTokenClassification.from_pretrained(model_dir)
            collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
            compute_metrics = compute_token_accuracy

        trainer = Trainer(
            model=model,
            args=build_eval_args(output_root / "tmp" / f"{args.task}_{src}", args.batch_size, args.no_fp16),
            data_collator=collator,
            compute_metrics=compute_metrics,
        )

        for tgt in target_order:
            target_info = targets[tgt]
            ds = target_info["dataset"]
            if ds is None:
                value = None
                status = target_info.get("status", "skipped_unavailable")
            else:
                metrics = trainer.evaluate(ds, metric_key_prefix="eval")
                metric_name = f"eval_{target_info['metric']}"
                value = float(metrics[metric_name])
                status = "ok"
            row = {
                "task": args.task,
                "source": src,
                "source_name": LANGUAGES[src]["name"],
                "target": tgt,
                "target_name": TARGET_LANGUAGES[tgt]["name"],
                "target_config": target_info["config"],
                "metric": target_info["metric"],
                "value": value,
                "status": status,
                "num_examples": target_info["num_examples"],
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
            write_rows(out_csv, rows)

        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_rows(out_csv, rows)
    print(f"[done] wrote {out_csv}")


if __name__ == "__main__":
    main()
