"""Fine-tune XLM-R large for Exp6 task-transfer sources.

The script trains one source-language model for one task. It is designed for
Slurm job arrays: each array element handles exactly one source language.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from datasets import DatasetDict, disable_progress_bar, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

disable_progress_bar()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


LANGUAGES: Dict[str, Dict[str, str]] = {
    "en": {"name": "English", "massive": "en-US", "wikiann": "en", "xnli": "en", "ud": "en_ewt"},
    "fr": {"name": "French", "massive": "fr-FR", "wikiann": "fr", "xnli": "fr", "ud": "fr_gsd"},
    "es": {"name": "Spanish", "massive": "es-ES", "wikiann": "es", "xnli": "es", "ud": "es_ancora"},
    "de": {"name": "German", "massive": "de-DE", "wikiann": "de", "xnli": "de", "ud": "de_gsd"},
    "el": {"name": "Greek", "massive": "el-GR", "wikiann": "el", "xnli": "el", "ud": "el_gdt"},
    "ru": {"name": "Russian", "massive": "ru-RU", "wikiann": "ru", "xnli": "ru", "ud": "ru_syntagrus"},
    "ar": {"name": "Arabic", "massive": "ar-SA", "wikiann": "ar", "xnli": "ar", "ud": "ar_padt"},
    "hi": {"name": "Hindi", "massive": "hi-IN", "wikiann": "hi", "xnli": "hi", "ud": "hi_hdtb"},
    "tr": {"name": "Turkish", "massive": "tr-TR", "wikiann": "tr", "xnli": "tr", "ud": "tr_imst"},
    "vi": {"name": "Vietnamese", "massive": "vi-VN", "wikiann": "vi", "xnli": "vi", "ud": "vi_vtb"},
    "zh": {"name": "Chinese", "massive": "zh-CN", "wikiann": "zh", "xnli": "zh", "ud": "zh_gsd"},


    "sw": {"name": "Swahili", "massive": "sw-KE", "wikiann": "sw", "xnli": "sw", "ud": "swl_sslc"},
}

SOURCE_ORDER = list(LANGUAGES.keys())

TASK_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "massive": {
        "epochs": 8.0,
        "lr": 2e-5,
        "train_bs": 16,
        "eval_bs": 32,
        "max_length": 128,
        "metric": "accuracy",
        "task_label": "massive_intent",
    },
    "xnli": {
        "epochs": 5.0,
        "lr": 2e-5,
        "train_bs": 16,
        "eval_bs": 32,
        "max_length": 256,
        "metric": "accuracy",
        "task_label": "xnli_nli",
    },
    "ner": {
        "epochs": 8.0,
        "lr": 2e-5,
        "train_bs": 16,
        "eval_bs": 16,
        "max_length": 256,
        "metric": "token_accuracy",
        "task_label": "wikiann_ner",
    },
    "pos": {
        "epochs": 10.0,
        "lr": 2e-5,
        "train_bs": 16,
        "eval_bs": 16,
        "max_length": 256,
        "metric": "token_accuracy",
        "task_label": "ud_pos",
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def remove_checkpoint_dirs(out_dir: Path) -> None:
    for path in out_dir.glob("checkpoint-*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def compute_accuracy(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": float(np.mean(preds == labels))}


def compute_token_accuracy(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    mask = labels != -100
    total = int(mask.sum())
    if total == 0:
        return {"token_accuracy": 0.0}
    correct = int((preds[mask] == labels[mask]).sum())
    return {"token_accuracy": correct / total}


def feature_label_names(feature: Any) -> List[str]:
    if hasattr(feature, "names") and feature.names:
        return list(feature.names)
    if hasattr(feature, "feature") and hasattr(feature.feature, "names"):
        return list(feature.feature.names)
    raise ValueError(f"Cannot infer label names from feature: {feature}")


def token_label_field(ds, candidates: Iterable[str]) -> str:
    cols = set(ds.column_names)
    for name in candidates:
        if name in cols:
            return name
    raise ValueError(f"Cannot find label field among {list(candidates)} in columns={ds.column_names}")


def tokenize_and_align(
    examples: Dict[str, Any],
    tokenizer,
    label_field: str,
    max_length: int,
    label_all_tokens: bool = False,
) -> Dict[str, Any]:
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )
    labels = []
    for i, word_labels in enumerate(examples[label_field]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(word_labels[word_idx])
            else:
                label_ids.append(word_labels[word_idx] if label_all_tokens else -100)
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized["labels"] = labels
    return tokenized


def normalize_xnli_text(value: Any, lang: str) -> str:
    """Extract one language string from the common XNLI variants."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in (lang, "translation"):
            item = value.get(key)
            if isinstance(item, str):
                return item
            if isinstance(item, dict) and isinstance(item.get(lang), str):
                return item[lang]
        if "language" in value and "translation" in value:
            languages = value["language"]
            translations = value["translation"]
            if isinstance(languages, list) and isinstance(translations, list) and lang in languages:
                return translations[languages.index(lang)]
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and item.get("language") == lang and isinstance(item.get("translation"), str):
                return item["translation"]
    raise ValueError(f"Could not extract XNLI {lang} text from value={str(value)[:200]}")


def load_xnli_dataset(lang: str) -> DatasetDict:
    """Load XNLI for a source language, with a fallback for all-language schema."""
    errors = []
    for dataset_name in ("facebook/xnli", "xnli"):
        try:
            ds = load_dataset(dataset_name, lang)
            if "train" in ds and "validation" in ds:
                return ds
        except Exception as exc:
            errors.append(f"{dataset_name}/{lang}: {type(exc).__name__}: {exc}")

    for dataset_name in ("facebook/xnli", "xnli"):
        try:
            ds = load_dataset(dataset_name, "all_languages")
            if "train" not in ds:
                continue

            def convert(example: Dict[str, Any]) -> Dict[str, Any]:
                return {
                    "premise": normalize_xnli_text(example["premise"], lang),
                    "hypothesis": normalize_xnli_text(example["hypothesis"], lang),
                    "label": example["label"],
                }

            out = DatasetDict()
            for split in ds:
                out[split] = ds[split].map(convert, remove_columns=ds[split].column_names)
            return out
        except Exception as exc:
            errors.append(f"{dataset_name}/all_languages: {type(exc).__name__}: {exc}")
    raise RuntimeError("Failed to load XNLI. Attempts:\n" + "\n".join(errors))


def train_sequence_task(args, task_cfg: Dict[str, Any], lang_meta: Dict[str, str], out_dir: Path) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if args.task == "massive":
        ds = load_dataset("AmazonScience/massive", lang_meta["massive"])
        text_fields = ("utt",)
        label_field = "intent"
        label_names = feature_label_names(ds["train"].features[label_field])
    elif args.task == "xnli":
        ds = load_xnli_dataset(lang_meta["xnli"])
        text_fields = ("premise", "hypothesis")
        label_field = "label"
        label_names = ["entailment", "neutral", "contradiction"]
    else:
        raise ValueError(args.task)

    def tok(batch: Dict[str, Any]) -> Dict[str, Any]:
        if len(text_fields) == 1:
            encoded = tokenizer(batch[text_fields[0]], truncation=True, max_length=args.max_length)
        else:
            encoded = tokenizer(batch[text_fields[0]], batch[text_fields[1]], truncation=True, max_length=args.max_length)
        encoded["labels"] = batch[label_field]
        return encoded

    train_ds = ds["train"]
    eval_split = "validation" if "validation" in ds else "validation_matched"
    test_split = "test" if "test" in ds else eval_split
    val_ds = ds[eval_split]
    test_ds = ds[test_split]

    if args.max_train_samples:
        train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
    if args.max_eval_samples:
        val_ds = val_ds.select(range(min(args.max_eval_samples, len(val_ds))))
        test_ds = test_ds.select(range(min(args.max_eval_samples, len(test_ds))))

    train_tok = train_ds.map(tok, batched=True, remove_columns=train_ds.column_names)
    val_tok = val_ds.map(tok, batched=True, remove_columns=val_ds.column_names)
    test_tok = test_ds.map(tok, batched=True, remove_columns=test_ds.column_names)

    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )

    trainer = Trainer(
        model=model,
        args=build_training_args(args, task_cfg, out_dir),
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_accuracy,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    val_metrics = trainer.evaluate(val_tok, metric_key_prefix="eval")
    test_metrics = trainer.evaluate(test_tok, metric_key_prefix="test")
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    remove_checkpoint_dirs(out_dir)
    return {
        "label_names": label_names,
        "train_size": len(train_ds),
        "validation_size": len(val_ds),
        "test_size": len(test_ds),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def train_token_task(args, task_cfg: Dict[str, Any], lang_meta: Dict[str, str], out_dir: Path) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if args.task == "ner":
        ds = load_dataset("unimelb-nlp/wikiann", lang_meta["wikiann"])
        label_field = token_label_field(ds["train"], ("ner_tags", "tags"))
    elif args.task == "pos":
        ds = load_dataset("universal-dependencies/universal_dependencies", lang_meta["ud"], trust_remote_code=True)
        if "train" not in ds:
            raise RuntimeError(f"UD config {lang_meta['ud']} has no train split; available splits={list(ds.keys())}")
        label_field = token_label_field(ds["train"], ("upos", "xpos"))
    else:
        raise ValueError(args.task)

    eval_split = "validation" if "validation" in ds else ("dev" if "dev" in ds else "test")
    test_split = "test" if "test" in ds else eval_split
    train_ds = ds["train"]
    val_ds = ds[eval_split]
    test_ds = ds[test_split]

    if args.max_train_samples:
        train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
    if args.max_eval_samples:
        val_ds = val_ds.select(range(min(args.max_eval_samples, len(val_ds))))
        test_ds = test_ds.select(range(min(args.max_eval_samples, len(test_ds))))

    label_names = feature_label_names(train_ds.features[label_field])
    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in id2label.items()}

    def tok(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenize_and_align(batch, tokenizer, label_field, args.max_length, args.label_all_tokens)

    train_tok = train_ds.map(tok, batched=True, remove_columns=train_ds.column_names)
    val_tok = val_ds.map(tok, batched=True, remove_columns=val_ds.column_names)
    test_tok = test_ds.map(tok, batched=True, remove_columns=test_ds.column_names)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )

    trainer = Trainer(
        model=model,
        args=build_training_args(args, task_cfg, out_dir),
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=compute_token_accuracy,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    val_metrics = trainer.evaluate(val_tok, metric_key_prefix="eval")
    test_metrics = trainer.evaluate(test_tok, metric_key_prefix="test")
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    remove_checkpoint_dirs(out_dir)
    return {
        "label_names": label_names,
        "label_field": label_field,
        "train_size": len(train_ds),
        "validation_size": len(val_ds),
        "test_size": len(test_ds),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def build_training_args(args, task_cfg: Dict[str, Any], out_dir: Path) -> TrainingArguments:
    kwargs = dict(
        output_dir=str(out_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        disable_tqdm=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        fp16=torch.cuda.is_available() and not args.no_fp16,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model=task_cfg["metric"],
        greater_is_better=True,
        save_total_limit=1,
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
    )
    return TrainingArguments(**kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASK_DEFAULTS), required=True)
    parser.add_argument("--source", choices=SOURCE_ORDER, required=True)
    parser.add_argument("--model_name", default="xlm-roberta-large")
    parser.add_argument("--output_root", default="revision/exp6_transfer/models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_train_epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--logging_steps", type=int, default=25)
    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_eval_samples", type=int, default=0)
    parser.add_argument("--label_all_tokens", action="store_true")
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--resume_from_checkpoint", default="")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_cfg = TASK_DEFAULTS[args.task].copy()
    if args.num_train_epochs is None:
        args.num_train_epochs = task_cfg["epochs"]
    if args.lr is None:
        args.lr = task_cfg["lr"]
    if args.per_device_train_batch_size is None:
        args.per_device_train_batch_size = task_cfg["train_bs"]
    if args.per_device_eval_batch_size is None:
        args.per_device_eval_batch_size = task_cfg["eval_bs"]
    if args.max_length is None:
        args.max_length = task_cfg["max_length"]

    set_seed(args.seed)
    lang_meta = LANGUAGES[args.source]
    out_dir = Path(args.output_root) / task_cfg["task_label"] / args.source
    done_file = out_dir / "TRAIN_DONE.json"
    if done_file.exists() and not args.force:
        print(f"[SKIP] {args.task}/{args.source} already completed: {done_file}")
        print(json.dumps(load_json(done_file, {}), ensure_ascii=False, indent=2))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    run_info = {
        "task": args.task,
        "task_label": task_cfg["task_label"],
        "source": args.source,
        "language": lang_meta,
        "model_name": args.model_name,
        "seed": args.seed,
        "hyperparameters": {
            "num_train_epochs": args.num_train_epochs,
            "lr": args.lr,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "per_device_eval_batch_size": args.per_device_eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_length": args.max_length,
        },
    }
    save_json(out_dir / "RUN_INFO.json", run_info)
    print(json.dumps(run_info, ensure_ascii=False, indent=2))

    if args.task in {"massive", "xnli"}:
        result = train_sequence_task(args, task_cfg, lang_meta, out_dir)
    else:
        result = train_token_task(args, task_cfg, lang_meta, out_dir)

    payload = {**run_info, **result, "done": True}
    save_json(out_dir / "TRAIN_DONE.json", payload)
    print("[DONE]")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
