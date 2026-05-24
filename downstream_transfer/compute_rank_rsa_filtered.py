from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from revision.common_npz import read_npz


SOURCE_ORDER = ["en", "fr", "es", "de", "el", "ru", "ar", "hi", "tr", "vi", "zh", "sw"]




BASE_EXCLUDE = ["eu"]



LOW_ESCAPE_EXCLUDE = ["yo", "ms", "sw", "uz", "jv"]

TASKS = ["massive", "ner", "pos", "xnli"]

TASK_METRIC = {
    "massive": "accuracy",
    "ner": "token_accuracy",
    "pos": "token_accuracy",
    "xnli": "accuracy",
}

TASK_FILES = {
    "massive": "massive_zero_shot_12xmax.json",
    "ner": "ner_zero_shot_12xmax.json",
    "pos": "pos_zero_shot_12xmax.json",
    "xnli": "xnli_zero_shot_12xmax.json",
}

LANGUAGES = {
    "en": {"name": "English"},
    "fr": {"name": "French"},
    "es": {"name": "Spanish"},
    "de": {"name": "German"},
    "el": {"name": "Greek"},
    "ru": {"name": "Russian"},
    "ar": {"name": "Arabic"},
    "hi": {"name": "Hindi"},
    "tr": {"name": "Turkish"},
    "vi": {"name": "Vietnamese"},
    "zh": {"name": "Chinese"},
    "sw": {"name": "Swahili"},
}

TARGET_LANGUAGES = {
    "en": {"name": "English"},
    "de": {"name": "German"},
    "da": {"name": "Danish"},
    "sv": {"name": "Swedish"},
    "af": {"name": "Afrikaans"},
    "fr": {"name": "French"},
    "it": {"name": "Italian"},
    "es": {"name": "Spanish"},
    "pt": {"name": "Portuguese"},
    "ro": {"name": "Romanian"},
    "ru": {"name": "Russian"},
    "uk": {"name": "Ukrainian"},
    "be": {"name": "Belarusian"},
    "bg": {"name": "Bulgarian"},
    "pl": {"name": "Polish"},
    "el": {"name": "Greek"},
    "lt": {"name": "Lithuanian"},
    "lv": {"name": "Latvian"},
    "hi": {"name": "Hindi"},
    "mr": {"name": "Marathi"},
    "bn": {"name": "Bengali"},
    "fa": {"name": "Persian"},
    "fi": {"name": "Finnish"},
    "hu": {"name": "Hungarian"},
    "et": {"name": "Estonian"},
    "tr": {"name": "Turkish"},
    "az": {"name": "Azerbaijani"},
    "uz": {"name": "Uzbek"},
    "kk": {"name": "Kazakh"},
    "ky": {"name": "Kyrgyz"},
    "ar": {"name": "Arabic"},
    "id": {"name": "Indonesian"},
    "ms": {"name": "Malay"},
    "jv": {"name": "Javanese"},
    "ml": {"name": "Malayalam"},
    "zh": {"name": "Chinese"},
    "my": {"name": "Burmese"},
    "ja": {"name": "Japanese"},
    "ko": {"name": "Korean"},
    "th": {"name": "Thai"},
    "mn": {"name": "Mongolian"},
    "vi": {"name": "Vietnamese"},
    "sw": {"name": "Swahili"},
    "yo": {"name": "Yoruba"},
    "eu": {"name": "Basque"},
}


def rankdata(values):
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


def pearson(a, b):
    pairs = [
        (float(x), float(y))
        for x, y in zip(a, b)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]

    if len(pairs) < 2:
        return float("nan")

    aa, bb = zip(*pairs)
    ma = sum(aa) / len(aa)
    mb = sum(bb) / len(bb)

    da = [x - ma for x in aa]
    db = [y - mb for y in bb]

    denom = math.sqrt(sum(x * x for x in da)) * math.sqrt(sum(y * y for y in db))
    if denom == 0:
        return float("nan")

    return sum(x * y for x, y in zip(da, db)) / denom


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def finite(values):
    return [float(v) for v in values if math.isfinite(float(v))]


def finite_mean(values):
    vals = finite(values)
    return statistics.mean(vals) if vals else float("nan")


def load_transfer(path, metric):
    out = {}
    target_names = {}

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for row in data:
        if row.get("status") != "ok":
            continue
        if row.get("metric") != metric:
            continue

        target_names[row["target"]] = row["target_name"]
        out[(row["source"], row["target"])] = float(row["value"])

    return out, target_names


def load_tbls(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    langs = list(data["target_languages"])
    n = len(langs)

    mat = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    half = data.get("half_similarity") or {}

    for i, src in enumerate(langs):
        for j, tgt in enumerate(langs):
            if i != j:
                mat[i][j] = float(half.get(src, {}).get(tgt, 0.0))

    return langs, mat


def load_layered(path):
    data = read_npz(path)
    return list(data["languages"]), [int(x) for x in data["layers"]], data["similarity"]


def row_values(mat, langs, src, tgts):
    idx = {l: i for i, l in enumerate(langs)}
    return [float(mat[idx[src]][idx[t]]) for t in tgts]


def available_targets(
    transfer,
    matrix_langs,
    source_code,
    target_names,
    excluded_names,
):
    src_name = LANGUAGES[source_code]["name"]
    lang_set = set(matrix_langs)

    if src_name not in lang_set:
        return []

    out = []

    for src, tgt in transfer:
        if src != source_code:
            continue
        if tgt == source_code:
            continue

        tgt_name = target_names.get(tgt) or TARGET_LANGUAGES.get(tgt, {}).get("name", "")

        if tgt_name in excluded_names:
            continue

        if tgt_name in lang_set:
            out.append(tgt)

    return sorted(set(out))


def source_rhos_for_matrix(
    transfer,
    target_names,
    matrix_langs,
    mat,
    excluded_names,
):
    out = {}

    for src in SOURCE_ORDER:
        targets = available_targets(
            transfer=transfer,
            matrix_langs=matrix_langs,
            source_code=src,
            target_names=target_names,
            excluded_names=excluded_names,
        )

        transfer_vec = [transfer[(src, t)] for t in targets]

        sim_vec = row_values(
            mat,
            matrix_langs,
            LANGUAGES[src]["name"],
            [
                target_names.get(t) or TARGET_LANGUAGES[t]["name"]
                for t in targets
            ],
        )

        out[src] = spearman(transfer_vec, sim_vec)

    return out


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze(args):
    os.makedirs(args.out_dir, exist_ok=True)






    settings = {
        "default44": BASE_EXCLUDE,
        "filtered39": BASE_EXCLUDE + LOW_ESCAPE_EXCLUDE,
    }

    tbls_langs, tbls_mat = load_tbls(args.tbls_path)

    layered = {
        "REP": load_layered(args.rep_path),
        "CentroidSim": load_layered(args.centroid_path),
        "ANC": load_layered(args.anc_path),
    }

    csv_rows = []
    json_payload = {}

    for task in TASKS:
        transfer, file_target_names = load_transfer(
            os.path.join(args.transfer_dir, TASK_FILES[task]),
            TASK_METRIC[task],
        )

        target_names = {k: v["name"] for k, v in TARGET_LANGUAGES.items()}
        target_names.update(file_target_names)

        json_payload[task] = {}

        for setting_name, excluded_codes in settings.items():
            excluded_names = {
                TARGET_LANGUAGES[x]["name"]
                for x in excluded_codes
            }

            tbls_rhos = source_rhos_for_matrix(
                transfer,
                target_names,
                tbls_langs,
                tbls_mat,
                excluded_names,
            )

            csv_rows.append({
                "Task": task,
                "Setting": setting_name,
                "Excluded Languages": "; ".join(sorted(excluded_names)),
                "Method": "TBLS",
                "Average Layers": finite_mean(tbls_rhos.values()),
                "Min Layers": "",
                "Max Layers": "",
                "Best Layer": "",
                "Best Layer rho": "",
                "Worst Layer": "",
                "Worst Layer rho": "",
            })

            json_payload[task][setting_name] = {
                "excluded_languages": sorted(excluded_names),
                "TBLS": {
                    "source_rhos": tbls_rhos,
                    "mean_rho": finite_mean(tbls_rhos.values()),
                },
            }

            for method, (langs, layers, mats) in layered.items():
                layer_scores = []

                for layer, mat in zip(layers, mats):
                    rhos = source_rhos_for_matrix(
                        transfer,
                        target_names,
                        langs,
                        mat,
                        excluded_names,
                    )

                    layer_scores.append({
                        "layer": layer,
                        "rho": finite_mean(rhos.values()),
                    })

                valid = [x for x in layer_scores if math.isfinite(x["rho"])]

                best = max(valid, key=lambda x: x["rho"])
                worst = min(valid, key=lambda x: x["rho"])

                csv_rows.append({
                    "Task": task,
                    "Setting": setting_name,
                    "Excluded Languages": "; ".join(sorted(excluded_names)),
                    "Method": method,
                    "Average Layers": finite_mean(x["rho"] for x in valid),
                    "Min Layers": min(x["rho"] for x in valid),
                    "Max Layers": max(x["rho"] for x in valid),
                    "Best Layer": best["layer"],
                    "Best Layer rho": best["rho"],
                    "Worst Layer": worst["layer"],
                    "Worst Layer rho": worst["rho"],
                })

                json_payload[task][setting_name][method] = {
                    "layer_scores": layer_scores,
                    "average_over_layers": finite_mean(x["rho"] for x in valid),
                    "best_layer": best,
                    "worst_layer": worst,
                }

    csv_path = os.path.join(args.out_dir, "rank_rsa_summary_default44_filtered39.csv")
    json_path = os.path.join(args.out_dir, "rank_rsa_summary_default44_filtered39.json")

    write_csv(
        csv_path,
        csv_rows,
        [
            "Task",
            "Setting",
            "Excluded Languages",
            "Method",
            "Average Layers",
            "Min Layers",
            "Max Layers",
            "Best Layer",
            "Best Layer rho",
            "Worst Layer",
            "Worst Layer rho",
        ],
    )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, ensure_ascii=False, indent=2)

    print(csv_path)
    print(json_path)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--transfer-dir",
        default="revision/results/exp6_transferability",
    )

    parser.add_argument(
        "--out-dir",
        default="revision/results/exp6_transferability/zero-shot-transferability-default44-filtered39",
    )

    parser.add_argument(
        "--tbls-path",
        default="Models_LPD/XLM-L/flores45/language_similarity_xlmr.json",
    )

    parser.add_argument(
        "--rep-path",
        default="revision/results/exp6_transferability/xlmr_rep_similarity_45.npz",
    )

    parser.add_argument(
        "--centroid-path",
        default="revision/results/exp3_centroid_centered/xlmr/centroid_similarity.npz",
    )

    parser.add_argument(
        "--anc-path",
        default="revision/results/exp4_anc/xlmr/anc_similarity.npz",
    )

    return parser.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
