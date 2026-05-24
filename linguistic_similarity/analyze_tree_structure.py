"""Exp14: linguistic-structure recovery with real gold tree and polytomy collapse.

This version follows the newer MATLAB-style analysis more closely:

- real gold genealogy Newick tree;
- Basque excluded;
- FLORES only;
- averaged 5-model TBLS matrix;
- all layers for representation baselines;
- average-linkage clustering with near-equal merge collapse;
- graph leaf-distance comparison;
- random symmetric similarity-matrix baseline.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
from collections import deque
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from revision.common_npz import read_npz


OUT_DIR = os.path.join(PROJECT_ROOT, "revision/results/exp14_linguistic_structure")
GOLD_NEWICK = os.path.join(
    PROJECT_ROOT,
    "revision/exp14_linguistic_structure/gold_subtree_45_ENGLISH.newick",
)

EXCLUDED_LANGUAGES = {"Basque"}
TOLS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
RANDOM_REPEATS = 100
RANDOM_SEED = 1414

TBLS_PATHS = {
    "mGPT": "Models_LPD/mGPT/flores-st-mc4-45/language_similarity_mgpt_switchN2.json",
    "mT5": "Models_LPD/mt5/flores-st-mc4-45-noisyv3/language_similarity_mt5.json",
    "XLM-R": "Models_LPD/XLM-L/flores45/language_similarity_xlmr.json",
    "Qwen3": "Models_LPD/Qwen3/Flores45/language_similarity_qwen.json",
    "Apertus": "Models_LPD/Apertus/Flores45/language_similarity_apertus.json",
}

BASELINE_PATHS = {
    "mGPT": {
        "CentroidSim": "revision/results/exp3_centroid_centered/mgpt/centroid_similarity.npz",
        "CenteredSim": "revision/results/exp3_centroid_centered/mgpt/centered_similarity.npz",
        "ANC": "revision/results/exp4_anc/mgpt/anc_similarity.npz",
    },
    "mT5": {
        "CentroidSim": "revision/results/exp3_centroid_centered/mt5/centroid_similarity.npz",
        "CenteredSim": "revision/results/exp3_centroid_centered/mt5/centered_similarity.npz",
        "ANC": "revision/results/exp4_anc/mt5/anc_similarity.npz",
    },
    "XLM-R": {
        "REP": "revision/results/exp6_transferability/xlmr_rep_similarity_45.npz",
        "CentroidSim": "revision/results/exp3_centroid_centered/xlmr/centroid_similarity.npz",
        "CenteredSim": "revision/results/exp3_centroid_centered/xlmr/centered_similarity.npz",
        "ANC": "revision/results/exp4_anc/xlmr/anc_similarity.npz",
    },
    "Qwen3": {
        "CentroidSim": "revision/results/exp3_centroid_centered/qwen3/centroid_similarity.npz",
        "CenteredSim": "revision/results/exp3_centroid_centered/qwen3/centered_similarity.npz",
        "ANC": "revision/results/exp4_anc/qwen3/anc_similarity.npz",
    },
    "Apertus": {
        "CentroidSim": "revision/results/exp3_centroid_centered/apertus/centroid_similarity.npz",
        "CenteredSim": "revision/results/exp3_centroid_centered/apertus/centered_similarity.npz",
        "ANC": "revision/results/exp4_anc/apertus/anc_similarity.npz",
    },
}

REP_EMBEDDING_PATHS = {
    "mGPT": "Embeddings/results/mGPT",
    "mT5": "Embeddings/results/mt5-L-enc",
    "Qwen3": "Embeddings/results/Qwen3-8B",
    "Apertus": "Embeddings/results/Apertus",
}

LANG_CODE_TO_NAME = {
    "mya_Mymr": "Burmese",
    "fin_Latn": "Finnish",
    "hun_Latn": "Hungarian",
    "ron_Latn": "Romanian",
    "fra_Latn": "French",
    "ita_Latn": "Italian",
    "por_Latn": "Portuguese",
    "spa_Latn": "Spanish",
    "deu_Latn": "German",
    "dan_Latn": "Danish",
    "eng_Latn": "English",
    "tur_Latn": "Turkish",
    "ind_Latn": "Indonesian",
    "zsm_Latn": "Malay",
    "swh_Latn": "Swahili",
    "lit_Latn": "Lithuanian",
    "pol_Latn": "Polish",
    "mar_Deva": "Marathi",
    "mal_Mlym": "Malayalam",
    "ben_Beng": "Bengali",
    "zho_Hant": "Chinese",
    "zho_Hans": "Chinese",
    "vie_Latn": "Vietnamese",
    "kaz_Cyrl": "Kazakh",
    "kir_Cyrl": "Kyrgyz",
    "bul_Cyrl": "Bulgarian",
    "rus_Cyrl": "Russian",
    "bel_Cyrl": "Belarusian",
    "ukr_Cyrl": "Ukrainian",
    "ell_Grek": "Greek",
    "jpn_Jpan": "Japanese",
    "kor_Hang": "Korean",
    "afr_Latn": "Afrikaans",
    "arb_Arab": "Arabic",
    "azj_Latn": "Azerbaijani",
    "eus_Latn": "Basque",
    "est_Latn": "Estonian",
    "hin_Deva": "Hindi",
    "jav_Latn": "Javanese",
    "lvs_Latn": "Latvian",
    "khk_Cyrl": "Mongolian",
    "pes_Arab": "Persian",
    "swe_Latn": "Swedish",
    "tha_Thai": "Thai",
    "uzn_Latn": "Uzbek",
    "yor_Latn": "Yoruba",
}


class NewickNode:
    def __init__(self, name: str = "", length: Optional[float] = None):
        self.name = name
        self.length = length
        self.children: List["NewickNode"] = []


def write_csv(path: str, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_newick(text: str) -> NewickNode:
    text = text.strip()
    if text.endswith(";"):
        text = text[:-1]
    pos = 0

    def parse_name_length() -> Tuple[str, Optional[float]]:
        nonlocal pos
        start = pos
        while pos < len(text) and text[pos] not in ",():":
            pos += 1
        name = text[start:pos].strip()
        length = None
        if pos < len(text) and text[pos] == ":":
            pos += 1
            start = pos
            while pos < len(text) and text[pos] not in ",()":
                pos += 1
            raw = text[start:pos].strip()
            length = float(raw) if raw else None
        return name, length

    def parse_node() -> NewickNode:
        nonlocal pos
        if pos < len(text) and text[pos] == "(":
            pos += 1
            node = NewickNode()
            while True:
                node.children.append(parse_node())
                if pos >= len(text):
                    break
                if text[pos] == ",":
                    pos += 1
                    continue
                if text[pos] == ")":
                    pos += 1
                    break
            node.name, node.length = parse_name_length()
            return node
        name, length = parse_name_length()
        return NewickNode(name=name, length=length)

    root = parse_node()
    if pos != len(text):
        raise ValueError(f"Unparsed Newick suffix at position {pos}: {text[pos:pos+40]}")
    return root


def leaf_names(node: NewickNode) -> List[str]:
    if not node.children:
        return [node.name]
    out: List[str] = []
    for child in node.children:
        out.extend(leaf_names(child))
    return out


def gold_graph(root: NewickNode, langs: Sequence[str]) -> Tuple[Dict[int, List[int]], Dict[str, int]]:
    """Build an unweighted graph from the gold tree, pruning excluded leaves."""
    lang_set = set(langs)
    graph: Dict[int, List[int]] = {}
    leaf_ids: Dict[str, int] = {}
    next_id = 0

    def new_node() -> int:
        nonlocal next_id
        node_id = next_id
        next_id += 1
        graph[node_id] = []
        return node_id

    def add_edge(a: int, b: int) -> None:
        graph[a].append(b)
        graph[b].append(a)

    def build(node: NewickNode) -> Optional[int]:
        if not node.children:
            if node.name not in lang_set:
                return None
            node_id = new_node()
            leaf_ids[node.name] = node_id
            return node_id
        child_ids = [build(child) for child in node.children]
        child_ids = [x for x in child_ids if x is not None]
        if not child_ids:
            return None
        if len(child_ids) == 1:
            return child_ids[0]
        node_id = new_node()
        for child_id in child_ids:
            add_edge(node_id, child_id)
        return node_id

    build(root)
    missing = sorted(set(langs) - set(leaf_ids))
    if missing:
        raise ValueError(f"Gold tree is missing languages: {missing}")
    return graph, leaf_ids


def bfs_distances(graph: Dict[int, List[int]], start: int) -> Dict[int, int]:
    dist = {start: 0}
    q = deque([start])
    while q:
        node = q.popleft()
        for nb in graph[node]:
            if nb not in dist:
                dist[nb] = dist[node] + 1
                q.append(nb)
    return dist


def leaf_distance_vector(graph: Dict[int, List[int]], leaf_ids: Dict[str, int], langs: Sequence[str]) -> List[float]:
    dists = {lang: bfs_distances(graph, leaf_ids[lang]) for lang in langs}
    vec: List[float] = []
    for i, a in enumerate(langs):
        for b in langs[i + 1 :]:
            vec.append(float(dists[a][leaf_ids[b]]))
    return vec


def rankdata(values: Sequence[float]) -> List[float]:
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
    if len(pairs) < 2:
        return float("nan")
    aa, bb = zip(*pairs)
    ma, mb = sum(aa) / len(aa), sum(bb) / len(bb)
    da = [x - ma for x in aa]
    db = [y - mb for y in bb]
    denom = math.sqrt(sum(x * x for x in da)) * math.sqrt(sum(y * y for y in db))
    return float("nan") if denom == 0 else sum(x * y for x, y in zip(da, db)) / denom


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 2:
        return float("nan")
    aa, bb = zip(*pairs)
    return pearson(rankdata(aa), rankdata(bb))


def normalized_mse(pred: Sequence[float], gold: Sequence[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(pred, gold) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if not pairs:
        return float("nan")
    mse = mean((x - y) ** 2 for x, y in pairs)
    denom = mean(y * y for _, y in pairs)
    return float("nan") if denom == 0 else mse / denom


def subset_matrix(langs: Sequence[str], mat: Sequence[Sequence[float]], keep: Sequence[str]) -> List[List[float]]:
    idx = {lang: i for i, lang in enumerate(langs)}
    return [[float(mat[idx[a]][idx[b]]) for b in keep] for a in keep]


def clean_similarity(mat: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(mat)
    vals = [
        float(mat[i][j])
        for i in range(n)
        for j in range(n)
        if i != j and math.isfinite(float(mat[i][j]))
    ]
    lo, hi = min(vals), max(vals)
    out: List[List[float]] = []
    for i in range(n):
        row = []
        for j in range(n):
            v = float(mat[i][j])
            if not math.isfinite(v):
                v = lo
            if i != j and hi > lo:
                v = (v - lo) / (hi - lo)
            if i == j:
                v = 1.0
            row.append(max(0.0, min(1.0, v)))
        out.append(row)
    return out


def load_tbls_matrix(path: str) -> Tuple[List[str], List[List[float]]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    langs = list(data["target_languages"])
    n = len(langs)
    mat = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    full = data.get("full_similarity") or {}
    half = data.get("half_similarity") or {}
    for i, a in enumerate(langs):
        for j, b in enumerate(langs):
            if i == j:
                continue
            key = "__".join(sorted([a, b]))
            if key in full:
                mat[i][j] = float(full[key])
            else:
                mat[i][j] = float(half.get(a, {}).get(b, 0.0)) + float(half.get(b, {}).get(a, 0.0))
    return langs, mat


def mean_tbls_matrix(paths: Dict[str, str], keep: Sequence[str]) -> List[List[float]]:
    mats = []
    for rel_path in paths.values():
        langs, mat = load_tbls_matrix(os.path.join(PROJECT_ROOT, rel_path))
        missing = sorted(set(keep) - set(langs))
        if missing:
            raise ValueError(f"TBLS matrix {rel_path} missing languages: {missing}")
        mats.append(subset_matrix(langs, mat, keep))
    n = len(keep)
    return [[mean(m[i][j] for m in mats) for j in range(n)] for i in range(n)]


def load_layered(path: str) -> Tuple[List[str], List[int], List[List[List[float]]]]:
    data = read_npz(path)
    return list(data["languages"]), [int(x) for x in data["layers"]], data["similarity"]


def load_embedding_rep_layered(dir_path: str, keep: Sequence[str]) -> Tuple[List[str], List[int], List[List[List[float]]]]:
    with open(os.path.join(dir_path, "lang_codes.json"), "r", encoding="utf-8") as f:
        payload = json.load(f)
    codes = payload["lang_codes"] if isinstance(payload, dict) else payload
    names = [LANG_CODE_TO_NAME.get(code) for code in codes]
    data = read_npz(os.path.join(dir_path, "layerwise_langsim.npz"))
    sims = data["sims"]
    keep = list(keep)
    name_to_indices: Dict[str, List[int]] = {}
    for i, name in enumerate(names):
        if name in keep:
            name_to_indices.setdefault(name, []).append(i)
    missing = sorted(set(keep) - set(name_to_indices))
    if missing:
        raise ValueError(f"REP embeddings {dir_path} missing languages: {missing}")

    mats: List[List[List[float]]] = []
    filtered_layers = []
    for layer_idx, mat in enumerate(sims):
        out = []
        for a in keep:
            row = []
            ia = name_to_indices[a]
            for b in keep:
                ib = name_to_indices[b]
                vals = [float(mat[i][j]) for i in ia for j in ib]
                row.append(mean(vals))
            out.append(row)
        finite_offdiag = [
            float(out[i][j])
            for i in range(len(out))
            for j in range(len(out))
            if i != j and math.isfinite(float(out[i][j]))
        ]
        if not finite_offdiag:
            continue
        mats.append(out)
        filtered_layers.append(layer_idx)
    layers = filtered_layers
    return keep, layers, mats


def average_linkage_merges(sim: Sequence[Sequence[float]]) -> List[dict]:
    sim = clean_similarity(sim)
    n = len(sim)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            sij = (float(sim[i][j]) + float(sim[j][i])) / 2.0
            dist[i][j] = max(0.0, 1.0 - sij)

    clusters: Dict[int, List[int]] = {i: [i] for i in range(n)}
    merges: List[dict] = []
    next_id = n
    while len(clusters) > 1:
        ids = sorted(clusters)
        best_d = None
        best_pair = None
        for p, a in enumerate(ids):
            ca = clusters[a]
            for b in ids[p + 1 :]:
                cb = clusters[b]
                d = sum(dist[i][j] for i in ca for j in cb) / (len(ca) * len(cb))
                if best_d is None or d < best_d - 1e-15 or (abs(d - best_d) <= 1e-15 and (a, b) < best_pair):
                    best_d = d
                    best_pair = (a, b)
        assert best_pair is not None and best_d is not None
        a, b = best_pair
        clusters[next_id] = clusters.pop(a) + clusters.pop(b)
        merges.append({"id": next_id, "children": [a, b], "height": float(best_d)})
        next_id += 1
    return merges


def collapsed_cluster_graph(n_leaves: int, merges: Sequence[dict], tol: float) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    info: Dict[int, dict] = {i: {"height": 0.0, "children": []} for i in range(n_leaves)}
    for merge in merges:
        info[merge["id"]] = {"height": merge["height"], "children": list(merge["children"])}
    root = merges[-1]["id"]
    graph: Dict[int, List[int]] = {}
    leaf_ids = {i: i for i in range(n_leaves)}
    next_id = n_leaves

    def new_internal() -> int:
        nonlocal next_id
        node_id = next_id
        next_id += 1
        graph.setdefault(node_id, [])
        return node_id

    for i in range(n_leaves):
        graph.setdefault(i, [])

    def add_edge(a: int, b: int) -> None:
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)

    def collect_children(node_id: int, parent_height: float) -> List[int]:
        node = info[node_id]
        if not node["children"]:
            return [node_id]
        if abs(parent_height - float(node["height"])) <= tol:
            out: List[int] = []
            for child in node["children"]:
                out.extend(collect_children(child, parent_height))
            return out
        return [build(node_id)]

    def build(node_id: int) -> int:
        node = info[node_id]
        if not node["children"]:
            return node_id
        this = new_internal()
        for child in node["children"]:
            for collapsed_child in collect_children(child, float(node["height"])):
                add_edge(this, collapsed_child)
        return this

    build(root)
    return graph, leaf_ids


def evaluate_similarity(
    sim: Sequence[Sequence[float]],
    gold_vec: Sequence[float],
    tol: float,
) -> Tuple[float, float]:
    merges = average_linkage_merges(sim)
    graph, leaf_ids = collapsed_cluster_graph(len(sim), merges, tol)
    pred_vec = leaf_distance_vector(graph, {str(i): leaf_ids[i] for i in range(len(sim))}, [str(i) for i in range(len(sim))])
    return spearman(pred_vec, gold_vec), normalized_mse(pred_vec, gold_vec)


def random_symmetric_matrix(n: int, rng: random.Random) -> List[List[float]]:
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        mat[i][i] = 1.0
        for j in range(i + 1, n):
            v = rng.random()
            mat[i][j] = v
            mat[j][i] = v
    return mat


def random_baselines(n: int, gold_vec: Sequence[float]) -> Dict[float, dict]:

    rng = random.Random(RANDOM_SEED)
    values: Dict[float, Dict[str, List[float]]] = {tol: {"spearman": [], "norm_mse": []} for tol in TOLS}
    for _ in range(RANDOM_REPEATS):
        mat = random_symmetric_matrix(n, rng)
        merges = average_linkage_merges(mat)
        for tol in TOLS:
            graph, leaf_ids = collapsed_cluster_graph(n, merges, tol)
            pred_vec = leaf_distance_vector(graph, {str(i): leaf_ids[i] for i in range(n)}, [str(i) for i in range(n)])
            values[tol]["spearman"].append(spearman(pred_vec, gold_vec))
            values[tol]["norm_mse"].append(normalized_mse(pred_vec, gold_vec))
    out = {}
    for tol in TOLS:
        out[tol] = {
            "rand_spearman_mean": mean(values[tol]["spearman"]),
            "rand_spearman_std": pstdev(values[tol]["spearman"]),
            "rand_norm_mse_mean": mean(values[tol]["norm_mse"]),
            "rand_norm_mse_std": pstdev(values[tol]["norm_mse"]),
        }
    return out


def row_for(method: str, model: str, layer: object, tol: float, sim: Sequence[Sequence[float]], gold_vec: Sequence[float], rand: dict, n: int) -> dict:
    rho, mse = evaluate_similarity(sim, gold_vec, tol)
    rb = rand[tol]
    return {
        "method": method,
        "model": model,
        "layer": layer,
        "tol": tol,
        "spearman": rho,
        "norm_mse": mse,
        "rand_spearman_mean": rb["rand_spearman_mean"],
        "rand_spearman_std": rb["rand_spearman_std"],
        "rand_norm_mse_mean": rb["rand_norm_mse_mean"],
        "rand_norm_mse_std": rb["rand_norm_mse_std"],
        "num_languages": n,
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(GOLD_NEWICK, "r", encoding="utf-8") as f:
        gold_root = parse_newick(f.read())

    gold_langs = sorted(x for x in leaf_names(gold_root) if x not in EXCLUDED_LANGUAGES)
    gold_g, gold_leaf_ids = gold_graph(gold_root, gold_langs)
    gold_vec = leaf_distance_vector(gold_g, gold_leaf_ids, gold_langs)
    rand = random_baselines(len(gold_langs), gold_vec)

    rows: List[dict] = []

    for model, rel_path in TBLS_PATHS.items():
        langs, mat = load_tbls_matrix(os.path.join(PROJECT_ROOT, rel_path))
        missing = sorted(set(gold_langs) - set(langs))
        if missing:
            raise ValueError(f"TBLS matrix {rel_path} missing languages: {missing}")
        sub = subset_matrix(langs, mat, gold_langs)
        for tol in TOLS:
            rows.append(row_for("TBLS", model, "", tol, sub, gold_vec, rand, len(gold_langs)))

    mean_tbls = mean_tbls_matrix(TBLS_PATHS, gold_langs)
    for tol in TOLS:
        rows.append(row_for("TBLS-Mean", "mean_5_flores_models", "", tol, mean_tbls, gold_vec, rand, len(gold_langs)))

    for model, rel_dir in REP_EMBEDDING_PATHS.items():
        rep_dir = os.path.join(PROJECT_ROOT, rel_dir)
        if not os.path.exists(rep_dir):
            continue
        langs, layers, mats = load_embedding_rep_layered(rep_dir, gold_langs)
        for layer, mat in zip(layers, mats):
            for tol in TOLS:
                rows.append(row_for("REP", model, layer, tol, mat, gold_vec, rand, len(gold_langs)))

    for model, methods in BASELINE_PATHS.items():
        for method, rel_path in methods.items():
            full_path = os.path.join(PROJECT_ROOT, rel_path)
            if not os.path.exists(full_path):
                continue
            langs, layers, mats = load_layered(full_path)
            missing = sorted(set(gold_langs) - set(langs))
            if missing:
                raise ValueError(f"{method}/{model} missing languages: {missing}")
            for layer, mat in zip(layers, mats):
                sub = subset_matrix(langs, mat, gold_langs)
                for tol in TOLS:
                    rows.append(row_for(method, model, layer, tol, sub, gold_vec, rand, len(gold_langs)))

    fieldnames = [
        "method",
        "model",
        "layer",
        "tol",
        "spearman",
        "norm_mse",
        "rand_spearman_mean",
        "rand_spearman_std",
        "rand_norm_mse_mean",
        "rand_norm_mse_std",
        "num_languages",
    ]
    out_csv = os.path.join(OUT_DIR, "linguistic_structure_revised_flores.csv")
    write_csv(out_csv, rows, fieldnames)

    metadata = {
        "gold_newick": GOLD_NEWICK,
        "excluded_languages": sorted(EXCLUDED_LANGUAGES),
        "language_order": gold_langs,
        "tolerances": TOLS,
        "random_repeats": RANDOM_REPEATS,
        "random_baseline": "uniform random symmetric similarity matrices with diagonal 1.0",
        "main_metric": "Spearman correlation between upper-triangle graph leaf-distance vectors",
        "norm_mse": "mean squared error divided by mean squared gold leaf-distance",
        "rows": len(rows),
        "csv": out_csv,
    }
    with open(os.path.join(OUT_DIR, "linguistic_structure_revised_flores_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(rows)} rows to {out_csv}")
    print("CSV columns:")
    for name in fieldnames:
        print(f"  - {name}")
    print("\nExample rows:")
    for row in rows[:5]:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
