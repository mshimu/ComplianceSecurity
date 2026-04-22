##################################################################################
# Old evaluation with HGT & Baseline
##################################################################################

import os
import sys
import json
import math
import random
from typing import Dict, List, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from AnalysisApp.graph_loader import load_resources

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


SEED = 42
TOP_K_VALUES = [1, 3, 5, 10]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def build_ground_truth(data) -> Dict[int, Set[int]]:
    edge_type = ("cis_control", "mapped_to", "aws_rule")
    gt: Dict[int, Set[int]] = {}

    if edge_type not in data.edge_types:
        return gt

    edge_index = data[edge_type].edge_index.cpu()
    for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        gt.setdefault(int(s), set()).add(int(d))
    return gt


def split_cis_controls(cis_indices: List[int], train_ratio: float = 0.7, val_ratio: float = 0.1):
    cis_indices = cis_indices[:]
    random.shuffle(cis_indices)

    n = len(cis_indices)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_ids = cis_indices[:n_train]
    val_ids = cis_indices[n_train:n_train + n_val]
    test_ids = cis_indices[n_train + n_val:]
    return train_ids, val_ids, test_ids


def precision_at_k(predicted: List[int], truth: Set[int], k: int) -> float:
    topk = predicted[:k]
    if k == 0:
        return 0.0
    hits = sum(1 for x in topk if x in truth)
    return hits / k


def recall_at_k(predicted: List[int], truth: Set[int], k: int) -> float:
    topk = predicted[:k]
    if not truth:
        return 0.0
    hits = sum(1 for x in topk if x in truth)
    return hits / len(truth)


def hits_at_k(predicted: List[int], truth: Set[int], k: int) -> float:
    topk = predicted[:k]
    return 1.0 if any(x in truth for x in topk) else 0.0


def mrr(predicted: List[int], truth: Set[int]) -> float:
    for rank, x in enumerate(predicted, start=1):
        if x in truth:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(predicted: List[int], truth: Set[int], k: int) -> float:
    topk = predicted[:k]
    dcg = 0.0
    for i, x in enumerate(topk, start=1):
        if x in truth:
            dcg += 1.0 / math.log2(i + 1)

    ideal_hits = min(len(truth), k)
    if ideal_hits == 0:
        return 0.0

    idcg = 0.0
    for i in range(1, ideal_hits + 1):
        idcg += 1.0 / math.log2(i + 1)

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rankings(
    rankings: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    test_ids: List[int]
):
    metrics = {f"precision@{k}": [] for k in TOP_K_VALUES}
    metrics.update({f"recall@{k}": [] for k in TOP_K_VALUES})
    metrics.update({f"hits@{k}": [] for k in TOP_K_VALUES})
    metrics.update({f"ndcg@{k}": [] for k in TOP_K_VALUES})
    metrics["mrr"] = []

    for cis_idx in test_ids:
        truth = ground_truth.get(cis_idx, set())
        if not truth:
            continue

        predicted = rankings[cis_idx]

        for k in TOP_K_VALUES:
            metrics[f"precision@{k}"].append(precision_at_k(predicted, truth, k))
            metrics[f"recall@{k}"].append(recall_at_k(predicted, truth, k))
            metrics[f"hits@{k}"].append(hits_at_k(predicted, truth, k))
            metrics[f"ndcg@{k}"].append(ndcg_at_k(predicted, truth, k))

        metrics["mrr"].append(mrr(predicted, truth))

    return {k: float(np.mean(v)) if v else 0.0 for k, v in metrics.items()}


def build_text_maps(resources):
    cis_meta = resources["cis_meta"]
    aws_meta = resources["aws_meta"]
    cis_to_idx = resources["cis_to_idx"]
    aws_to_idx = resources["aws_to_idx"]
    idx_to_aws = resources["idx_to_aws"]

    cis_texts = {}
    for cis_id, cis_idx in cis_to_idx.items():
        meta = cis_meta.get(cis_id, {})
        title = meta.get("title", "")
        desc = meta.get("description", "")
        cis_texts[cis_idx] = f"{title}. {desc}".strip()

    aws_texts = {}
    for aws_idx, rule_name in idx_to_aws.items():
        meta = aws_meta.get(rule_name, {})
        identifier = meta.get("identifier", "")
        desc = meta.get("description", "")
        aws_texts[aws_idx] = f"{rule_name}. {identifier}. {desc}".strip()

    return cis_texts, aws_texts


def run_tfidf_baseline(resources, test_ids: List[int]) -> Dict[int, List[int]]:
    cis_texts, aws_texts = build_text_maps(resources)

    all_docs = list(cis_texts.values()) + list(aws_texts.values())
    vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
    X = vectorizer.fit_transform(all_docs)

    n_cis = len(cis_texts)
    cis_matrix = X[:n_cis]
    aws_matrix = X[n_cis:]

    sorted_cis_indices = sorted(cis_texts.keys())
    sorted_aws_indices = sorted(aws_texts.keys())

    rankings = {}
    for row_i, cis_idx in enumerate(sorted_cis_indices):
        if cis_idx not in test_ids:
            continue

        sims = cosine_similarity(cis_matrix[row_i], aws_matrix).flatten()
        ranked_pos = np.argsort(-sims)
        rankings[cis_idx] = [sorted_aws_indices[p] for p in ranked_pos]

    return rankings


def run_sbert_baseline(resources, test_ids: List[int], model_name: str = "all-mpnet-base-v2") -> Dict[int, List[int]]:
    if SentenceTransformer is None:
        raise ImportError("sentence-transformers is not installed.")

    cis_texts, aws_texts = build_text_maps(resources)
    sorted_cis_indices = sorted(cis_texts.keys())
    sorted_aws_indices = sorted(aws_texts.keys())

    model = SentenceTransformer(model_name)

    cis_emb = model.encode([cis_texts[i] for i in sorted_cis_indices], convert_to_numpy=True, normalize_embeddings=True)
    aws_emb = model.encode([aws_texts[i] for i in sorted_aws_indices], convert_to_numpy=True, normalize_embeddings=True)

    sim_matrix = np.matmul(cis_emb, aws_emb.T)

    rankings = {}
    for row_i, cis_idx in enumerate(sorted_cis_indices):
        if cis_idx not in test_ids:
            continue

        ranked_pos = np.argsort(-sim_matrix[row_i])
        rankings[cis_idx] = [sorted_aws_indices[p] for p in ranked_pos]

    return rankings


def pretty_print(title: str, summary: Dict[str, float]):
    print(f"\n===== {title} =====")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")


def main():
    set_seed(SEED)

    resources = load_resources()
    data = resources["data"]

    ground_truth = build_ground_truth(data)
    cis_indices = sorted(list(ground_truth.keys()))
    train_ids, val_ids, test_ids = split_cis_controls(cis_indices)

    print("Total CIS with ground-truth mappings:", len(cis_indices))
    print("Train:", len(train_ids), "Val:", len(val_ids), "Test:", len(test_ids), flush=True)

    tfidf_rankings = run_tfidf_baseline(resources, test_ids)
    tfidf_summary = evaluate_rankings(tfidf_rankings, ground_truth, test_ids)
    pretty_print("Baseline: TF-IDF", tfidf_summary)

    sbert_summary = None
    try:
        sbert_rankings = run_sbert_baseline(resources, test_ids)
        sbert_summary = evaluate_rankings(sbert_rankings, ground_truth, test_ids)
        pretty_print("Baseline: SBERT Cosine", sbert_summary)
    except Exception as e:
        print(f"\nSBERT baseline skipped: {e}")

    out_dir = "Database/CyberSecurity/evaluation"
    os.makedirs(out_dir, exist_ok=True)

    out = {
        "tfidf": tfidf_summary,
        "sbert": sbert_summary,
        "test_size": len(test_ids),
        "top_k_values": TOP_K_VALUES
    }

    out_path = os.path.join(out_dir, "eval_baselines.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved baseline results to: {out_path}")


if __name__ == "__main__":
    main()