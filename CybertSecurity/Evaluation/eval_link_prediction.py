#############################################################################
# HGT Experiment: Old link prediction evaluation
#############################################################################

import os
import sys
import math
import json
import random
from typing import Dict, List, Set, Tuple
import torch
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from evaluation_loader import load_resources, compute_embeddings
from AnalysisApp.graph_utils import get_cis_risks, get_aws_risks, get_existing_rule_neighbors, weighted_sum
from AnalysisApp.support_analysis import get_aligned_overlap, compute_support_score


SEED = 42
TOP_K_VALUES = [1, 3, 5, 10]
EVAL_MODE = "all_candidates"   # "all_candidates" or "sampled_negatives"
NEGATIVE_SAMPLE_SIZE = 100     # used only if EVAL_MODE == "sampled_negatives"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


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


def get_direct_and_aligned_overlap_counts(
    cis_risk_ids: Set[int],
    aws_risk_ids: Set[int],
    idx_to_risk: Dict[int, str],
    use_alignment: bool = True
) -> Tuple[int, int, float]:
    cis_risk_names = [idx_to_risk[r] for r in cis_risk_ids]
    aws_risk_names = [idx_to_risk[r] for r in aws_risk_ids]

    direct_overlap_names, aligned_overlap_names = get_aligned_overlap(cis_risk_names, aws_risk_names)

    direct_overlap_ids = {
        r for r in cis_risk_ids
        if idx_to_risk[r] in direct_overlap_names
    }

    aligned_overlap_ids = set()
    if use_alignment:
        aligned_overlap_ids = {
            r for r in cis_risk_ids
            if idx_to_risk[r] in aligned_overlap_names
        }

    overlap_weight = weighted_sum([idx_to_risk[r] for r in direct_overlap_ids | aligned_overlap_ids])

    return len(direct_overlap_ids), len(aligned_overlap_ids - direct_overlap_ids), overlap_weight


def score_all_aws_for_cis(cis_idx: int, z_dict, data, model) -> torch.Tensor:
    aws_emb = z_dict["aws_rule"]
    cis_emb = z_dict["cis_control"]

    with torch.no_grad():
        cis_vec = cis_emb[cis_idx].repeat(aws_emb.shape[0], 1)
        pair = torch.cat([cis_vec, aws_emb], dim=1)
        scores = model.scorer(pair).squeeze(-1)

    return scores.detach().cpu()


def rank_candidates_for_cis(
    cis_idx: int,
    resources,
    z_dict,
    gt_for_cis: Set[int],
    mode: str = "full",
    negative_sample_size: int = 100,
    use_alignment: bool = True,
    use_support_score: bool = True,
    use_model_score: bool = True
) -> List[Tuple[int, float]]:
    data = resources["data"]
    model = resources["model"]
    idx_to_risk = resources["idx_to_risk"]

    all_aws_indices = list(resources["idx_to_aws"].keys())
    existing_neighbors = get_existing_rule_neighbors(data).get(cis_idx, set())
    cis_risk_ids = get_cis_risks(data, cis_idx)

    raw_scores = score_all_aws_for_cis(cis_idx, z_dict, data, model)

    if mode == "sampled":
        negatives = [idx for idx in all_aws_indices if idx not in gt_for_cis]
        sampled_negatives = random.sample(
            negatives,
            min(negative_sample_size, len(negatives))
        )
        candidate_indices = sorted(set(sampled_negatives) | set(gt_for_cis))
    else:
        candidate_indices = all_aws_indices

    ranked: List[Tuple[int, float]] = []

    for aws_idx in candidate_indices:
        raw_score = float(raw_scores[aws_idx].item()) if use_model_score else 0.0
        aws_risk_ids = get_aws_risks(data, aws_idx)

        direct_count, aligned_count, overlap_weight = get_direct_and_aligned_overlap_counts(
            cis_risk_ids=cis_risk_ids,
            aws_risk_ids=aws_risk_ids,
            idx_to_risk=idx_to_risk,
            use_alignment=use_alignment
        )

        heuristic_score = overlap_weight

        if use_support_score:
            final_score = compute_support_score(
                semantic_score=raw_score,
                direct_overlap_count=direct_count,
                aligned_overlap_count=aligned_count,
                mapped_rule_count=len(existing_neighbors)
            )
        elif not use_model_score:
            final_score = heuristic_score
        else:    
            final_score = raw_score

        ranked.append((aws_idx, final_score))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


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


def evaluate_split(
    cis_split: List[int],
    resources,
    z_dict,
    ground_truth: Dict[int, Set[int]],
    mode: str,
    use_alignment: bool,
    use_support_score: bool,
    use_model_score: bool,
    negative_sample_size: int
):
    metrics = {
        f"precision@{k}": [] for k in TOP_K_VALUES
    }
    metrics.update({f"recall@{k}": [] for k in TOP_K_VALUES})
    metrics.update({f"hits@{k}": [] for k in TOP_K_VALUES})
    metrics.update({f"ndcg@{k}": [] for k in TOP_K_VALUES})
    metrics["mrr"] = []

    per_cis_rows = []

    for cis_idx in cis_split:
        truth = ground_truth.get(cis_idx, set())
        if not truth:
            continue

        ranked = rank_candidates_for_cis(
            cis_idx=cis_idx,
            resources=resources,
            z_dict=z_dict,
            gt_for_cis=truth,
            mode="sampled" if mode == "sampled_negatives" else "full",
            negative_sample_size=negative_sample_size,
            use_alignment=use_alignment,
            use_support_score=use_support_score,
            use_model_score=use_model_score
        )

        predicted = [aws_idx for aws_idx, _ in ranked]

        row = {
            "cis_idx": cis_idx,
            "truth_count": len(truth),
            "mrr": mrr(predicted, truth)
        }

        for k in TOP_K_VALUES:
            p = precision_at_k(predicted, truth, k)
            r = recall_at_k(predicted, truth, k)
            h = hits_at_k(predicted, truth, k)
            n = ndcg_at_k(predicted, truth, k)

            metrics[f"precision@{k}"].append(p)
            metrics[f"recall@{k}"].append(r)
            metrics[f"hits@{k}"].append(h)
            metrics[f"ndcg@{k}"].append(n)

            row[f"precision@{k}"] = p
            row[f"recall@{k}"] = r
            row[f"hits@{k}"] = h
            row[f"ndcg@{k}"] = n

        metrics["mrr"].append(row["mrr"])
        per_cis_rows.append(row)

    summary = {}
    for key, values in metrics.items():
        summary[key] = sum(values) / len(values) if values else 0.0

    return summary, per_cis_rows


def pretty_print(title: str, summary: Dict[str, float]) -> None:
    print(f"\n===== {title} =====")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")


def main():
    set_seed(SEED)

    resources = load_resources()
    z_dict = compute_embeddings(resources)
    data = resources["data"]

    ground_truth = build_ground_truth(data)
    cis_indices = sorted(list(ground_truth.keys()))

    train_ids, val_ids, test_ids = split_cis_controls(cis_indices)

    print("Total CIS with ground-truth mappings:", len(cis_indices))
    print("Train:", len(train_ids), "Val:", len(val_ids), "Test:", len(test_ids))

    # Baseline 1: raw model score only
    baseline_summary, _ = evaluate_split(
        cis_split=test_ids,
        resources=resources,
        z_dict=z_dict,
        ground_truth=ground_truth,
        mode=EVAL_MODE,
        use_alignment=False,
        use_support_score=False,
        use_model_score=True,
        negative_sample_size=NEGATIVE_SAMPLE_SIZE
    )

    # Baseline 2: support score without alignment
    no_align_summary, _ = evaluate_split(
        cis_split=test_ids,
        resources=resources,
        z_dict=z_dict,
        ground_truth=ground_truth,
        mode=EVAL_MODE,
        use_alignment=False,
        use_support_score=True,
        use_model_score=True,
        negative_sample_size=NEGATIVE_SAMPLE_SIZE
    )

    # Full model: support score with alignment
    full_summary, per_cis_rows = evaluate_split(
        cis_split=test_ids,
        resources=resources,
        z_dict=z_dict,
        ground_truth=ground_truth,
        mode=EVAL_MODE,
        use_alignment=True,
        use_support_score=True,
        use_model_score=True,
        negative_sample_size=NEGATIVE_SAMPLE_SIZE
    )

    heuristic_summary, _ = evaluate_split(
        cis_split=test_ids,
        resources=resources,
        z_dict=z_dict,
        ground_truth=ground_truth,
        mode=EVAL_MODE,
        use_alignment=True,
        use_support_score=False,
        use_model_score=False,
        negative_sample_size=NEGATIVE_SAMPLE_SIZE
        
    )

    pretty_print("Baseline: Raw Model Score", baseline_summary)
    pretty_print("Ablation: Support Score Without Alignment", no_align_summary)
    pretty_print("Full: Support Score With Alignment", full_summary)
    pretty_print("Baseline: Heuristic Risk Overlap", heuristic_summary)

    out_dir = "Database/CyberSecurity/evaluation"
    os.makedirs(out_dir, exist_ok=True)

    torch.save(
        {
            "baseline_raw_model": baseline_summary,
            "support_no_alignment": no_align_summary,
            "full_with_alignment": full_summary,
            "test_rows": per_cis_rows,
            "test_size": len(test_ids),
            "eval_mode": EVAL_MODE,
            "negative_sample_size": NEGATIVE_SAMPLE_SIZE,
            "top_k_values": TOP_K_VALUES,
        },
        os.path.join(out_dir, "eval_link_prediction.pt")
    )

    json_path = os.path.join(out_dir, "eval_link_prediction.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "baseline_raw_model": baseline_summary,
                "baseline_heuristic_overlap": heuristic_summary,
                "support_no_alignment": no_align_summary,
                "full_with_alignment": full_summary,
                "test_size": len(test_ids),
                "eval_mode": EVAL_MODE,
                "negative_sample_size": NEGATIVE_SAMPLE_SIZE,
                "top_k_values": TOP_K_VALUES,
            },
            f,
            indent=2
        )

    print("\nSaved evaluation results to Database/CyberSecurity/evaluation/eval_link_prediction.pt")


if __name__ == "__main__":
    main()