###############################################################################
# Generates:
# standard binary confusion matrix.   precision–recall curve. 
# threshold analysis plot.  calibration curve.   provider-specific metrics
# ranking metrics by CIS control.   multi-label confusion outputs per class ###############################################################################


import os
import json
import math
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    multilabel_confusion_matrix,
    classification_report,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve


# =========================================================
# PATHS
# =========================================================
OUTPUT_DIR = "Database/CyberSecurity/output_data"
DETAILED_DIR = os.path.join(OUTPUT_DIR, "plot")
os.makedirs(DETAILED_DIR, exist_ok=True)

CANDIDATE_MLP_RAW = os.path.join(OUTPUT_DIR, "candidate_mlp_eval_raw.npz")
CANDIDATE_LOGREG_RAW = os.path.join(OUTPUT_DIR, "candidate_logreg_eval_raw.npz")

RISK_MLP_RAW = os.path.join(OUTPUT_DIR, "risk_mlp_eval_raw.npz")
RISK_LOGREG_RAW = os.path.join(OUTPUT_DIR, "risk_logreg_eval_raw.npz")


# =========================================================
# HELPERS
# =========================================================
def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_npz(path, required_keys=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    data = np.load(path, allow_pickle=True)
    result = {k: data[k] for k in data.files}

    if required_keys:
        missing = [k for k in required_keys if k not in result]
        if missing:
            raise KeyError(f"Missing keys in {path}: {missing}")

    return result


def safe_roc_auc(y_true, y_prob):
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return None


def safe_ap(y_true, y_prob):
    try:
        if len(np.unique(y_true)) < 2:
            return None
        return float(average_precision_score(y_true, y_prob))
    except Exception:
        return None


def compute_binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": safe_roc_auc(y_true, y_prob),
        "average_precision": safe_ap(y_true, y_prob),
        "positive_count": int(np.sum(y_true == 1)),
        "negative_count": int(np.sum(y_true == 0)),
    }


def ensure_text_array(arr):
    return np.array([str(x) for x in arr], dtype=object)


# =========================================================
# CANDIDATE EVALUATION
# =========================================================
def plot_binary_confusion_matrix(y_true, y_prob, threshold, title, out_path):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Not Useful", "Useful"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Not Useful", "Useful"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def plot_pr_curve(y_true, y_prob, title, out_path):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"average_precision": float(ap)}


def plot_threshold_analysis(y_true, y_prob, title, out_path, json_path):
    thresholds = np.round(np.arange(0.05, 1.0, 0.05), 2)
    rows = []

    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        rows.append({
            "threshold": float(th),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "predicted_positive_count": int(np.sum(y_pred == 1)),
        })

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["threshold"] for r in rows], [r["precision"] for r in rows], label="Precision")
    ax.plot([r["threshold"] for r in rows], [r["recall"] for r in rows], label="Recall")
    ax.plot([r["threshold"] for r in rows], [r["f1"] for r in rows], label="F1")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    save_json(rows, json_path)
    return rows


def plot_calibration_curve(y_true, y_prob, title, out_path, json_path, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(prob_pred, prob_true, marker="o", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(y_prob)

    for i in range(n_bins):
        lo = bins[i]
        hi = bins[i + 1]
        if i < n_bins - 1:
            mask = (y_prob >= lo) & (y_prob < hi)
        else:
            mask = (y_prob >= lo) & (y_prob <= hi)

        if np.sum(mask) == 0:
            continue

        acc_bin = np.mean(y_true[mask])
        conf_bin = np.mean(y_prob[mask])
        ece += (np.sum(mask) / total) * abs(acc_bin - conf_bin)

    summary = {
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece_approx": float(ece),
    }
    save_json(summary, json_path)
    return summary


def provider_specific_binary_metrics(y_true, y_prob, provider, threshold=0.5):
    provider = ensure_text_array(provider)
    results = {}

    for p in sorted(np.unique(provider)):
        mask = provider == p
        if np.sum(mask) == 0:
            continue
        metrics = compute_binary_metrics(y_true[mask], y_prob[mask], threshold=threshold)
        metrics["count"] = int(np.sum(mask))
        results[str(p)] = metrics

    return results


def ranking_metrics_by_cis(cis_id, y_true, y_prob, ks=(1, 3, 5)):
    cis_id = ensure_text_array(cis_id)
    unique_controls = np.unique(cis_id)

    hit_store = {k: [] for k in ks}
    reciprocal_ranks = []
    per_control = []

    for cid in unique_controls:
        mask = cis_id == cid
        y_true_c = y_true[mask]
        y_prob_c = y_prob[mask]

        if np.sum(y_true_c) == 0:
            continue

        order = np.argsort(-y_prob_c)
        ranked_true = y_true_c[order]
        ranked_prob = y_prob_c[order]

        pos_idx = np.where(ranked_true == 1)[0]
        first_rank = int(pos_idx[0]) + 1
        reciprocal_ranks.append(1.0 / first_rank)

        control_row = {
            "cis_id": str(cid),
            "first_positive_rank": first_rank,
            "top_scores": [float(x) for x in ranked_prob[:5]],
        }

        for k in ks:
            hit = int(np.sum(ranked_true[:k]) > 0)
            hit_store[k].append(hit)
            control_row[f"hits@{k}"] = hit

        per_control.append(control_row)

    summary = {f"Hits@{k}": float(np.mean(hit_store[k])) if hit_store[k] else 0.0 for k in ks}
    summary["MRR"] = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0
    summary["num_controls_evaluated"] = int(len(per_control))
    summary["per_control"] = per_control
    return summary


def evaluate_candidate_model(raw_path, model_name):
    raw = load_npz(
        raw_path,
        required_keys=["y_true", "y_pred", "y_prob", "cis_id", "candidate_id", "provider"],
    )

    y_true = raw["y_true"].astype(int)
    y_pred = raw["y_pred"].astype(int)
    y_prob = raw["y_prob"].astype(float)
    cis_id = ensure_text_array(raw["cis_id"])
    candidate_id = ensure_text_array(raw["candidate_id"])
    provider = ensure_text_array(raw["provider"])

    threshold = 0.5

    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)

    cm_summary = plot_binary_confusion_matrix(
        y_true,
        y_prob,
        threshold,
        title=f"{model_name} Candidate Confusion Matrix",
        out_path=os.path.join(DETAILED_DIR, f"{model_name.lower()}_candidate_confusion_matrix.png"),
    )

    pr_summary = plot_pr_curve(
        y_true,
        y_prob,
        title=f"{model_name} Candidate Precision-Recall Curve",
        out_path=os.path.join(DETAILED_DIR, f"{model_name.lower()}_candidate_pr_curve.png"),
    )

    threshold_rows = plot_threshold_analysis(
        y_true,
        y_prob,
        title=f"{model_name} Candidate Threshold Analysis",
        out_path=os.path.join(DETAILED_DIR, f"{model_name.lower()}_candidate_threshold_analysis.png"),
        json_path=os.path.join(DETAILED_DIR, f"{model_name.lower()}_candidate_threshold_analysis.json"),
    )

    calibration_summary = plot_calibration_curve(
        y_true,
        y_prob,
        title=f"{model_name} Candidate Calibration Curve",
        out_path=os.path.join(DETAILED_DIR, f"{model_name.lower()}_candidate_calibration_curve.png"),
        json_path=os.path.join(DETAILED_DIR, f"{model_name.lower()}_candidate_calibration_summary.json"),
    )

    provider_metrics = provider_specific_binary_metrics(
        y_true, y_prob, provider, threshold=threshold
    )

    ranking_summary = ranking_metrics_by_cis(
        cis_id, y_true, y_prob, ks=(1, 3, 5)
    )

    out = {
        "model_name": model_name,
        "metrics": metrics,
        "confusion_matrix": cm_summary,
        "pr_curve": pr_summary,
        "threshold_analysis_best_f1": max(threshold_rows, key=lambda x: x["f1"]) if threshold_rows else None,
        "calibration": calibration_summary,
        "provider_metrics": provider_metrics,
        "ranking_metrics": ranking_summary,
        "num_test_rows": int(len(y_true)),
        "num_unique_controls": int(len(np.unique(cis_id))),
        "num_unique_candidates": int(len(np.unique(candidate_id))),
    }

    save_json(out, os.path.join(DETAILED_DIR, f"{model_name.lower()}_candidate_detailed.json"))
    return out


# =========================================================
# RISK EVALUATION
# =========================================================
def provider_specific_multilabel_metrics(y_true, y_pred, y_prob, provider):
    provider = ensure_text_array(provider)
    results = {}

    for p in sorted(np.unique(provider)):
        mask = provider == p
        if np.sum(mask) == 0:
            continue

        results[str(p)] = {
            "count": int(np.sum(mask)),
            "micro_f1": float(f1_score(y_true[mask], y_pred[mask], average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)),
            "sample_f1": float(f1_score(y_true[mask], y_pred[mask], average="samples", zero_division=0)),
            "subset_accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
        }

    return results


def plot_multilabel_confusion_per_class(y_true, y_pred, class_names, model_name):
    mcm = multilabel_confusion_matrix(y_true, y_pred)

    rows = []
    for i, cls in enumerate(class_names):
        tn, fp, fn, tp = mcm[i].ravel()

        fig, ax = plt.subplots(figsize=(5, 4))
        vals = [tp, fp, fn, tn]
        labels = ["TP", "FP", "FN", "TN"]
        ax.bar(labels, vals)
        ax.set_title(f"{model_name} Risk Confusion: {cls}")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(
            os.path.join(DETAILED_DIR, f"{model_name.lower()}_risk_confusion_{cls}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        rows.append({
            "class_name": str(cls),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        })

    return rows


def per_class_risk_metrics(y_true, y_pred, y_prob, class_names):
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    rows = []
    for i, cls in enumerate(class_names):
        ap = safe_ap(y_true[:, i], y_prob[:, i])
        rows.append({
            "class_name": str(cls),
            "precision": float(report[cls]["precision"]),
            "recall": float(report[cls]["recall"]),
            "f1": float(report[cls]["f1-score"]),
            "support": int(report[cls]["support"]),
            "average_precision": ap,
        })

    return rows


def evaluate_risk_model(raw_path, model_name):
    raw = load_npz(
        raw_path,
        required_keys=["y_true", "y_pred", "y_prob", "candidate_id", "provider", "classes"],
    )

    y_true = raw["y_true"].astype(int)
    y_pred = raw["y_pred"].astype(int)
    y_prob = raw["y_prob"].astype(float)
    candidate_id = ensure_text_array(raw["candidate_id"])
    provider = ensure_text_array(raw["provider"])
    classes = [str(x) for x in raw["classes"].tolist()]

    summary = {
        "model_name": model_name,
        "num_test_rows": int(len(y_true)),
        "num_classes": int(y_true.shape[1]),
        "classes": classes,
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "sample_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "provider_metrics": provider_specific_multilabel_metrics(y_true, y_pred, y_prob, provider),
        "classwise_metrics": per_class_risk_metrics(y_true, y_pred, y_prob, classes),
        "multilabel_confusion": plot_multilabel_confusion_per_class(y_true, y_pred, classes, model_name),
        "num_unique_candidates": int(len(np.unique(candidate_id))),
    }

    save_json(summary, os.path.join(DETAILED_DIR, f"{model_name.lower()}_risk_detailed.json"))
    return summary


# =========================================================
# MAIN
# =========================================================
def main():
    print("Running detailed evaluation...")

    summaries = {}

    # Candidate usefulness
    if os.path.exists(CANDIDATE_MLP_RAW):
        print("Evaluating candidate MLP...")
        summaries["candidate_mlp"] = evaluate_candidate_model(CANDIDATE_MLP_RAW, "Candidate_MLP")
    else:
        print("Missing:", CANDIDATE_MLP_RAW)

    if os.path.exists(CANDIDATE_LOGREG_RAW):
        print("Evaluating candidate LogReg...")
        summaries["candidate_logreg"] = evaluate_candidate_model(CANDIDATE_LOGREG_RAW, "Candidate_LogReg")
    else:
        print("Missing:", CANDIDATE_LOGREG_RAW)

    # Risk prediction
    if os.path.exists(RISK_MLP_RAW):
        print("Evaluating risk MLP...")
        summaries["risk_mlp"] = evaluate_risk_model(RISK_MLP_RAW, "Risk_MLP")
    else:
        print("Missing:", RISK_MLP_RAW)

    if os.path.exists(RISK_LOGREG_RAW):
        print("Evaluating risk LogReg...")
        summaries["risk_logreg"] = evaluate_risk_model(RISK_LOGREG_RAW, "Risk_LogReg")
    else:
        print("Missing:", RISK_LOGREG_RAW)

    save_json(summaries, os.path.join(DETAILED_DIR, "detailed_evaluation_summary.json"))

    print("\nSaved detailed evaluation to:", DETAILED_DIR)
    print("Main summary file:", os.path.join(DETAILED_DIR, "detailed_evaluation_summary.json"))


if __name__ == "__main__":
    main()