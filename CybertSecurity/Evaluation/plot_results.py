##############################################################################
# Generates:
# F1 comparison.   Precision vs Recall.   Model comparison plots.
##############################################################################

import os
import json
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================
OUTPUT_DIR = "Database/CyberSecurity/output_data"
PLOT_DIR = os.path.join(OUTPUT_DIR, "plot")
os.makedirs(PLOT_DIR, exist_ok=True)

RISK_MLP_FILE = os.path.join(OUTPUT_DIR, "risk_model_results.json")
RISK_LOGREG_FILE = os.path.join(OUTPUT_DIR, "risk_logreg_results.json")

CANDIDATE_MLP_FILE = os.path.join(OUTPUT_DIR, "candidate_model_results.json")
CANDIDATE_LOGREG_FILE = os.path.join(OUTPUT_DIR, "candidate_logreg_results.json")


# =========================================================
# HELPERS
# =========================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================================================
# LOAD RESULTS
# =========================================================
risk_mlp = load_json(RISK_MLP_FILE)
risk_logreg = load_json(RISK_LOGREG_FILE)

candidate_mlp = load_json(CANDIDATE_MLP_FILE)
candidate_logreg = load_json(CANDIDATE_LOGREG_FILE)

# Risk metrics
risk_mlp_metrics = risk_mlp["test_metrics"]
risk_logreg_metrics = risk_logreg["test_metrics"]

# Candidate metrics
candidate_baseline = candidate_mlp["baseline_similarity_results"]
candidate_mlp_metrics = candidate_mlp["mlp_test_results"]
candidate_logreg_metrics = candidate_logreg["test_metrics"]


# =========================================================
# 1. CANDIDATE MODEL F1 COMPARISON
# =========================================================
def plot_candidate_f1():
    models = ["Similarity", "LogReg", "MLP"]
    f1_scores = [
        candidate_baseline["f1"],
        candidate_logreg_metrics["f1"],
        candidate_mlp_metrics["f1"]
    ]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(models, f1_scores)

    for bar, score in zip(bars, f1_scores):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{score:.3f}",
            ha="center"
        )

    plt.title("Candidate Usefulness Prediction: F1 Comparison")
    plt.ylabel("F1 Score")
    plt.ylim(0, max(f1_scores) + 0.15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "candidate_model_f1_comparison.png"), dpi=300)
    plt.close()


# =========================================================
# 2. RISK MODEL COMPARISON
# =========================================================
def plot_risk_comparison():
    metrics = ["Micro-F1", "Macro-F1", "Sample-F1", "Subset Accuracy"]

    mlp_values = [
        risk_mlp_metrics["micro_f1"],
        risk_mlp_metrics["macro_f1"],
        risk_mlp_metrics["sample_f1"],
        risk_mlp_metrics["subset_accuracy"]
    ]

    logreg_values = [
        risk_logreg_metrics["micro_f1"],
        risk_logreg_metrics["macro_f1"],
        risk_logreg_metrics["sample_f1"],
        risk_logreg_metrics["subset_accuracy"]
    ]

    x = range(len(metrics))
    width = 0.35

    plt.figure(figsize=(10, 5))
    bars1 = plt.bar([i - width / 2 for i in x], mlp_values, width=width, label="MLP")
    bars2 = plt.bar([i + width / 2 for i in x], logreg_values, width=width, label="LogReg")

    for bar, score in zip(bars1, mlp_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{score:.3f}",
            ha="center",
            fontsize=9
        )

    for bar, score in zip(bars2, logreg_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{score:.3f}",
            ha="center",
            fontsize=9
        )

    plt.xticks(list(x), metrics)
    plt.ylabel("Score")
    plt.title("Risk Prediction Model Comparison")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "risk_model_comparison.png"), dpi=300)
    plt.close()


# =========================================================
# 3. CANDIDATE PRECISION / RECALL COMPARISON
# =========================================================
def plot_candidate_precision_recall():
    models = ["Similarity", "LogReg", "MLP"]
    precision_values = [
        candidate_baseline["precision"],
        candidate_logreg_metrics["precision"],
        candidate_mlp_metrics["precision"]
    ]
    recall_values = [
        candidate_baseline["recall"],
        candidate_logreg_metrics["recall"],
        candidate_mlp_metrics["recall"]
    ]

    x = range(len(models))
    width = 0.35

    plt.figure(figsize=(8, 5))
    bars1 = plt.bar([i - width / 2 for i in x], precision_values, width=width, label="Precision")
    bars2 = plt.bar([i + width / 2 for i in x], recall_values, width=width, label="Recall")

    for bar, score in zip(bars1, precision_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{score:.3f}",
            ha="center",
            fontsize=9
        )

    for bar, score in zip(bars2, recall_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{score:.3f}",
            ha="center",
            fontsize=9
        )

    plt.xticks(list(x), models)
    plt.ylabel("Score")
    plt.title("Candidate Model: Precision vs Recall")
    plt.ylim(0, 1.1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "candidate_precision_recall_comparison.png"), dpi=300)
    plt.close()


# =========================================================
# MAIN
# =========================================================
def main():
    plot_candidate_f1()
    plot_risk_comparison()
    plot_candidate_precision_recall()

    print("Plots saved to:", PLOT_DIR)
    print("Created:")
    print("- candidate_model_f1_comparison.png")
    print("- risk_model_comparison.png")
    print("- candidate_precision_recall_comparison.png")


if __name__ == "__main__":
    main()