##################################################################################
# Evaluation: Aggregates:
# risk model results.     candidate model results.    cross-cloud ranking.
##################################################################################

import os
import json
import sys
from statistics import mean
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

# =========================================================
# PATHS
# =========================================================
PROCESSED_DIR = "Database/CyberSecurity/processed"
OUTPUT_DIR = "Database/CyberSecurity/output_data"

RISK_RESULTS_FILE = os.path.join(OUTPUT_DIR, "risk_model_results.json")
CANDIDATE_RESULTS_FILE = os.path.join(OUTPUT_DIR, "candidate_model_results.json")
RANKING_FILE = os.path.join(PROCESSED_DIR, "cross_cloud_ranked_candidates.json")
RISK_LOGREG_FILE = os.path.join(OUTPUT_DIR, "risk_logreg_results.json")
CANDIDATE_LOGREG_FILE = os.path.join(OUTPUT_DIR, "candidate_logreg_results.json")

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "final_evaluation_summary.json")


# =========================================================
# HELPERS
# =========================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# =========================================================
# RISK MODEL SUMMARY
# =========================================================
def summarize_risk_model():
    data = load_json(RISK_RESULTS_FILE)

    summary = {
        "train_size": data.get("train_size"),
        "val_size": data.get("val_size"),
        "test_size": data.get("test_size"),
        "num_classes": len(data.get("classes", [])),
        "classes": data.get("classes", []),
        "best_val_micro_f1": data.get("best_val_micro_f1"),
        "test_metrics": data.get("test_metrics", {})
    }

    return summary


# =========================================================
# CANDIDATE MODEL SUMMARY
# =========================================================
def summarize_candidate_model():
    data = load_json(CANDIDATE_RESULTS_FILE)

    summary = {
        "train_size": data.get("train_size"),
        "val_size": data.get("val_size"),
        "test_size": data.get("test_size"),
        "positive_train": data.get("positive_train"),
        "negative_train": data.get("negative_train"),
        "pos_weight": data.get("pos_weight"),
        "baseline_similarity_results": data.get("baseline_similarity_results", {}),
        "mlp_test_results": data.get("mlp_test_results", {})
    }

    return summary


# =========================================================
# CROSS-CLOUD RANKING SUMMARY
# =========================================================
def summarize_cross_cloud_ranking():
    data = load_json(RANKING_FILE)

    total_controls = len(data)
    controls_with_aws = 0
    controls_with_azure = 0
    controls_with_both = 0
    top1_aws = 0
    top1_azure = 0
    top_scores = []

    per_control_rows = []

    for row in data:
        cis_id = row.get("cis_id")
        top_overall = row.get("top_overall", [])
        top_aws = row.get("top_aws", [])
        top_azure = row.get("top_azure", [])

        has_aws = len(top_aws) > 0
        has_azure = len(top_azure) > 0

        if has_aws:
            controls_with_aws += 1
        if has_azure:
            controls_with_azure += 1
        if has_aws and has_azure:
            controls_with_both += 1

        top1_provider = None
        top1_score = None
        top1_candidate_id = None

        if len(top_overall) > 0:
            top1_provider = top_overall[0].get("provider")
            top1_score = float(top_overall[0].get("mlp_score", 0.0))
            top1_candidate_id = top_overall[0].get("candidate_id")
            top_scores.append(top1_score)

            if top1_provider == "aws":
                top1_aws += 1
            elif top1_provider == "azure":
                top1_azure += 1

        per_control_rows.append({
            "cis_id": cis_id,
            "has_aws": has_aws,
            "has_azure": has_azure,
            "top1_provider": top1_provider,
            "top1_candidate_id": top1_candidate_id,
            "top1_score": top1_score,
            "num_top_overall": len(top_overall),
            "num_top_aws": len(top_aws),
            "num_top_azure": len(top_azure),
        })

    summary = {
        "total_controls": total_controls,
        "controls_with_aws": controls_with_aws,
        "controls_with_azure": controls_with_azure,
        "controls_with_both": controls_with_both,
        "top1_aws_count": top1_aws,
        "top1_azure_count": top1_azure,
        "average_top1_score": round(mean(top_scores), 4) if top_scores else 0.0,
        "per_control_summary": per_control_rows
    }

    return summary

# Risk logreg:
def summarize_risk_logreg():
    data = load_json(RISK_LOGREG_FILE)

    return {
        "model_type": data.get("model_type"),
        "test_metrics": data.get("test_metrics", {})
    }

# Candidate logreg:
def summarize_candidate_logreg():
    data = load_json(CANDIDATE_LOGREG_FILE)

    return {
        "model_type": data.get("model_type"),
        "test_metrics": data.get("test_metrics", {})
    }

# =========================================================
# MAIN
# =========================================================
def main():
    print("Evaluating all outputs...")

    risk_summary = summarize_risk_model()
    candidate_summary = summarize_candidate_model()
    ranking_summary = summarize_cross_cloud_ranking()
    risk_logreg = summarize_risk_logreg()
    candidate_logreg = summarize_candidate_logreg()

    final_summary = {
        "risk_model": risk_summary,
        "risk_logreg": risk_logreg,
        "candidate_model": candidate_summary,
        "candidate_logreg": candidate_logreg,
        "cross_cloud_ranking": ranking_summary
    }

    save_json(final_summary, OUTPUT_FILE)

    print("\n===== RISK MODEL =====")
    for k, v in risk_summary["test_metrics"].items():
        print(f"{k}: {v}")

    print("\n===== CANDIDATE MODEL =====")
    print("Baseline (similarity only):")
    for k, v in candidate_summary["baseline_similarity_results"].items():
        print(f"  {k}: {v}")

    print("MLP:")
    for k, v in candidate_summary["mlp_test_results"].items():
        print(f"  {k}: {v}")

    print("\n===== CROSS-CLOUD RANKING =====")
    print(f"Total controls        : {ranking_summary['total_controls']}")
    print(f"Controls with AWS     : {ranking_summary['controls_with_aws']}")
    print(f"Controls with Azure   : {ranking_summary['controls_with_azure']}")
    print(f"Controls with both    : {ranking_summary['controls_with_both']}")
    print(f"Top-1 AWS count       : {ranking_summary['top1_aws_count']}")
    print(f"Top-1 Azure count     : {ranking_summary['top1_azure_count']}")
    print(f"Average top-1 score   : {ranking_summary['average_top1_score']}")

    print("\n===== RISK MODEL COMPARISON =====")
    print("MLP:", risk_summary["test_metrics"])
    print("LogReg:", risk_logreg["test_metrics"])

    print("\n===== CANDIDATE MODEL COMPARISON =====")
    print("Similarity:", candidate_summary["baseline_similarity_results"])
    print("MLP:", candidate_summary["mlp_test_results"])
    print("LogReg:", candidate_logreg["test_metrics"])

    print(f"\nSaved final summary to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()