import os
import json
import torch
import streamlit as st

BASE_PROCESSED = "Database/CyberSecurity/processed"
BASE_OUTPUT = "Database/CyberSecurity/output_data"

CIS_DATA_PATH = os.path.join(BASE_PROCESSED, "cis_data.json")
AWS_RULES_PATH = os.path.join(BASE_PROCESSED, "aws_rules_full.json")
GRAPH_PATH = os.path.join(BASE_PROCESSED, "ckhgt_graph.pt")
RANKING_PATH = os.path.join(BASE_PROCESSED, "cross_cloud_ranked_candidates.json")
FINAL_EVAL_PATH = os.path.join(BASE_OUTPUT, "final_evaluation_summary.json")

RISK_MLP_RESULTS_PATH = os.path.join(BASE_OUTPUT, "risk_model_results.json")
RISK_LOGREG_RESULTS_PATH = os.path.join(BASE_OUTPUT, "risk_logreg_results.json")
CANDIDATE_MLP_RESULTS_PATH = os.path.join(BASE_OUTPUT, "candidate_model_results.json")
CANDIDATE_LOGREG_RESULTS_PATH = os.path.join(BASE_OUTPUT, "candidate_logreg_results.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_app_resources():
    cis_data = load_json(CIS_DATA_PATH)
    aws_rules = load_json(AWS_RULES_PATH)
    ranked_candidates = load_json(RANKING_PATH)
    final_eval = load_json(FINAL_EVAL_PATH)

    # Legacy graph object 
    data = torch.load(GRAPH_PATH, map_location="cpu")

    cis_to_idx = data.cis_to_idx
    aws_to_idx = data.aws_to_idx
    risk_to_idx = data.risk_to_idx

    idx_to_cis = {v: k for k, v in cis_to_idx.items()}
    idx_to_aws = {v: k for k, v in aws_to_idx.items()}
    idx_to_risk = {v: k for k, v in risk_to_idx.items()}

    # Metadata
    cis_meta = {}
    for row in cis_data:
        cis_id = str(row.get("cis_id", "")).strip()
        if not cis_id:
            continue
        cis_meta[cis_id] = {
            "title": row.get("title", ""),
            "description": row.get("description", ""),
            "nist_control": row.get("nist_control", ""),
            "nist_name": row.get("nist_name", ""),
            "nist_description": row.get("nist_description", "")
        }

    aws_meta = {}
    for row in aws_rules:
        rule_name = str(row.get("rule_name", "")).strip()
        if not rule_name:
            continue
        aws_meta[rule_name] = {
            "identifier": row.get("identifier", ""),
            "description": row.get("description", ""),
            "note": row.get("note", ""),
            "parameters": row.get("parameters", [])
        }

    ranking_by_cis = {}
    for row in ranked_candidates:
        cis_id = str(row.get("cis_id", "")).strip()
        if cis_id:
            ranking_by_cis[cis_id] = row

    extra_results = {}

    optional_files = {
        "risk_mlp": RISK_MLP_RESULTS_PATH,
        "risk_logreg": RISK_LOGREG_RESULTS_PATH,
        "candidate_mlp": CANDIDATE_MLP_RESULTS_PATH,
        "candidate_logreg": CANDIDATE_LOGREG_RESULTS_PATH,
    }

    for key, path in optional_files.items():
        if os.path.exists(path):
            extra_results[key] = load_json(path)
        else:
            extra_results[key] = None

    return {
        "data": data,
        "cis_to_idx": cis_to_idx,
        "aws_to_idx": aws_to_idx,
        "risk_to_idx": risk_to_idx,
        "idx_to_cis": idx_to_cis,
        "idx_to_aws": idx_to_aws,
        "idx_to_risk": idx_to_risk,
        "cis_meta": cis_meta,
        "aws_meta": aws_meta,
        "ranking_by_cis": ranking_by_cis,
        "final_eval": final_eval,
        "extra_results": extra_results,
    }