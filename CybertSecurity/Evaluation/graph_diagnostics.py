#################################################################################
# HGT Experiment: Old Graph quality evaluation
#################################################################################

import os
import sys
import json
from collections import Counter
import torch

# Add the parent directory (CybertSecurity) to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from AnalysisApp.support_analysis import get_aligned_overlap

# =========================================================
# CONFIG
# =========================================================
BASE_PROCESSED = "Database/CyberSecurity/processed"
GRAPH_PATH = os.path.join(BASE_PROCESSED, "ckhgt_graph.pt")
CIS_DATA_PATH = os.path.join(BASE_PROCESSED, "cis_data.json")
AWS_RULES_PATH = os.path.join(BASE_PROCESSED, "aws_rules_full.json")
TARGET_EDGE = ("cis_control", "mapped_to", "aws_rule")


# =========================================================
# LOAD
# =========================================================
def load_resources():
    data = torch.load(GRAPH_PATH, map_location="cpu")

    with open(CIS_DATA_PATH, "r", encoding="utf-8") as f:
        cis_data = json.load(f)

    with open(AWS_RULES_PATH, "r", encoding="utf-8") as f:
        aws_rules = json.load(f)

    cis_to_idx = data.cis_to_idx
    aws_to_idx = data.aws_to_idx
    risk_to_idx = data.risk_to_idx

    idx_to_cis = {v: k for k, v in cis_to_idx.items()}
    idx_to_aws = {v: k for k, v in aws_to_idx.items()}
    idx_to_risk = {v: k for k, v in risk_to_idx.items()}

    cis_meta = {}
    for item in cis_data:
        cid = str(item.get("cis_id", "")).strip()
        cis_meta[cid] = {
            "title": item.get("title", ""),
            "description": item.get("description", ""),
        }

    aws_meta = {}
    for item in aws_rules:
        rid = str(item.get("rule_name", "")).strip()
        aws_meta[rid] = {
            "identifier": item.get("identifier", ""),
            "description": item.get("description", ""),
        }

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
    }


# =========================================================
# GRAPH HELPERS
# =========================================================
def get_existing_rule_neighbors(data):
    existing = {}
    if TARGET_EDGE not in data.edge_types:
        return existing

    edge_index = data[TARGET_EDGE].edge_index.cpu()
    for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        existing.setdefault(s, set()).add(d)
    return existing


def get_cis_risks(data, cis_idx):
    risks = set()
    edge_type = ("cis_control", "causes", "risk")
    if edge_type in data.edge_types:
        edge_idx = data[edge_type].edge_index.cpu()
        for s, d in zip(edge_idx[0].tolist(), edge_idx[1].tolist()):
            if s == cis_idx:
                risks.add(d)
    return risks


def get_aws_risks(data, aws_idx):
    risks = set()
    edge_type = ("aws_rule", "causes", "risk")
    if edge_type in data.edge_types:
        edge_idx = data[edge_type].edge_index.cpu()
        for s, d in zip(edge_idx[0].tolist(), edge_idx[1].tolist()):
            if s == aws_idx:
                risks.add(d)
    return risks


def get_support_quality(cis_risk_count, mapped_rule_count, mapped_with_risk_edges, covered_risk_count):
    if cis_risk_count == 0 or mapped_rule_count == 0:
        return "LOW"

    if covered_risk_count == 0:
        return "PARTIAL"

    if mapped_with_risk_edges >= 2 and covered_risk_count >= 1:
        return "RELIABLE"

    return "PARTIAL"


def compute_confidence_score(cis_risk_count, mapped_rule_count, mapped_with_risk_edges, covered_risk_count, empty_risk_rule_count):
    score = 0.0

    if cis_risk_count > 0:
        score += 0.25
    if mapped_rule_count > 0:
        score += 0.25
    if mapped_with_risk_edges > 0:
        score += 0.25
    if covered_risk_count > 0:
        score += 0.25

    penalty = min(0.15, empty_risk_rule_count * 0.05)
    score = max(0.0, score - penalty)
    return round(score, 2)


# =========================================================
# DIAGNOSTICS
# =========================================================
def summarize_nodes_and_edges(resources):
    data = resources["data"]

    node_counts = {
        node_type: int(data[node_type].num_nodes)
        for node_type in data.node_types
    }

    edge_counts = {
        str(edge_type): int(data[edge_type].edge_index.shape[1])
        for edge_type in data.edge_types
    }

    return {
        "node_counts": node_counts,
        "edge_counts": edge_counts,
    }

def is_nontechnical_control(cis_title, cis_description):
    text = f"{cis_title} {cis_description}".lower()

    keywords = [
        "policy", "process", "training", "awareness",
        "documentation", "inventory", "governance",
        "incident response plan", "service provider"
    ]

    return any(k in text for k in keywords)

def diagnose_controls(resources):
    data = resources["data"]
    idx_to_cis = resources["idx_to_cis"]
    idx_to_aws = resources["idx_to_aws"]
    idx_to_risk = resources["idx_to_risk"]

    existing_neighbors = get_existing_rule_neighbors(data)

    records = []
    zero_mapping_controls = []
    zero_risk_controls = []
    mapped_but_no_coverage_controls = []
    mapped_rules_without_risks = []

    quality_counter = Counter()

    for cis_idx, cis_id in idx_to_cis.items():
        cis_risk_ids = get_cis_risks(data, cis_idx)
        mapped = existing_neighbors.get(cis_idx, set())

        covered_ids = set()
        mapped_with_risk_edges = 0
        empty_risk_rule_count = 0
        mapped_rule_names = []
        mapped_rule_names_without_risks = []

        title = resources["cis_meta"].get(cis_id, {}).get("title", "")
        desc = resources["cis_meta"].get(cis_id, {}).get("description", "")

        nontechnical = is_nontechnical_control(title, desc)

        for aws_idx in sorted(mapped):
            aws_rule = idx_to_aws[aws_idx]
            aws_risk_ids = get_aws_risks(data, aws_idx)
            cis_risk_names = [idx_to_risk[r] for r in cis_risk_ids]
            aws_risk_names = [idx_to_risk[r] for r in aws_risk_ids]

            aligned_overlap_names = get_aligned_overlap(cis_risk_names, aws_risk_names)

            overlap_ids = {
                r for r in cis_risk_ids
                if idx_to_risk[r] in aligned_overlap_names
            }

            covered_ids |= overlap_ids
            mapped_rule_names.append(aws_rule)

            if len(aws_risk_ids) > 0:
                mapped_with_risk_edges += 1
            else:
                empty_risk_rule_count += 1
                mapped_rule_names_without_risks.append(aws_rule)
                mapped_rules_without_risks.append({
                    "cis_id": cis_id,
                    "aws_rule": aws_rule,
                })

        support_quality = get_support_quality(
            cis_risk_count=len(cis_risk_ids),
            mapped_rule_count=len(mapped),
            mapped_with_risk_edges=mapped_with_risk_edges,
            covered_risk_count=len(covered_ids),
        )

        confidence_score = compute_confidence_score(
            cis_risk_count=len(cis_risk_ids),
            mapped_rule_count=len(mapped),
            mapped_with_risk_edges=mapped_with_risk_edges,
            covered_risk_count=len(covered_ids),
            empty_risk_rule_count=empty_risk_rule_count,
        )

        quality_counter[support_quality] += 1

        record = {
            "cis_id": cis_id,
            "support_quality": support_quality,
            "confidence_score": confidence_score,
            "cis_risks": sorted(idx_to_risk[r] for r in cis_risk_ids),
            "mapped_rules": mapped_rule_names,
            "covered_risks": sorted(idx_to_risk[r] for r in covered_ids),
            "mapped_rule_count": len(mapped),
            "mapped_with_risk_edges": mapped_with_risk_edges,
            "empty_risk_rule_count": empty_risk_rule_count,
            "mapped_rules_without_risks": mapped_rule_names_without_risks,
            "control_type": "NONTECHNICAL" if nontechnical else "TECHNICAL",
        }
        records.append(record)

        if len(mapped) == 0:
            zero_mapping_controls.append(cis_id)

        if len(cis_risk_ids) == 0:
            zero_risk_controls.append(cis_id)

        if len(mapped) > 0 and len(covered_ids) == 0:
            mapped_but_no_coverage_controls.append(cis_id)

    records_sorted = sorted(records, key=lambda x: (x["support_quality"], x["confidence_score"], x["cis_id"]))

    reliable = [r for r in records if r["support_quality"] == "RELIABLE"]
    partial = [r for r in records if r["support_quality"] == "PARTIAL"]
    low = [r for r in records if r["support_quality"] == "LOW"]

    reliable_sorted = sorted(reliable, key=lambda x: (-x["confidence_score"], x["cis_id"]))
    partial_sorted = sorted(partial, key=lambda x: (-x["confidence_score"], x["cis_id"]))
    low_sorted = sorted(low, key=lambda x: (x["confidence_score"], x["cis_id"]))

    return {
        "total_controls": len(records),
        "quality_counts": dict(quality_counter),
        "zero_mapping_count": len(zero_mapping_controls),
        "zero_risk_count": len(zero_risk_controls),
        "mapped_but_no_coverage_count": len(mapped_but_no_coverage_controls),
        "mapped_rules_without_risks_count": len(mapped_rules_without_risks),
        "zero_mapping_controls": zero_mapping_controls,
        "zero_risk_controls": zero_risk_controls,
        "mapped_but_no_coverage_controls": mapped_but_no_coverage_controls,
        "mapped_rules_without_risks": mapped_rules_without_risks,
        "top_reliable_controls": reliable_sorted[:20],
        "top_partial_controls": partial_sorted[:20],
        "top_low_controls": low_sorted[:20],
        "all_records": records_sorted,
    }


def build_report(resources):
    graph_summary = summarize_nodes_and_edges(resources)
    control_diagnostics = diagnose_controls(resources)

    report = {
        "graph_summary": graph_summary,
        "control_diagnostics": control_diagnostics,
    }
    return report


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    resources = load_resources()
    report = build_report(resources)

    print("\n================ GRAPH DIAGNOSTICS ================\n")
    print(json.dumps(report["graph_summary"], indent=2))

    print("\n================ CONTROL SUMMARY ================\n")
    summary = {
        "total_controls": report["control_diagnostics"]["total_controls"],
        "quality_counts": report["control_diagnostics"]["quality_counts"],
        "zero_mapping_count": report["control_diagnostics"]["zero_mapping_count"],
        "zero_risk_count": report["control_diagnostics"]["zero_risk_count"],
        "mapped_but_no_coverage_count": report["control_diagnostics"]["mapped_but_no_coverage_count"],
        "mapped_rules_without_risks_count": report["control_diagnostics"]["mapped_rules_without_risks_count"],
    }
    print(json.dumps(summary, indent=2))

    print("\n================ TOP RELIABLE CONTROLS ================\n")
    print(json.dumps(report["control_diagnostics"]["top_reliable_controls"], indent=2))

    print("\n================ TOP PARTIAL CONTROLS ================\n")
    print(json.dumps(report["control_diagnostics"]["top_partial_controls"], indent=2))

    print("\n================ TOP LOW-SUPPORT CONTROLS ================\n")
    print(json.dumps(report["control_diagnostics"]["top_low_controls"], indent=2))

    output_path = os.path.join(BASE_PROCESSED, "graph_diagnostics_report.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved full report to: {output_path}")