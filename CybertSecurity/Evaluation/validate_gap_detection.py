##############################################################################
# Old HGT experiment: Gap detection validation
##############################################################################

import os
import json
import torch

BASE_PROCESSED = "Database/CyberSecurity/processed"
GRAPH_PATH = os.path.join(BASE_PROCESSED, "ckhgt_graph.pt")
CIS_DATA_PATH = os.path.join(BASE_PROCESSED, "cis_data.json")
AWS_RULES_PATH = os.path.join(BASE_PROCESSED, "aws_rules_full.json")

TARGET_EDGE = ("cis_control", "mapped_to", "aws_rule")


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
            "description": item.get("description", "")
        }

    aws_meta = {}
    for item in aws_rules:
        rid = str(item.get("rule_name", "")).strip()
        aws_meta[rid] = {
            "identifier": item.get("identifier", ""),
            "description": item.get("description", "")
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


def get_existing_rule_neighbors(data):
    existing = {}
    if TARGET_EDGE not in data.edge_types:
        return existing

    full_edge_index = data[TARGET_EDGE].edge_index.cpu()
    for s, d in zip(full_edge_index[0].tolist(), full_edge_index[1].tolist()):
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


def analyze_one_cis(resources, cis_id):
    data = resources["data"]
    cis_to_idx = resources["cis_to_idx"]
    idx_to_aws = resources["idx_to_aws"]
    idx_to_risk = resources["idx_to_risk"]
    aws_meta = resources["aws_meta"]
    cis_meta = resources["cis_meta"]

    if cis_id not in cis_to_idx:
        raise ValueError(f"CIS id not found: {cis_id}")

    cis_idx = cis_to_idx[cis_id]
    cis_risks = get_cis_risks(data, cis_idx)
    existing_neighbors = get_existing_rule_neighbors(data).get(cis_idx, set())

    covered_risks = set()
    mapped_rules_info = []

    for aws_idx in sorted(existing_neighbors):
        aws_rule = idx_to_aws[aws_idx]
        aws_risks = get_aws_risks(data, aws_idx)
        overlap = aws_risks & cis_risks
        covered_risks |= overlap

        mapped_rules_info.append({
            "aws_rule": aws_rule,
            "identifier": aws_meta.get(aws_rule, {}).get("identifier", ""),
            "rule_risks": sorted(idx_to_risk[r] for r in aws_risks),
            "covered_cis_risks": sorted(idx_to_risk[r] for r in overlap),
        })

    missing_risks = cis_risks - covered_risks

    result = {
        "cis_id": cis_id,
        "cis_title": cis_meta.get(cis_id, {}).get("title", ""),
        "cis_risks": sorted(idx_to_risk[r] for r in cis_risks),
        "mapped_rule_count": len(existing_neighbors),
        "mapped_rules": mapped_rules_info,
        "covered_risks": sorted(idx_to_risk[r] for r in covered_risks),
        "missing_risks": sorted(idx_to_risk[r] for r in missing_risks),
        "coverage_ratio": (len(covered_risks) / len(cis_risks)) if len(cis_risks) > 0 else 0.0,
    }
    return result


def global_sanity_check(resources):
    data = resources["data"]
    idx_to_cis = resources["idx_to_cis"]

    existing_neighbors = get_existing_rule_neighbors(data)

    total_controls = len(idx_to_cis)
    zero_cis_risks = 0
    zero_mapped_rules = 0
    zero_covered_risks = 0
    full_gap = 0

    for cis_idx, cis_id in idx_to_cis.items():
        cis_risks = get_cis_risks(data, cis_idx)
        mapped = existing_neighbors.get(cis_idx, set())

        if len(cis_risks) == 0:
            zero_cis_risks += 1

        if len(mapped) == 0:
            zero_mapped_rules += 1

        covered = set()
        for aws_idx in mapped:
            covered |= (get_aws_risks(data, aws_idx) & cis_risks)

        if len(covered) == 0:
            zero_covered_risks += 1

        if len(cis_risks) > 0 and covered == set():
            full_gap += 1

    return {
        "total_controls": total_controls,
        "zero_cis_risks": zero_cis_risks,
        "zero_mapped_rules": zero_mapped_rules,
        "zero_covered_risks": zero_covered_risks,
        "full_gap_controls": full_gap,
    }


if __name__ == "__main__":
    resources = load_resources()

    # Change this to a CIS ID you want to inspect
    test_cis_id = "9.4"

    print("\n===== SINGLE CIS VALIDATION =====")
    one = analyze_one_cis(resources, test_cis_id)
    print(json.dumps(one, indent=2))

    print("\n===== GLOBAL SANITY CHECK =====")
    summary = global_sanity_check(resources)
    print(json.dumps(summary, indent=2))