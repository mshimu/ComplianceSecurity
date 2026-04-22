import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import *


def risk_weight(risk_name):
    return RISK_SEVERITY.get(risk_name, DEFAULT_RISK_SEVERITY)


def weighted_sum(risks):
    return sum(risk_weight(r) for r in risks)


def get_cis_risks(data, cis_idx):
    risks = set()
    edge_type = ("cis_control", "causes", "risk")

    if edge_type in data.edge_types:
        edge_idx = data[edge_type].edge_index.cpu()
        for s, d in zip(edge_idx[0], edge_idx[1]):
            if int(s) == int(cis_idx):
                risks.add(int(d))

    return risks


def get_aws_risks(data, aws_idx):
    risks = set()
    edge_type = ("aws_rule", "causes", "risk")

    if edge_type in data.edge_types:
        edge_idx = data[edge_type].edge_index.cpu()
        for s, d in zip(edge_idx[0], edge_idx[1]):
            if int(s) == int(aws_idx):
                risks.add(int(d))

    return risks


def get_existing_rule_neighbors(data):
    existing = {}
    edge_type = ("cis_control", "mapped_to", "aws_rule")

    if edge_type in data.edge_types:
        edge_idx = data[edge_type].edge_index.cpu()
        for s, d in zip(edge_idx[0], edge_idx[1]):
            existing.setdefault(int(s), set()).add(int(d))

    return existing


def get_overlap_ids_with_alignment(cis_risk_ids, aws_risk_ids, idx_to_risk, get_aligned_overlap):
    cis_risk_names = [idx_to_risk[int(r)] for r in cis_risk_ids]
    aws_risk_names = [idx_to_risk[int(r)] for r in aws_risk_ids]

    direct_overlap_names, aligned_overlap_names = get_aligned_overlap(
        cis_risk_names,
        aws_risk_names
    )

    direct_overlap_ids = {
        int(r) for r in cis_risk_ids
        if idx_to_risk[int(r)] in direct_overlap_names
    }

    aligned_overlap_ids = {
        int(r) for r in cis_risk_ids
        if idx_to_risk[int(r)] in aligned_overlap_names
    }

    return direct_overlap_ids, aligned_overlap_ids