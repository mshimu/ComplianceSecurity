# Computes: support quality, confidence score, mapped rule counts
#########################################################################

import sys
import os
import json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from graph_utils import *

RISK_ALIGNMENT = {
    "SystemIntegrityRisk": {"SecurityMisconfiguration", "UnauthorizedAccess"},
    "RecoveryRisk": {"SecurityMisconfiguration"},
    "IncidentResponseRisk": {"AuditFailure"},
    "IdentityRisk": {"UnauthorizedAccess"},
    "AssetVisibilityRisk": {"AuditFailure"},
}


def get_aligned_overlap(cis_risk_names, candidate_risk_names):
    cis_set = set(cis_risk_names)
    cand_set = set(candidate_risk_names)

    direct_overlap = cis_set & cand_set
    aligned_supported_cis = set()

    for cis_risk in cis_set:
        mapped_risks = RISK_ALIGNMENT.get(cis_risk, set())
        if mapped_risks & cand_set:
            aligned_supported_cis.add(cis_risk)

    return direct_overlap, aligned_supported_cis


def get_support_quality(cis_risk_count, mapped_rule_count, mapped_with_risk_edges, covered_risk_count):
    if cis_risk_count == 0 or mapped_rule_count == 0:
        return "LOW"
    if covered_risk_count == 0:
        return "PARTIAL"
    if mapped_with_risk_edges >= 2 and covered_risk_count >= 1:
        return "RELIABLE"
    return "PARTIAL"


def compute_confidence_score(
    cis_risk_count,
    mapped_rule_count,
    mapped_with_risk_edges,
    covered_risk_count,
    empty_risk_rule_count
):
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
    return round(max(0.0, score - penalty), 2)


def compute_support_score(
    semantic_score,
    direct_overlap_count,
    aligned_overlap_count,
    mapped_rule_count
):
    return round(
        0.4 * semantic_score
        + 0.3 * min(direct_overlap_count, 1)
        + 0.2 * min(aligned_overlap_count, 1)
        + 0.1 * min(mapped_rule_count / 5.0, 1.0),
        4
    )


def load_azure_helpers():
    base = "Database/CyberSecurity/processed"

    azure_policy_edges_path = os.path.join(base, "azure_policy_causal_edges.json")
    azure_policies_path = os.path.join(base, "azure_policies.json")
    azure_policy_to_cis_path = os.path.join(base, "azure_policy_to_cis.json")

    azure_policy_risks = {}
    azure_meta = {}
    azure_policy_to_cis = {}

    if os.path.exists(azure_policy_edges_path):
        with open(azure_policy_edges_path, "r", encoding="utf-8") as f:
            edges = json.load(f)

        for e in edges:
            pid = str(e.get("cause", "")).strip()
            risk = str(e.get("effect", "")).strip()
            if pid and risk:
                azure_policy_risks.setdefault(pid, set()).add(risk)

    if os.path.exists(azure_policies_path):
        with open(azure_policies_path, "r", encoding="utf-8") as f:
            rows = json.load(f)

        for row in rows:
            pid = str(row.get("policy_guid", "")).strip()
            if pid:
                azure_meta[pid] = {
                    "text": row.get("text", ""),
                    "definition_version": row.get("definition_version", ""),
                    "policy_definition_reference_id": row.get("policy_definition_reference_id", ""),
                    "cis_ids": row.get("cis_ids", []),
                }

    if os.path.exists(azure_policy_to_cis_path):
        with open(azure_policy_to_cis_path, "r", encoding="utf-8") as f:
            azure_policy_to_cis = json.load(f)

    return azure_policy_risks, azure_meta, azure_policy_to_cis


def get_azure_policy_risks(policy_guid, azure_policy_risks):
    return sorted(list(azure_policy_risks.get(policy_guid, set())))


def compute_candidate_gap_reduction(cis_risks, currently_covered_risks, candidate_risks):
    missing_before = set(cis_risks) - set(currently_covered_risks)

    direct_overlap, aligned_overlap = get_aligned_overlap(
        sorted(list(missing_before)),
        sorted(list(candidate_risks))
    )

    reduced_risks = set(direct_overlap) | set(aligned_overlap)
    missing_after = missing_before - reduced_risks

    reduction_score = 0.0
    if len(missing_before) > 0:
        reduction_score = len(reduced_risks) / len(missing_before)

    return {
        "missing_before": sorted(list(missing_before)),
        "reduced_risks": sorted(list(reduced_risks)),
        "missing_after": sorted(list(missing_after)),
        "gap_reduction_score": round(reduction_score, 4),
        "is_useful": 1 if len(reduced_risks) > 0 else 0
    }


def build_control_context(resources, cis_id, semantic_score=0.0):
    data = resources["data"]
    cis_to_idx = resources["cis_to_idx"]
    idx_to_aws = resources["idx_to_aws"]
    idx_to_risk = resources["idx_to_risk"]
    aws_meta = resources.get("aws_meta", {})
    cis_meta = resources.get("cis_meta", {})

    azure_policy_risks, azure_meta, azure_policy_to_cis = load_azure_helpers()

    cis_id = str(cis_id).strip()
    if cis_id not in cis_to_idx:
        raise ValueError(f"CIS ID not found: {cis_id}")

    cis_idx = cis_to_idx[cis_id]

    cis_risk_ids = get_cis_risks(data, cis_idx)
    cis_risks = sorted(idx_to_risk[r] for r in cis_risk_ids)

    existing_neighbors = get_existing_rule_neighbors(data).get(cis_idx, set())

    mapped_rules = []
    covered_ids = set()
    aligned_supported_risks = set()
    mapped_with_risk_edges = 0
    empty_risk_rule_count = 0

    for aws_idx in sorted(existing_neighbors):
        aws_rule = idx_to_aws[aws_idx]
        aws_risk_ids = get_aws_risks(data, aws_idx)
        aws_risks = sorted(idx_to_risk[r] for r in aws_risk_ids)

        direct_overlap_ids, aligned_overlap_ids = get_overlap_ids_with_alignment(
            cis_risk_ids,
            aws_risk_ids,
            idx_to_risk,
            get_aligned_overlap
        )

        direct_overlap_names = sorted(idx_to_risk[r] for r in direct_overlap_ids)
        aligned_overlap_names = sorted(idx_to_risk[r] for r in aligned_overlap_ids)

        covered_ids |= direct_overlap_ids
        covered_ids |= aligned_overlap_ids
        aligned_supported_risks |= set(aligned_overlap_names)

        if len(aws_risk_ids) > 0:
            mapped_with_risk_edges += 1
        else:
            empty_risk_rule_count += 1

        mapped_rules.append({
            "provider": "aws",
            "candidate_id": aws_rule,
            "identifier": aws_meta.get(aws_rule, {}).get("identifier", ""),
            "description": aws_meta.get(aws_rule, {}).get("description", ""),
            "rule_risks": aws_risks,
            "covered_cis_risks": sorted(direct_overlap_names),
            "aligned_cis_risks": sorted(aligned_overlap_names),
        })

    # Azure side
    azure_candidates = []
    azure_covered_risks = set()
    azure_aligned_supported = set()

    for policy_guid, cis_list in azure_policy_to_cis.items():
        if cis_id not in cis_list:
            continue

        policy_risks = get_azure_policy_risks(policy_guid, azure_policy_risks)

        direct_overlap, aligned_overlap = get_aligned_overlap(cis_risks, policy_risks)

        azure_covered_risks |= set(direct_overlap)
        azure_covered_risks |= set(aligned_overlap)
        azure_aligned_supported |= set(aligned_overlap)

        azure_candidates.append({
            "provider": "azure",
            "candidate_id": policy_guid,
            "text": azure_meta.get(policy_guid, {}).get("text", ""),
            "definition_version": azure_meta.get(policy_guid, {}).get("definition_version", ""),
            "rule_risks": sorted(policy_risks),
            "covered_cis_risks": sorted(list(direct_overlap)),
            "aligned_cis_risks": sorted(list(aligned_overlap)),
        })

    missing_ids = {
        r_id for r_id in cis_risk_ids
        if idx_to_risk[r_id] not in aligned_supported_risks
        and r_id not in covered_ids
    }

    covered_risks = sorted(idx_to_risk[r] for r in covered_ids)
    missing_risks = sorted(idx_to_risk[r] for r in missing_ids)

    total_weight = weighted_sum(cis_risks)

    support_quality = get_support_quality(
        cis_risk_count=len(cis_risk_ids),
        mapped_rule_count=len(existing_neighbors),
        mapped_with_risk_edges=mapped_with_risk_edges,
        covered_risk_count=len(covered_ids)
    )

    confidence_score = compute_confidence_score(
        cis_risk_count=len(cis_risk_ids),
        mapped_rule_count=len(existing_neighbors),
        mapped_with_risk_edges=mapped_with_risk_edges,
        covered_risk_count=len(covered_ids),
        empty_risk_rule_count=empty_risk_rule_count
    )

    support_score = compute_support_score(
        semantic_score=semantic_score,
        direct_overlap_count=len(covered_risks),
        aligned_overlap_count=len(aligned_supported_risks - set(covered_risks)),
        mapped_rule_count=len(existing_neighbors)
    )

    return {
        "cis_id": cis_id,
        "cis_idx": cis_idx,
        "cis_title": cis_meta.get(cis_id, {}).get("title", ""),
        "cis_description": cis_meta.get(cis_id, {}).get("description", ""),
        "cis_risks": cis_risks,

        "mapped_rules": mapped_rules,
        "azure_candidates": azure_candidates,

        "covered_risks": covered_risks,
        "azure_covered_risks": sorted(list(azure_covered_risks)),
        "aligned_supported_risks": sorted(aligned_supported_risks),
        "azure_aligned_supported_risks": sorted(list(azure_aligned_supported)),

        "missing_risks": missing_risks,
        "covered_risk_count": len(covered_risks),
        "aligned_risk_count": len(aligned_supported_risks),
        "missing_risk_count": len(missing_risks),

        "mapped_rule_count": len(existing_neighbors),
        "azure_policy_count": len(azure_candidates),
        "mapped_with_risk_edges": mapped_with_risk_edges,
        "empty_risk_rule_count": empty_risk_rule_count,
        "total_risk_weight": total_weight,

        "support_quality": support_quality,
        "confidence_score": confidence_score,
        "support_score": support_score,

        "existing_neighbors": existing_neighbors,
        "missing_ids": missing_ids,
    }


def build_candidate_label_rows(resources, cis_id):
    context = build_control_context(resources, cis_id)

    rows = []

    # AWS candidates
    for row in context["mapped_rules"]:
        result = compute_candidate_gap_reduction(
            cis_risks=context["cis_risks"],
            currently_covered_risks=[],
            candidate_risks=row["rule_risks"]
        )

        rows.append({
            "cis_id": cis_id,
            "candidate_id": row["candidate_id"],
            "provider": "aws",
            "candidate_text": row["description"],
            "risk_labels": row["rule_risks"],
            "reduced_risks": result["reduced_risks"],
            "gap_reduction_score": result["gap_reduction_score"],
            "label": result["is_useful"]
        })

    # Azure candidates
    for row in context["azure_candidates"]:
        result = compute_candidate_gap_reduction(
            cis_risks=context["cis_risks"],
            currently_covered_risks=[],
            candidate_risks=row["rule_risks"]
        )

        rows.append({
            "cis_id": cis_id,
            "candidate_id": row["candidate_id"],
            "provider": "azure",
            "candidate_text": row["text"],
            "risk_labels": row["rule_risks"],
            "reduced_risks": result["reduced_risks"],
            "gap_reduction_score": result["gap_reduction_score"],
            "label": result["is_useful"]
        })

    return rows


def diagnose_partial_control(context):
    reasons = []

    if context["mapped_rule_count"] == 0:
        reasons.append("No AWS rules are mapped to this CIS control.")

    if context["mapped_rule_count"] > 0 and context["mapped_with_risk_edges"] == 0:
        reasons.append("Mapped AWS rules exist, but none have AWS-to-risk edges.")

    if context["mapped_with_risk_edges"] > 0 and context["covered_risk_count"] == 0 and context["aligned_risk_count"] == 0:
        reasons.append("Mapped AWS rules have risk edges, but there is no direct or aligned overlap with CIS risks.")

    if context["aligned_risk_count"] > 0 and context["covered_risk_count"] == 0:
        reasons.append("Support exists only through aligned risk labels, not direct overlap.")

    if context["covered_risk_count"] > 0 and context["missing_risk_count"] > 0:
        reasons.append("Only part of the CIS risk set is covered; some risks remain unmatched.")

    if context["empty_risk_rule_count"] > 0:
        reasons.append("Some mapped AWS rules do not contribute risk evidence.")

    if context["azure_policy_count"] == 0:
        reasons.append("No Azure policies are linked to this CIS control.")

    if not reasons:
        reasons.append("Support is incomplete because graph evidence is still sparse.")

    return reasons


def inspect_partial_controls(resources):
    cis_meta = resources.get("cis_meta", {})
    results = []

    for cis_id in sorted(cis_meta.keys()):
        context = build_control_context(resources, cis_id)

        if context["support_quality"] == "PARTIAL":
            results.append({
                "cis_id": context["cis_id"],
                "cis_title": context["cis_title"],
                "support_quality": context["support_quality"],
                "confidence_score": context["confidence_score"],
                "support_score": context["support_score"],
                "mapped_rule_count": context["mapped_rule_count"],
                "azure_policy_count": context["azure_policy_count"],
                "mapped_with_risk_edges": context["mapped_with_risk_edges"],
                "covered_risk_count": context["covered_risk_count"],
                "aligned_risk_count": context["aligned_risk_count"],
                "missing_risk_count": context["missing_risk_count"],
                "reasons": diagnose_partial_control(context),
            })

    return results