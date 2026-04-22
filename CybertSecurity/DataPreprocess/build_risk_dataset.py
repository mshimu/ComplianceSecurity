###############################################################################
# Creates dataset for risk prediction
###############################################################################

import json
import os
from collections import defaultdict

BASE_DIR = "Database/CyberSecurity/processed"

AWS_RULES_FILE = os.path.join(BASE_DIR, "aws_rules_full.json")
AZURE_POLICIES_FILE = os.path.join(BASE_DIR, "azure_policies.json")
AWS_RISK_FILE = os.path.join(BASE_DIR, "aws_rule_causal_edges.json")
AZURE_RISK_FILE = os.path.join(BASE_DIR, "azure_policy_causal_edges.json")

OUTPUT_FILE = os.path.join(BASE_DIR, "risk_dataset.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize_ws(text):
    return " ".join(str(text).split()).strip()


def humanize_rule_name(text):
    if not text:
        return ""
    return normalize_ws(str(text).replace("-", " ").replace("_", " "))


def build_aws_rule_text(rule):
    parts = []

    rule_name = humanize_rule_name(rule.get("rule_name", ""))
    identifier = humanize_rule_name(rule.get("identifier", ""))
    description = rule.get("description", "")
    note = rule.get("note", "")

    if rule_name:
        parts.append(f"Rule name: {rule_name}")
    if identifier:
        parts.append(f"Identifier: {identifier}")
    if description:
        parts.append(f"Description: {description}")
    if note:
        parts.append(f"Note: {note}")

    param_texts = []
    for p in rule.get("parameters", []):
        if isinstance(p, dict):
            name = humanize_rule_name(p.get("name", ""))
            desc = p.get("description", "")
            if name or desc:
                param_texts.append(f"{name} {desc}".strip())

    if param_texts:
        parts.append("Parameters: " + " ; ".join(param_texts))

    return normalize_ws(" ".join(parts))


def build_azure_policy_text(policy):
    parts = []

    policy_guid = str(policy.get("policy_guid", "")).strip()
    policy_definition_id = str(policy.get("policy_definition_id", "")).strip()
    policy_reference_id = str(policy.get("policy_definition_reference_id", "")).strip()
    definition_version = str(policy.get("definition_version", "")).strip()
    text = str(policy.get("text", "")).strip()

    if policy_guid:
        parts.append(f"Policy GUID: {policy_guid}")
    if policy_definition_id:
        parts.append(f"Definition ID: {policy_definition_id}")
    if policy_reference_id:
        parts.append(f"Reference ID: {policy_reference_id}")
    if definition_version:
        parts.append(f"Version: {definition_version}")
    if text:
        parts.append(text)

    return normalize_ws(" ".join(parts))


def build_risk_lookup(edges):
    lookup = defaultdict(set)

    for row in edges:
        cause = str(row.get("cause", "")).strip()
        effect = str(row.get("effect", "")).strip()

        if cause and effect:
            lookup[cause].add(effect)

    return lookup


def build_dataset():
    aws_rules = load_json(AWS_RULES_FILE)
    azure_policies = load_json(AZURE_POLICIES_FILE)
    aws_edges = load_json(AWS_RISK_FILE)
    azure_edges = load_json(AZURE_RISK_FILE)

    aws_risk_lookup = build_risk_lookup(aws_edges)
    azure_risk_lookup = build_risk_lookup(azure_edges)

    dataset = []

    # AWS rows
    for rule in aws_rules:
        candidate_id = str(rule.get("rule_name", "")).strip()
        if not candidate_id:
            continue

        risk_labels = sorted(list(aws_risk_lookup.get(candidate_id, set())))
        if len(risk_labels) == 0:
            continue

        dataset.append({
            "candidate_id": candidate_id,
            "provider": "aws",
            "text": build_aws_rule_text(rule),
            "risk_labels": risk_labels
        })

    # Azure rows
    for policy in azure_policies:
        candidate_id = str(policy.get("policy_guid", "")).strip()
        if not candidate_id:
            continue

        risk_labels = sorted(list(azure_risk_lookup.get(candidate_id, set())))
        if len(risk_labels) == 0:
            continue

        dataset.append({
            "candidate_id": candidate_id,
            "provider": "azure",
            "text": build_azure_policy_text(policy),
            "risk_labels": risk_labels
        })

    return dataset


def main():
    dataset = build_dataset()
    save_json(dataset, OUTPUT_FILE)

    aws_count = sum(1 for row in dataset if row["provider"] == "aws")
    azure_count = sum(1 for row in dataset if row["provider"] == "azure")

    print("Risk dataset created.")
    print(f"Total rows   : {len(dataset)}")
    print(f"AWS rows     : {aws_count}")
    print(f"Azure rows   : {azure_count}")
    print(f"Saved to     : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()