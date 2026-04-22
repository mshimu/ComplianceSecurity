# =================================================================================
# Data pre-processing pipeline.
# =================================================================================

import os
import re
import json
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ===============================
# PATHS
# ===============================
RAW_FOLDER = "Database/CyberSecurity"
OUTPUT_FOLDER = "Database/CyberSecurity/processed"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("Loading embedding model...")
model = SentenceTransformer("all-mpnet-base-v2")


# =================================================================================
# 1. LOAD CIS + NIST EXCEL
# =================================================================================
def load_cis_nist_data(excel_path):
    df = pd.read_excel(excel_path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.replace(r"\.+$", "", regex=True)

    print("Detected columns:", df.columns.tolist())

    records = []

    for _, row in df.iterrows():
        cis_sub = str(row.get("CIS Sub-Control", "")).strip()

        if not re.match(r"^\d+\.\d+$", cis_sub):
            continue

        title = str(row.get("Title", "")).strip()
        desc = str(row.get("Description", "")).strip()
        nist_id = str(row.get("NIST Control Num", "")).strip()
        nist_name = str(row.get("Control Name", "")).strip()
        nist_desc = str(row.get("NIST Control Description", "")).strip()

        if not title or title == "nan":
            continue

        records.append({
            "cis_id": cis_sub,
            "title": title,
            "description": desc,
            "nist_control": nist_id,
            "nist_name": nist_name,
            "nist_description": nist_desc
        })

    return records


# =================================================================================
# 2. LOAD AWS + AZURE FILES
# =================================================================================
def load_aws_rules():
    with open(f"{OUTPUT_FOLDER}/aws_rules_full.json", "r", encoding="utf-8") as f:
        rules = json.load(f)

    print("Total AWS rules loaded:", len(rules))
    return rules


def load_azure_policies():
    with open(f"{OUTPUT_FOLDER}/azure_policies.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_azure_candidate_pairs():
    with open(f"{OUTPUT_FOLDER}/azure_candidate_pairs.json", "r", encoding="utf-8") as f:
        return json.load(f)


# =================================================================================
# 3. TEXT HELPERS
# =================================================================================
def normalize_ws(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def humanize_rule_name(text):
    if not text:
        return ""
    text = text.replace("-", " ").replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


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
    text = str(policy.get("text", "")).strip()

    if policy_guid:
        parts.append(f"Policy GUID: {policy_guid}")
    if policy_definition_id:
        parts.append(f"Definition ID: {policy_definition_id}")
    if text:
        parts.append(text)

    return normalize_ws(" ".join(parts))


def build_cis_text(c):
    cis_id = c.get("cis_id", "")
    title = c.get("title", "")
    desc = c.get("description", "")
    return normalize_ws(f"CIS {cis_id}. {title}. {desc}")


# =================================================================================
# 4. AWS CANDIDATE GENERATION
# =================================================================================
def build_candidate_pairs(cis_data, aws_rules, model, top_k=20):
    print("Building AWS candidate pairs...")

    cis_texts = [build_cis_text(c) for c in cis_data]
    aws_texts = [build_aws_rule_text(r) for r in aws_rules]

    cis_emb = model.encode(cis_texts, normalize_embeddings=True)
    aws_emb = model.encode(aws_texts, normalize_embeddings=True)

    sim = cosine_similarity(cis_emb, aws_emb)

    candidates = []

    for i, sims in enumerate(sim):
        top_idx = sims.argsort()[-top_k:][::-1]

        for j in top_idx:
            candidates.append({
                "cis_id": cis_data[i]["cis_id"],
                "candidate_id": aws_rules[j]["rule_name"],
                "provider": "aws",
                "score": float(sims[j]),
                "candidate_text": build_aws_rule_text(aws_rules[j])
            })

    return candidates


# =================================================================================
# 5. CAUSAL EDGE GENERATION
# =================================================================================
def generate_causal_edges(cis_data):
    NIST_RISK_MAP = {
        "AC": "UnauthorizedAccess",
        "IA": "IdentityRisk",
        "AU": "AuditFailure",
        "SI": "SystemIntegrityRisk",
        "CM": "SecurityMisconfiguration",
        "CP": "RecoveryRisk",
        "IR": "IncidentResponseRisk"
    }

    RISK_KEYWORDS = {
        "AssetVisibilityRisk": ["inventory", "asset discovery"],
        "UnauthorizedAccess": ["unauthorized", "access", "permission"],
        "AuditFailure": ["log", "monitor", "audit", "trail"],
        "SecurityMisconfiguration": ["secure", "protect", "configuration"],
        "DataExposure": ["public", "exposed", "s3", "bucket"],
        "IdentityRisk": ["iam", "credential", "authentication", "user"],
        "NetworkExposure": ["port", "cidr", "0.0.0.0"]
    }

    edges = []

    for c in cis_data:
        cid = c["cis_id"]
        text = (c.get("title", "") + " " + c.get("description", "")).lower()
        risks = set()

        nist = str(c.get("nist_control", "")).strip()
        if nist and nist.lower() != "nan":
            prefix = nist.split("-")[0]
            if prefix in NIST_RISK_MAP:
                risks.add(NIST_RISK_MAP[prefix])

        for risk, keywords in RISK_KEYWORDS.items():
            if any(k in text for k in keywords):
                risks.add(risk)

        if len(risks) == 0:
            risks.add("SecurityMisconfiguration")

        for r in risks:
            edges.append({
                "cause": cid,
                "effect": r
            })

    return edges


def generate_aws_rule_causal_edges(aws_rules):
    RISK_PATTERNS = {
        "AssetVisibilityRisk": [
            "tagged", "tag keys", "asset inventory", "resource inventory", "discovery"
        ],
        "UnauthorizedAccess": [
            "unauthenticated", "authorization", "privilege", "iam",
            "identity pool", "user pool", "mfa", "access", "permission", "policy"
        ],
        "AuditFailure": [
            "logging", "cloudtrail", "cloudwatch", "audit logging",
            "field level logging", "access logs", "detection", "finding",
            "threat", "guardduty"
        ],
        "SecurityMisconfiguration": [
            "non_compliant", "noncompliant", "misconfiguration",
            "not configured", "disabled", "deletion protection disabled",
            "privileged mode", "backup", "retention", "snapshot"
        ],
        "DataExposure": [
            "publicly accessible", "public access", "public access prohibited",
            "public access block", "exposed", "bucket public", "s3 bucket",
            "unencrypted"
        ],
        "EncryptionRisk": [
            "encryption", "kms", "tls", "https", "at rest", "in transit"
        ],
        "NetworkExposure": [
            "security group", "ingress", "egress", "cidr",
            "0.0.0.0", "ssh", "rdp", "port"
        ]
    }

    fallback_unauth_keywords = ["access", "permission", "policy"]

    edges = []

    for r in aws_rules:
        rid = str(r.get("rule_name", "")).strip()
        if not rid:
            continue

        text = build_aws_rule_text(r).lower()
        risk_matches = []

        for risk, keywords in RISK_PATTERNS.items():
            matched = [k for k in keywords if k in text]
            if len(matched) >= 1:
                risk_matches.append((risk, len(matched)))

        if len(risk_matches) == 0:
            if any(k in text for k in fallback_unauth_keywords):
                risk_matches.append(("UnauthorizedAccess", 1))

        risk_matches = sorted(risk_matches, key=lambda x: x[1], reverse=True)[:2]

        for risk, _ in risk_matches:
            edges.append({
                "cause": rid,
                "effect": risk
            })

    print("AWS rules matched to at least one risk:", len(set(e["cause"] for e in edges)))
    return edges


def generate_azure_policy_causal_edges(azure_policies):
    RISK_PATTERNS = {
        "UnauthorizedAccess": [
            "access", "identity", "authentication", "authorization",
            "rbac", "mfa", "owner permissions", "write permissions"
        ],
        "AuditFailure": [
            "audit", "activity log", "resource logs", "logging",
            "alert", "diagnostic"
        ],
        "SecurityMisconfiguration": [
            "policy", "compliance", "secure", "configuration",
            "defender", "baseline", "approved"
        ],
        "DataExposure": [
            "public access", "public network access", "publicly accessible",
            "storage account public access", "external accounts"
        ],
        "EncryptionRisk": [
            "encryption", "customer-managed key", "byok", "tls", "ssl",
            "https", "double encrypted", "encrypt data at rest"
        ],
        "NetworkExposure": [
            "firewall", "network access", "virtual network", "nsg",
            "security group", "management ports", "private link", "flow logs"
        ],
        "IdentityRisk": [
            "azure active directory administrator", "managed identity",
            "rbac", "custom rbac roles", "mfa"
        ]
    }

    edges = []

    for p in azure_policies:
        pid = str(p.get("policy_guid", "")).strip()
        if not pid:
            continue

        text = build_azure_policy_text(p).lower()
        matched = False

        for risk, keywords in RISK_PATTERNS.items():
            if any(k in text for k in keywords):
                edges.append({
                    "cause": pid,
                    "effect": risk
                })
                matched = True

        if not matched:
            edges.append({
                "cause": pid,
                "effect": "SecurityMisconfiguration"
            })

    return edges


# =================================================================================
# 6. EMBEDDINGS
# =================================================================================
def generate_structured_embeddings(
    cis_data,
    aws_rules,
    azure_policies,
    cis_causal_edges,
    aws_rule_causal_edges,
    azure_policy_causal_edges
):
    cis_embeddings = {}
    for c in cis_data:
        cid = c["cis_id"]
        text = normalize_ws(c.get("title", "") + " " + c.get("description", ""))
        cis_embeddings[cid] = model.encode(text).tolist()

    aws_embeddings = {}
    for r in aws_rules:
        rid = r["rule_name"]
        text = build_aws_rule_text(r)
        aws_embeddings[rid] = model.encode(text).tolist()

    azure_embeddings = {}
    for p in azure_policies:
        pid = p["policy_guid"]
        text = build_azure_policy_text(p)
        azure_embeddings[pid] = model.encode(text).tolist()

    all_risks = set()

    for edge in cis_causal_edges:
        all_risks.add(edge["effect"])
    for edge in aws_rule_causal_edges:
        all_risks.add(edge["effect"])
    for edge in azure_policy_causal_edges:
        all_risks.add(edge["effect"])

    risk_embeddings = {}
    for risk in sorted(all_risks):
        risk_embeddings[risk] = model.encode(risk).tolist()

    return {
        "cis_control": cis_embeddings,
        "aws_rule": aws_embeddings,
        "azure_policy": azure_embeddings,
        "risk": risk_embeddings
    }


# =================================================================================
# MAIN PIPELINE
# =================================================================================
def main():
    print("Starting pipeline...")

    excel_path = os.path.join(
        RAW_FOLDER,
        "mappings",
        "CIS_Controls_Mapping_to_NIST.xlsx"
    )

    cis_data = load_cis_nist_data(excel_path)
    print("Total CIS records:", len(cis_data))

    aws_rules = load_aws_rules()
    azure_policies = load_azure_policies()
    azure_candidate_pairs = load_azure_candidate_pairs()

    print("Total Azure policies loaded:", len(azure_policies))
    print("Total Azure candidate pairs loaded:", len(azure_candidate_pairs))

    aws_candidate_pairs = build_candidate_pairs(cis_data, aws_rules, model)
    print("Total AWS candidate pairs:", len(aws_candidate_pairs))

    candidate_pairs = aws_candidate_pairs + azure_candidate_pairs
    print("Total combined candidate pairs:", len(candidate_pairs))

    cis_causal_edges = generate_causal_edges(cis_data)
    print("Total CIS causal edges:", len(cis_causal_edges))

    aws_rule_causal_edges = generate_aws_rule_causal_edges(aws_rules)
    print("Total AWS rule causal edges:", len(aws_rule_causal_edges))

    azure_policy_causal_edges = generate_azure_policy_causal_edges(azure_policies)
    print("Total Azure policy causal edges:", len(azure_policy_causal_edges))

    embeddings = generate_structured_embeddings(
        cis_data,
        aws_rules,
        azure_policies,
        cis_causal_edges,
        aws_rule_causal_edges,
        azure_policy_causal_edges
    )

    json.dump(cis_data, open(f"{OUTPUT_FOLDER}/cis_data.json", "w"), indent=2)
    json.dump(candidate_pairs, open(f"{OUTPUT_FOLDER}/candidate_pairs.json", "w"), indent=2)
    json.dump(cis_causal_edges, open(f"{OUTPUT_FOLDER}/cis_causal_edges.json", "w"), indent=2)
    json.dump(aws_rule_causal_edges, open(f"{OUTPUT_FOLDER}/aws_rule_causal_edges.json", "w"), indent=2)
    json.dump(azure_policy_causal_edges, open(f"{OUTPUT_FOLDER}/azure_policy_causal_edges.json", "w"), indent=2)
    json.dump(embeddings, open(f"{OUTPUT_FOLDER}/embeddings.json", "w"))

    print("✅ PIPELINE COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()