###################################################################################
# Maps Azure policies to CIS controls. Extracts candidate pairs (Azure side)
###################################################################################

import json
import re
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path("Database/CyberSecurity")
AZURE_CIS_FILE = BASE_DIR / "mappings" / "Azure_CISv2_0_0.json"
OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_azure_group_name(group_name: str) -> str:
    # CIS_Azure_2.0.0_4.3.7 -> 4.3.7
    m = re.match(r"^CIS_Azure_\d+\.\d+\.\d+_(.+)$", group_name)
    return m.group(1) if m else group_name


def extract_policy_guid(policy_definition_id: str) -> str:
    return policy_definition_id.rstrip("/").split("/")[-1]


def parse_policy_definition_groups(azure_json):
    props = azure_json.get("properties", {})
    groups = props.get("policyDefinitionGroups", [])

    azure_cis_controls = []
    for g in groups:
        name = str(g.get("name", "")).strip()
        if not name:
            continue
        cis_id = normalize_azure_group_name(name)
        azure_cis_controls.append({
            "group_name": name,
            "cis_id": cis_id,
            "additional_metadata_id": g.get("additionalMetadataId", "")
        })

    return azure_cis_controls


def parse_global_parameters(azure_json):
    props = azure_json.get("properties", {})
    global_params = props.get("parameters", {})

    parameter_text_lookup = {}

    for param_name, param_obj in global_params.items():
        meta = param_obj.get("metadata", {})
        display_name = normalize_ws(meta.get("displayName", ""))
        raw_desc = str(meta.get("description", "")).strip()
        deprecated = meta.get("deprecated", False)

        # ignore URL-like descriptions
        if raw_desc.startswith("http") or "https://" in raw_desc or "http://" in raw_desc:
            description = ""
        else:
            description = normalize_ws(raw_desc)

        lowered_key = param_name.lower()

        # helper / setting parameters should not become main policy text
        helper_like = (
            lowered_key.startswith("linux")
            or lowered_key.startswith("required")
            or lowered_key.startswith("maximum")
            or lowered_key.startswith("resourcegroupname")
            or lowered_key.startswith("approved")
            or lowered_key.startswith("setting-")
            or lowered_key.startswith("audit_effect")
        )

        text_parts = []

        if display_name and not helper_like:
            text_parts.append(display_name)

        if description and not helper_like:
            text_parts.append(description)

        if deprecated and not helper_like:
            text_parts.append("deprecated")

        parameter_text_lookup[param_name] = {
            "display_name": display_name,
            "description": description,
            "deprecated": deprecated,
            "helper_like": helper_like,
            "text": normalize_ws(" ".join(text_parts))
        }

    return parameter_text_lookup


def parse_policy_definitions(azure_json, parameter_text_lookup):
    props = azure_json.get("properties", {})
    policy_defs = props.get("policyDefinitions", [])

    azure_cis_to_policies = defaultdict(list)
    azure_policy_to_cis = defaultdict(list)
    azure_policies = []

    seen_policy = set()

    for item in policy_defs:
        policy_definition_id = str(item.get("policyDefinitionId", "")).strip()
        policy_guid = extract_policy_guid(policy_definition_id)
        reference_id = str(item.get("policyDefinitionReferenceId", "")).strip()
        definition_version = str(item.get("definitionVersion", "")).strip()
        group_names = item.get("groupNames", [])
        policy_params = item.get("parameters", {})

        # Map policy <-> CIS controls from groupNames
        normalized_cis_ids = []
        for group_name in group_names:
            cis_id = normalize_azure_group_name(group_name)
            normalized_cis_ids.append(cis_id)

            if policy_guid and policy_guid not in azure_cis_to_policies[cis_id]:
                azure_cis_to_policies[cis_id].append(policy_guid)

            if cis_id and cis_id not in azure_policy_to_cis[policy_guid]:
                azure_policy_to_cis[policy_guid].append(cis_id)

        # Build readable text mainly from the PARAMETERS section
        referenced_texts = []
        referenced_param_keys = []

        for policy_param_name, policy_param_obj in policy_params.items():
            value_expr = str(policy_param_obj.get("value", "")).strip()

            # extract actual referenced top-level parameter name from [parameters('...')]
            m = re.search(r"\[parameters\('([^']+)'\)\]", value_expr)
            if m:
                referenced_key = m.group(1)
            else:
                referenced_key = policy_param_name

            referenced_param_keys.append(referenced_key)

            info = parameter_text_lookup.get(referenced_key, {})
            if info.get("helper_like", False):
                continue

            text = info.get("text", "")
            if text:
                referenced_texts.append(text)

        # Deduplicate while preserving order
        dedup_texts = []
        seen_text = set()
        for txt in referenced_texts:
            if txt and txt not in seen_text:
                dedup_texts.append(txt)
                seen_text.add(txt)

        combined_text = normalize_ws(" ".join(dedup_texts))

        # Fallbacks if parameter text is empty
        if not combined_text:
            readable_groups = [normalize_azure_group_name(g) for g in group_names if g]

            if readable_groups:
                combined_text = "Azure policy for CIS control " + " ".join(readable_groups)
            elif reference_id:
                combined_text = "Azure policy " + reference_id.replace("-", " ")
            else:
                combined_text = "Azure policy"

        if policy_guid and policy_guid not in seen_policy:
            azure_policies.append({
                "policy_guid": policy_guid,
                "policy_definition_id": policy_definition_id,
                "policy_definition_reference_id": reference_id,
                "definition_version": definition_version,
                "group_names": group_names,
                "cis_ids": normalized_cis_ids,
                "parameter_keys": referenced_param_keys,
                "text": combined_text
            })
            seen_policy.add(policy_guid)

    return dict(azure_cis_to_policies), dict(azure_policy_to_cis), azure_policies


def build_azure_candidate_pairs(azure_cis_to_policies, azure_policies):
    text_lookup = {
        row["policy_guid"]: row.get("text", "")
        for row in azure_policies
    }

    pairs = []
    for cis_id, policy_guids in azure_cis_to_policies.items():
        for policy_guid in policy_guids:
            pairs.append({
                "cis_id": str(cis_id),
                "candidate_id": policy_guid,
                "provider": "azure",
                "score": 1.0,
                "candidate_text": text_lookup.get(policy_guid, "")
            })

    return pairs


def main():
    azure_json = load_json(AZURE_CIS_FILE)

    azure_cis_controls = parse_policy_definition_groups(azure_json)
    parameter_text_lookup = parse_global_parameters(azure_json)

    azure_cis_to_policies, azure_policy_to_cis, azure_policies = parse_policy_definitions(
        azure_json,
        parameter_text_lookup
    )

    azure_candidate_pairs = build_azure_candidate_pairs(
        azure_cis_to_policies,
        azure_policies
    )

    save_json(azure_cis_controls, OUTPUT_DIR / "azure_cis_controls.json")
    save_json(parameter_text_lookup, OUTPUT_DIR / "azure_parameter_text_lookup.json")
    save_json(azure_cis_to_policies, OUTPUT_DIR / "azure_cis_to_policies.json")
    save_json(azure_policy_to_cis, OUTPUT_DIR / "azure_policy_to_cis.json")
    save_json(azure_policies, OUTPUT_DIR / "azure_policies.json")
    save_json(azure_candidate_pairs, OUTPUT_DIR / "azure_candidate_pairs.json")

    print("Done.")
    print(f"Azure CIS controls parsed: {len(azure_cis_controls)}")
    print(f"Azure CIS -> policy mappings: {len(azure_cis_to_policies)}")
    print(f"Azure unique policies: {len(azure_policies)}")
    print(f"Azure candidate pairs: {len(azure_candidate_pairs)}")


if __name__ == "__main__":
    main()