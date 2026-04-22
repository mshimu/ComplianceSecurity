import json
import sys
import os
from support_analysis import build_control_context
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from Evaluation.evaluation_loader import load_resources

BASE = "Database/CyberSecurity/processed"

def load_json(p):
    with open(p) as f:
        return json.load(f)

def build_dataset(resources):
    data = []

    for cis_id in resources["cis_meta"].keys():
        context = build_control_context(resources, cis_id)

        for aws in context["mapped_rules"]:
            coverage = len(aws["covered_cis_risks"]) + len(aws["aligned_cis_risks"])

            data.append({
                "cis_id": cis_id,
                "aws_rule": aws["aws_rule"],
                "coverage": coverage,
                "label": 1 if coverage > 0 else 0
            })

    return data

def main():

    resources = load_resources()

    dataset = build_dataset(resources)

    with open(f"{BASE}/coverage_dataset.json", "w") as f:
        json.dump(dataset, f, indent=2)

    print("Dataset created:", len(dataset))

if __name__ == "__main__":
    main()