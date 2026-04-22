import json
from pathlib import Path

INPUT_FILE = Path("Database/CyberSecurity/processed/cross_cloud_overlap_report.json")
OUTPUT_FILE = Path("Database/CyberSecurity/processed/cross_cloud_inconsistency.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def analyze():
    data = load_json(INPUT_FILE)

    results = []

    for row in data:
        aws = row["aws_rule_count"]
        azure = row["azure_policy_count"]

        if aws > 0 and azure == 0:
            inconsistency = "AWS_ONLY_MAPPING"
        elif azure > 0 and aws == 0:
            inconsistency = "AZURE_ONLY_MAPPING"
        elif aws > 0 and azure > 0:
            inconsistency = "BOTH_PRESENT"
        else:
            inconsistency = "NO_MAPPING"

        results.append({
            "cis_id": row["cis_id"],
            "title": row.get("title", ""),
            "aws_rule_count": aws,
            "azure_policy_count": azure,
            "status": row["status"],
            "inconsistency_type": inconsistency
        })

    return results


def main():
    results = analyze()
    save_json(results, OUTPUT_FILE)

    print("Done.")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()