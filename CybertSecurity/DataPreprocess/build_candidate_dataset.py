###############################################################################
# Creates Candidate dataset
###############################################################################

import os
import json
import sys
from collections import defaultdict
from sentence_transformers import SentenceTransformer, util
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE)
from AnalysisApp.support_analysis import build_candidate_label_rows
from Evaluation.evaluation_loader import load_basic_resources

BASE_DIR = "Database/CyberSecurity/processed"
OUTPUT_FILE = os.path.join(BASE_DIR, "candidate_dataset.json")
CANDIDATE_PAIRS_FILE = os.path.join(BASE_DIR, "candidate_pairs.json")

model = SentenceTransformer("all-mpnet-base-v2")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize_ws(text):
    return " ".join(str(text).split()).strip()


def build_label_lookup(resources):
    """
    Build lookup:
      (cis_id, candidate_id, provider) -> label row
    using support_analysis pseudo-label logic.
    """
    lookup = {}

    cis_ids = sorted(resources["cis_meta"].keys())

    for cis_id in cis_ids:
        rows = build_candidate_label_rows(resources, cis_id)

        for row in rows:
            key = (
                str(row["cis_id"]).strip(),
                str(row["candidate_id"]).strip(),
                str(row["provider"]).strip().lower()
            )
            lookup[key] = row

    return lookup


def build_cis_text_lookup(resources):
    lookup = {}

    for cis_id, meta in resources["cis_meta"].items():
        title = meta.get("title", "")
        desc = meta.get("description", "")
        lookup[str(cis_id).strip()] = normalize_ws(f"CIS {cis_id}. {title}. {desc}")

    return lookup


def cosine_score(text_a, text_b):
    emb_a = model.encode(text_a, convert_to_tensor=True, normalize_embeddings=True)
    emb_b = model.encode(text_b, convert_to_tensor=True, normalize_embeddings=True)
    return float(util.cos_sim(emb_a, emb_b).item())


def build_dataset():
    resources = load_basic_resources()
    candidate_pairs = load_json(CANDIDATE_PAIRS_FILE)

    label_lookup = build_label_lookup(resources)
    cis_text_lookup = build_cis_text_lookup(resources)

    dataset = []
    missing_label_count = 0

    for row in candidate_pairs:
        cis_id = str(row.get("cis_id", "")).strip()
        candidate_id = str(row.get("candidate_id", "")).strip()
        provider = str(row.get("provider", "")).strip().lower()
        candidate_text = normalize_ws(row.get("candidate_text", ""))

        if not cis_id or not candidate_id or not provider:
            continue

        cis_text = cis_text_lookup.get(cis_id, "")
        if not cis_text:
            continue

        if not candidate_text:
            # skip empty text candidates
            continue

        key = (cis_id, candidate_id, provider)
        label_row = label_lookup.get(key)

        # negative if no pseudo-label row exists
        if label_row is None:
            missing_label_count += 1
            label = 0
            gap_reduction_score = 0.0
            reduced_risks = []
            risk_labels = []
        else:
            label = int(label_row.get("label", 0))
            gap_reduction_score = float(label_row.get("gap_reduction_score", 0.0))
            reduced_risks = label_row.get("reduced_risks", [])
            risk_labels = label_row.get("risk_labels", [])

        similarity = cosine_score(cis_text, candidate_text)

        dataset.append({
            "cis_id": cis_id,
            "candidate_id": candidate_id,
            "provider": provider,
            "cis_text": cis_text,
            "candidate_text": candidate_text,
            "similarity": similarity,
            "risk_labels": risk_labels,
            "reduced_risks": reduced_risks,
            "gap_reduction_score": gap_reduction_score,
            "label": label
        })

    return dataset, missing_label_count


def main():
    dataset, missing_label_count = build_dataset()
    save_json(dataset, OUTPUT_FILE)

    total = len(dataset)
    pos = sum(1 for x in dataset if x["label"] == 1)
    neg = total - pos
    aws_count = sum(1 for x in dataset if x["provider"] == "aws")
    azure_count = sum(1 for x in dataset if x["provider"] == "azure")

    print("Candidate dataset created.")
    print(f"Total rows          : {total}")
    print(f"Positive labels     : {pos}")
    print(f"Negative labels     : {neg}")
    print(f"AWS rows            : {aws_count}")
    print(f"Azure rows          : {azure_count}")
    print(f"Missing label rows  : {missing_label_count}")
    print(f"Saved to            : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()