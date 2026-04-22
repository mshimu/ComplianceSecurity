###########################################################################
# Ranks AWS vs Azure candidates. 
# Computes dominance & coverage.
###########################################################################

import os
import json
import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict
from sentence_transformers import SentenceTransformer

# =========================================================
# PATHS
# =========================================================
BASE_DIR = "Database/CyberSecurity/processed"
MODEL_DIR = "Database/CyberSecurity/model"

DATA_FILE = os.path.join(BASE_DIR, "candidate_dataset.json")
MODEL_FILE = os.path.join(MODEL_DIR, "candidate_mlp_model.pt")
OUTPUT_FILE = os.path.join(BASE_DIR, "cross_cloud_ranked_candidates.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# MODEL
# =========================================================
class CandidateMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


# =========================================================
# HELPERS
# =========================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def build_features(rows, sbert_model):
    cis_texts = [row["cis_text"] for row in rows]
    candidate_texts = [row["candidate_text"] for row in rows]
    providers = [row["provider"] for row in rows]
    similarities = [float(row.get("similarity", 0.0)) for row in rows]

    cis_embeddings = sbert_model.encode(
        cis_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    candidate_embeddings = sbert_model.encode(
        candidate_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    provider_features = np.array(
        [[1.0 if p == "azure" else 0.0] for p in providers],
        dtype=np.float32
    )
    similarity_features = np.array([[s] for s in similarities], dtype=np.float32)

    X = np.concatenate(
        [cis_embeddings, candidate_embeddings, similarity_features, provider_features],
        axis=1
    ).astype(np.float32)

    return X


# =========================================================
# MAIN
# =========================================================
def main():
    print("Loading candidate dataset...")
    data = load_json(DATA_FILE)

    # keep only usable rows
    data = [
        row for row in data
        if str(row.get("cis_text", "")).strip()
        and str(row.get("candidate_text", "")).strip()
    ]

    print(f"Total rows: {len(data)}")

    print("Loading SBERT...")
    sbert_model = SentenceTransformer("all-mpnet-base-v2")

    print("Building features...")
    X = build_features(data, sbert_model)

    print("Loading trained candidate model...")
    checkpoint = torch.load(MODEL_FILE, map_location=DEVICE)
    input_dim = checkpoint["input_dim"]

    model = CandidateMLP(input_dim=input_dim).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Scoring candidates...")
    with torch.no_grad():
        feats = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        logits = model(feats)
        probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)

    ranked_by_cis = defaultdict(list)

    for row, prob in zip(data, probs):
        ranked_by_cis[row["cis_id"]].append({
            "candidate_id": row["candidate_id"],
            "provider": row["provider"],
            "candidate_text": row["candidate_text"],
            "similarity": float(row.get("similarity", 0.0)),
            "mlp_score": float(prob),
            "pseudo_label": int(row.get("label", 0)),
            "gap_reduction_score": float(row.get("gap_reduction_score", 0.0)),
            "risk_labels": row.get("risk_labels", []),
            "reduced_risks": row.get("reduced_risks", [])
        })

    final_output = []

    for cis_id, rows in ranked_by_cis.items():
        rows_sorted = sorted(rows, key=lambda x: x["mlp_score"], reverse=True)

        aws_top = [r for r in rows_sorted if r["provider"] == "aws"][:5]
        azure_top = [r for r in rows_sorted if r["provider"] == "azure"][:5]
        overall_top = rows_sorted[:10]

        final_output.append({
            "cis_id": cis_id,
            "top_overall": overall_top,
            "top_aws": aws_top,
            "top_azure": azure_top
        })

    final_output = sorted(final_output, key=lambda x: x["cis_id"])
    save_json(final_output, OUTPUT_FILE)

    print("Cross-cloud ranking completed.")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()