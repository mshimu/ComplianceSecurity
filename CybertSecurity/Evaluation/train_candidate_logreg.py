#################################################################################
# Candidate: SBERT features + Logistic Regression
#################################################################################

import os
import json
import random
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score
)

# =========================================================
# PATHS
# =========================================================
BASE_DIR = "Database/CyberSecurity/processed"
MODEL_DIR = "Database/CyberSecurity/model"
OUTPUT_DIR = "Database/CyberSecurity/output_data"

DATA_FILE = os.path.join(BASE_DIR, "candidate_dataset.json")
RESULTS_FILE = os.path.join(OUTPUT_DIR, "candidate_logreg_results.json")
MODEL_FILE = os.path.join(MODEL_DIR, "candidate_logreg_model.pkl")
RAW_EVAL_FILE = os.path.join(OUTPUT_DIR, "candidate_logreg_eval_raw.npz")


os.makedirs(MODEL_DIR, exist_ok=True)

# =========================================================
# REPRODUCIBILITY
# =========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# =========================================================
# HELPERS
# =========================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# =========================================================
# LOAD DATA
# =========================================================
print("Loading candidate dataset...")
data = load_json(DATA_FILE)

data = [
    row for row in data
    if str(row.get("cis_text", "")).strip()
    and str(row.get("candidate_text", "")).strip()
]

print(f"Total usable rows: {len(data)}")

cis_texts = [row["cis_text"] for row in data]
candidate_texts = [row["candidate_text"] for row in data]
providers = [row["provider"] for row in data]
similarities = [float(row.get("similarity", 0.0)) for row in data]
labels = np.array([int(row["label"]) for row in data], dtype=np.int32)

# =========================================================
# EMBEDDINGS
# =========================================================
print("Loading SBERT...")
sbert_model = SentenceTransformer("all-mpnet-base-v2")

print("Encoding CIS texts...")
cis_embeddings = sbert_model.encode(
    cis_texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Encoding candidate texts...")
candidate_embeddings = sbert_model.encode(
    candidate_texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

provider_features = np.array([[1.0 if p == "azure" else 0.0] for p in providers], dtype=np.float32)
similarity_features = np.array([[s] for s in similarities], dtype=np.float32)

X = np.concatenate(
    [cis_embeddings, candidate_embeddings, similarity_features, provider_features],
    axis=1
).astype(np.float32)

y = labels

# =========================================================
# SPLIT
# =========================================================
indices = np.arange(len(X))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.15,
    random_state=SEED,
    shuffle=True,
    stratify=y
)

train_idx, val_idx = train_test_split(
    train_idx,
    test_size=0.1765,
    random_state=SEED,
    shuffle=True,
    stratify=y[train_idx]
)

X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

print(f"Train size: {len(X_train)}")
print(f"Val size  : {len(X_val)}")
print(f"Test size : {len(X_test)}")

# =========================================================
# BASELINE
# =========================================================
def evaluate_baseline(sim_values, y_true, threshold=0.5):
    y_pred = (np.array(sim_values) >= threshold).astype(int)

    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    try:
        results["roc_auc"] = roc_auc_score(y_true, sim_values)
    except Exception:
        results["roc_auc"] = None

    return results

# =========================================================
# MODEL
# =========================================================
print("Training Logistic Regression...")
clf = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    solver="liblinear",
    random_state=SEED
)
clf.fit(X_train, y_train)

# =========================================================
# EVALUATION
# =========================================================
def evaluate_model(name, X_split, y_split):
    y_prob = clf.predict_proba(X_split)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    results = {
        "accuracy": accuracy_score(y_split, y_pred),
        "precision": precision_score(y_split, y_pred, zero_division=0),
        "recall": recall_score(y_split, y_pred, zero_division=0),
        "f1": f1_score(y_split, y_pred, zero_division=0),
    }

    try:
        results["roc_auc"] = roc_auc_score(y_split, y_prob)
    except Exception:
        results["roc_auc"] = None

    print(f"\n===== {name} RESULTS =====")
    for k, v in results.items():
        print(f"{k}: {v}")

    return results, y_pred

val_metrics, _ = evaluate_model("VAL", X_val, y_val)
test_metrics, test_pred = evaluate_model("TEST", X_test, y_test)

baseline_results = evaluate_baseline(
    sim_values=[similarities[i] for i in test_idx],
    y_true=y_test,
    threshold=0.5
)

test_prob = clf.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= 0.5).astype(int)

test_cis_ids = np.array([data[i]["cis_id"] for i in test_idx])
test_candidate_ids = np.array([data[i]["candidate_id"] for i in test_idx])
test_providers = np.array([data[i]["provider"] for i in test_idx])

np.savez(
    RAW_EVAL_FILE,
    y_true=y_test.astype(int),
    y_pred=test_pred.astype(int),
    y_prob=test_prob.astype(float),
    cis_id=test_cis_ids,
    candidate_id=test_candidate_ids,
    provider=test_providers,
)

report = classification_report(
    y_test,
    test_pred,
    zero_division=0,
    output_dict=True
)

# =========================================================
# SAVE
# =========================================================
import joblib
joblib.dump(clf, MODEL_FILE)

results = {
    "train_size": int(len(X_train)),
    "val_size": int(len(X_val)),
    "test_size": int(len(X_test)),
    "baseline_similarity_results": baseline_results,
    "val_metrics": val_metrics,
    "test_metrics": test_metrics,
    "classification_report": report,
    "model_type": "SBERT pair features + LogisticRegression"
}

save_json(results, RESULTS_FILE)

print("\n===== BASELINE (SIMILARITY ONLY) =====")
for k, v in baseline_results.items():
    print(f"{k}: {v}")

print(f"\nModel saved to   : {MODEL_FILE}")
print(f"Results saved to : {RESULTS_FILE}")