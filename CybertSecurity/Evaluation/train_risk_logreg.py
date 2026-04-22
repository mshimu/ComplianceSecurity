################################################################################
# Risk: SBERT + Logistic Regression
# Baseline comparison
################################################################################

import os
import json
import random
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score

# =========================================================
# PATHS
# =========================================================
BASE_DIR = "Database/CyberSecurity/processed"
MODEL_DIR = "Database/CyberSecurity/model"
OUTPUT_DIR = "Database/CyberSecurity/output_data"

DATA_FILE = os.path.join(BASE_DIR, "risk_dataset.json")
RESULTS_FILE = os.path.join(OUTPUT_DIR, "risk_logreg_results.json")
MODEL_FILE = os.path.join(MODEL_DIR, "risk_logreg_model.pkl")
LABEL_MAP_FILE = os.path.join(OUTPUT_DIR, "risk_logreg_label_map.json")
RAW_EVAL_FILE = os.path.join(OUTPUT_DIR, "risk_logreg_eval_raw.npz")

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
print("Loading risk dataset...")
data = load_json(DATA_FILE)

texts = [row["text"] for row in data]
providers = [row["provider"] for row in data]
risk_labels = [row["risk_labels"] for row in data]

print(f"Total samples: {len(data)}")

# =========================================================
# LABEL BINARIZATION
# =========================================================
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(risk_labels)

save_json({"classes": mlb.classes_.tolist()}, LABEL_MAP_FILE)
print("Classes:", mlb.classes_.tolist())

# =========================================================
# EMBEDDINGS
# =========================================================
print("Loading SBERT...")
sbert_model = SentenceTransformer("all-mpnet-base-v2")

print("Encoding texts...")
text_embeddings = sbert_model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

provider_features = np.array([[1.0 if p == "azure" else 0.0] for p in providers], dtype=np.float32)
X = np.concatenate([text_embeddings, provider_features], axis=1).astype(np.float32)

# =========================================================
# SPLIT
# =========================================================
indices = np.arange(len(X))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.15,
    random_state=SEED,
    shuffle=True
)

train_idx, val_idx = train_test_split(
    train_idx,
    test_size=0.1765,
    random_state=SEED,
    shuffle=True
)

X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
Y_train, Y_val, Y_test = Y[train_idx], Y[val_idx], Y[test_idx]

print(f"Train size: {len(X_train)}")
print(f"Val size  : {len(X_val)}")
print(f"Test size : {len(X_test)}")

# =========================================================
# MODEL
# =========================================================
print("Training OneVsRest Logistic Regression...")
clf = OneVsRestClassifier(
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        random_state=SEED
    )
)
clf.fit(X_train, Y_train)

# =========================================================
# EVALUATION HELPER
# =========================================================
def evaluate_split(name, X_split, Y_split, threshold=0.5):
    try:
        y_prob = clf.predict_proba(X_split)
    except Exception:
        y_prob = clf.decision_function(X_split)
        y_prob = 1.0 / (1.0 + np.exp(-y_prob))

    y_pred = (y_prob >= threshold).astype(int)

    results = {
        "micro_f1": f1_score(Y_split, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(Y_split, y_pred, average="macro", zero_division=0),
        "sample_f1": f1_score(Y_split, y_pred, average="samples", zero_division=0),
        "subset_accuracy": accuracy_score(Y_split, y_pred)
    }

    print(f"\n===== {name} RESULTS =====")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    return results, y_pred

val_metrics, _ = evaluate_split("VAL", X_val, Y_val)
test_metrics, test_pred = evaluate_split("TEST", X_test, Y_test)

report = classification_report(
    Y_test,
    test_pred,
    target_names=mlb.classes_,
    zero_division=0,
    output_dict=True
)

# =========================================================
# SAVE RAW EVALUATION DATA 
# =========================================================
try:
    y_prob = clf.predict_proba(X_test)
except Exception:
    y_prob = clf.decision_function(X_test)
    y_prob = 1.0 / (1.0 + np.exp(-y_prob))

test_candidate_ids = np.array([data[i]["candidate_id"] for i in test_idx])
test_providers = np.array([data[i]["provider"] for i in test_idx])

np.savez(
    RAW_EVAL_FILE,
    y_true=Y_test.astype(int),
    y_pred=test_pred.astype(int),
    y_prob=y_prob.astype(float),
    candidate_id=test_candidate_ids,
    provider=test_providers,
    classes=np.array(mlb.classes_),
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
    "classes": mlb.classes_.tolist(),
    "val_metrics": val_metrics,
    "test_metrics": test_metrics,
    "classification_report": report,
    "model_type": "SBERT + OneVsRest LogisticRegression"
}

save_json(results, RESULTS_FILE)

print(f"\nModel saved to   : {MODEL_FILE}")
print(f"Results saved to : {RESULTS_FILE}")
print(f"Labels saved to  : {LABEL_MAP_FILE}")