##############################################################################
# Candidate: SBERT features + MLP
# Binary classification
##############################################################################

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer, util

# =========================================================
# PATHS
# =========================================================
BASE_DIR = "Database/CyberSecurity/processed"
MODEL_DIR = "Database/CyberSecurity/model"
OUTPUT_DIR = "Database/CyberSecurity/output_data"

DATA_FILE = os.path.join(BASE_DIR, "candidate_dataset.json")
MODEL_FILE = os.path.join(MODEL_DIR, "candidate_mlp_model.pt")
RESULTS_FILE = os.path.join(OUTPUT_DIR, "candidate_model_results.json")
RAW_EVAL_FILE = os.path.join(OUTPUT_DIR, "candidate_mlp_eval_raw.npz")

os.makedirs(MODEL_DIR, exist_ok=True)

# =========================================================
# REPRODUCIBILITY
# =========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# SBERT
# =========================================================
print("Loading SBERT model...")
sbert_model = SentenceTransformer("all-mpnet-base-v2")

# =========================================================
# LOAD DATA
# =========================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

print("Loading candidate dataset...")
data = load_json(DATA_FILE)

# optional: skip rows with empty text
data = [
    row for row in data
    if str(row.get("cis_text", "")).strip() and str(row.get("candidate_text", "")).strip()
]

print(f"Total usable rows: {len(data)}")

cis_texts = [row["cis_text"] for row in data]
candidate_texts = [row["candidate_text"] for row in data]
providers = [row["provider"] for row in data]
similarities = [float(row.get("similarity", 0.0)) for row in data]
labels = [int(row["label"]) for row in data]

# =========================================================
# EMBEDDINGS
# =========================================================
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

# provider feature: aws=0, azure=1
provider_features = np.array([[1.0 if p == "azure" else 0.0] for p in providers], dtype=np.float32)
similarity_features = np.array([[s] for s in similarities], dtype=np.float32)

# final feature vector
X = np.concatenate(
    [cis_embeddings, candidate_embeddings, similarity_features, provider_features],
    axis=1
).astype(np.float32)

y = np.array(labels, dtype=np.float32)

# =========================================================
# TRAIN / VAL / TEST SPLIT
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
    test_size=0.1765,  # ~15% of total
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
# DATASET
# =========================================================
class CandidateDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


train_dataset = CandidateDataset(X_train, y_train)
val_dataset = CandidateDataset(X_val, y_val)
test_dataset = CandidateDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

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


input_dim = X.shape[1]
model = CandidateMLP(input_dim=input_dim).to(DEVICE)

# handle imbalance
pos_count = float(np.sum(y_train == 1))
neg_count = float(np.sum(y_train == 0))
pos_weight_value = neg_count / max(pos_count, 1.0)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=DEVICE)
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

# =========================================================
# BASELINE: SIMILARITY ONLY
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
    except:
        results["roc_auc"] = None

    return results


# =========================================================
# EVALUATION
# =========================================================
def evaluate_model(model, dataloader, threshold=0.5):
    model.eval()

    all_labels = []
    all_probs = []
    total_loss = 0.0
    total_count = 0

    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(features)
            loss = criterion(logits, labels)

            probs = torch.sigmoid(logits)

            batch_size = features.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size

            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.vstack(all_labels).reshape(-1)
    y_prob = np.vstack(all_probs).reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)

    results = {
        "loss": total_loss / max(total_count, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob
    }

    try:
        results["roc_auc"] = roc_auc_score(y_true, y_prob)
    except:
        results["roc_auc"] = None

    return results


# =========================================================
# TRAIN LOOP
# =========================================================
EPOCHS = 20
best_val_f1 = -1.0
best_state = None
history = []

print("Training candidate usefulness model...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    train_count = 0

    for features, labels in train_loader:
        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = features.size(0)
        train_loss += loss.item() * batch_size
        train_count += batch_size

    train_loss /= max(train_count, 1)

    val_metrics = evaluate_model(model, val_loader)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1": val_metrics["f1"],
        "val_roc_auc": val_metrics["roc_auc"]
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val F1: {val_metrics['f1']:.4f} | "
        f"Val Precision: {val_metrics['precision']:.4f} | "
        f"Val Recall: {val_metrics['recall']:.4f}"
    )

    if val_metrics["f1"] > best_val_f1:
        best_val_f1 = val_metrics["f1"]
        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

# =========================================================
# LOAD BEST MODEL
# =========================================================
if best_state is not None:
    model.load_state_dict(best_state)

# =========================================================
# TEST EVALUATION
# =========================================================
test_metrics = evaluate_model(model, test_loader)

baseline_results = evaluate_baseline(
    sim_values=[similarities[i] for i in test_idx],
    y_true=y_test,
    threshold=0.5
)

# =========================================================
# SAVE RAW EVALUATION DATA (NEW - IMPORTANT)
# =========================================================
test_cis_ids = np.array([data[i]["cis_id"] for i in test_idx])
test_candidate_ids = np.array([data[i]["candidate_id"] for i in test_idx])
test_providers = np.array([data[i]["provider"] for i in test_idx])

np.savez(
    RAW_EVAL_FILE,
    y_true=test_metrics["y_true"].astype(int),
    y_pred=test_metrics["y_pred"].astype(int),
    y_prob=test_metrics["y_prob"].astype(float),
    cis_id=test_cis_ids,
    candidate_id=test_candidate_ids,
    provider=test_providers,
)

report = classification_report(
    test_metrics["y_true"],
    test_metrics["y_pred"],
    zero_division=0,
    output_dict=True
)

print("\n===== BASELINE (SIMILARITY ONLY) =====")
for k, v in baseline_results.items():
    print(f"{k}: {v}")

print("\n===== MLP TEST RESULTS =====")
print(f"Test Loss      : {test_metrics['loss']:.4f}")
print(f"Accuracy       : {test_metrics['accuracy']:.4f}")
print(f"Precision      : {test_metrics['precision']:.4f}")
print(f"Recall         : {test_metrics['recall']:.4f}")
print(f"F1             : {test_metrics['f1']:.4f}")
print(f"ROC-AUC        : {test_metrics['roc_auc']}")

# =========================================================
# SAVE
# =========================================================
torch.save({
    "model_state_dict": model.state_dict(),
    "input_dim": input_dim,
    "pos_weight": pos_weight_value
}, MODEL_FILE)

results = {
    "train_size": int(len(X_train)),
    "val_size": int(len(X_val)),
    "test_size": int(len(X_test)),
    "positive_train": int(pos_count),
    "negative_train": int(neg_count),
    "pos_weight": float(pos_weight_value),
    "baseline_similarity_results": baseline_results,
    "mlp_test_results": {
        "loss": test_metrics["loss"],
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "roc_auc": test_metrics["roc_auc"]
    },
    "classification_report": report,
    "history": history
}

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"\nModel saved to   : {MODEL_FILE}")
print(f"Results saved to : {RESULTS_FILE}")