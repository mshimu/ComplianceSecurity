################################################################################
# Risk: SBERT + MLP
# Multi-label classification
################################################################################

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer

# =========================================================
# PATHS
# =========================================================
BASE_DIR = "Database/CyberSecurity/processed"
MODEL_DIR = "Database/CyberSecurity/model"
OUTPUT_DIR = "Database/CyberSecurity/output_data"

DATA_FILE = os.path.join(BASE_DIR, "risk_dataset.json")
MODEL_FILE = os.path.join(MODEL_DIR, "risk_mlp_model.pt")
LABEL_MAP_FILE = os.path.join(OUTPUT_DIR, "risk_label_map.json")
RESULTS_FILE = os.path.join(OUTPUT_DIR, "risk_model_results.json")
RAW_EVAL_FILE = os.path.join(OUTPUT_DIR, "risk_mlp_eval_raw.npz")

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
# LOAD EMBEDDING MODEL
# =========================================================
print("Loading SBERT model...")
sbert_model = SentenceTransformer("all-mpnet-base-v2")

# =========================================================
# LOAD DATA
# =========================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

print("Loading risk dataset...")
data = load_json(DATA_FILE)

texts = [row["text"] for row in data]
providers = [row["provider"] for row in data]
risk_labels = [row["risk_labels"] for row in data]

print(f"Total samples: {len(data)}")

# =========================================================
# MULTI-LABEL BINARIZATION
# =========================================================
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(risk_labels)

label_map = {
    "classes": mlb.classes_.tolist()
}

with open(LABEL_MAP_FILE, "w", encoding="utf-8") as f:
    json.dump(label_map, f, indent=2)

print("Risk labels:", mlb.classes_)

# =========================================================
# TEXT EMBEDDINGS
# =========================================================
print("Encoding texts with SBERT...")
text_embeddings = sbert_model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

# provider feature: aws=0, azure=1
provider_features = np.array([[1.0 if p == "azure" else 0.0] for p in providers], dtype=np.float32)

X = np.concatenate([text_embeddings, provider_features], axis=1).astype(np.float32)

# =========================================================
# TRAIN / VAL / TEST SPLIT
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
    test_size=0.1765,  # gives about 15% of total for val
    random_state=SEED,
    shuffle=True
)

X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
Y_train, Y_val, Y_test = Y[train_idx], Y[val_idx], Y[test_idx]

print(f"Train size: {len(X_train)}")
print(f"Val size  : {len(X_val)}")
print(f"Test size : {len(X_test)}")

# =========================================================
# DATASET
# =========================================================
class RiskDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

train_dataset = RiskDataset(X_train, Y_train)
val_dataset = RiskDataset(X_val, Y_val)
test_dataset = RiskDataset(X_test, Y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# =========================================================
# MODEL
# =========================================================
class RiskMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        return self.net(x)

input_dim = X.shape[1]   # 768 + 1
output_dim = Y.shape[1]

model = RiskMLP(input_dim=input_dim, output_dim=output_dim).to(DEVICE)

# =========================================================
# LOSS / OPTIMIZER
# =========================================================
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

# =========================================================
# HELPERS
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

    y_true = np.vstack(all_labels)
    y_prob = np.vstack(all_probs)
    y_pred = (y_prob >= threshold).astype(int)

    avg_loss = total_loss / max(total_count, 1)

    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    sample_f1 = f1_score(y_true, y_pred, average="samples", zero_division=0)
    subset_acc = accuracy_score(y_true, y_pred)

    return {
        "loss": avg_loss,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "sample_f1": sample_f1,
        "subset_accuracy": subset_acc,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob
    }

# =========================================================
# TRAIN LOOP
# =========================================================
EPOCHS = 20
best_val_micro_f1 = -1.0
best_state = None
history = []

print("Training risk model...")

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

    train_loss = train_loss / max(train_count, 1)

    val_metrics = evaluate_model(model, val_loader)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_metrics["loss"],
        "val_micro_f1": val_metrics["micro_f1"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_sample_f1": val_metrics["sample_f1"],
        "val_subset_accuracy": val_metrics["subset_accuracy"]
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Micro-F1: {val_metrics['micro_f1']:.4f} | "
        f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
    )

    if val_metrics["micro_f1"] > best_val_micro_f1:
        best_val_micro_f1 = val_metrics["micro_f1"]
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
# FINAL TEST EVALUATION
# =========================================================
test_metrics = evaluate_model(model, test_loader)

test_candidate_ids = np.array([data[i]["candidate_id"] for i in test_idx])
test_providers = np.array([data[i]["provider"] for i in test_idx])

np.savez(
    RAW_EVAL_FILE,
    y_true=test_metrics["y_true"].astype(int),
    y_pred=test_metrics["y_pred"].astype(int),
    y_prob=test_metrics["y_prob"].astype(float),
    candidate_id=test_candidate_ids,
    provider=test_providers,
    classes=np.array(mlb.classes_),
)

report = classification_report(
    test_metrics["y_true"],
    test_metrics["y_pred"],
    target_names=mlb.classes_,
    zero_division=0,
    output_dict=True
)

print("\n===== TEST RESULTS =====")
print(f"Test Loss         : {test_metrics['loss']:.4f}")
print(f"Test Micro-F1     : {test_metrics['micro_f1']:.4f}")
print(f"Test Macro-F1     : {test_metrics['macro_f1']:.4f}")
print(f"Test Sample-F1    : {test_metrics['sample_f1']:.4f}")
print(f"Test Subset Acc   : {test_metrics['subset_accuracy']:.4f}")

# =========================================================
# SAVE MODEL
# =========================================================
torch.save({
    "model_state_dict": model.state_dict(),
    "input_dim": input_dim,
    "output_dim": output_dim,
    "classes": mlb.classes_.tolist()
}, MODEL_FILE)

results = {
    "train_size": len(X_train),
    "val_size": len(X_val),
    "test_size": len(X_test),
    "classes": mlb.classes_.tolist(),
    "best_val_micro_f1": best_val_micro_f1,
    "test_metrics": {
        "loss": test_metrics["loss"],
        "micro_f1": test_metrics["micro_f1"],
        "macro_f1": test_metrics["macro_f1"],
        "sample_f1": test_metrics["sample_f1"],
        "subset_accuracy": test_metrics["subset_accuracy"]
    },
    "classification_report": report,
    "history": history
}

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"\nModel saved to   : {MODEL_FILE}")
print(f"Label map saved  : {LABEL_MAP_FILE}")
print(f"Results saved to : {RESULTS_FILE}")