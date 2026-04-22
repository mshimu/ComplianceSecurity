#################################################################################
# CK-HGT Model Training
#################################################################################

import os
import json
import random
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HGTConv

# =========================================================
# PATHS
# =========================================================
GRAPH_PATH = "Database/CyberSecurity/processed/ckhgt_graph.pt"
MODEL_DIR = "Database/CyberSecurity/model"
MODEL_PATH = os.path.join(MODEL_DIR, "ckhgt_link_prediction.pt")
RESULTS_PATH = os.path.join(MODEL_DIR, "ckhgt_link_prediction_results.json")

os.makedirs(MODEL_DIR, exist_ok=True)

# =========================================================
# REPRODUCIBILITY
# =========================================================
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =========================================================
# LOAD GRAPH
# =========================================================
print("Loading graph...")
data = torch.load(GRAPH_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = data.to(device)

TARGET_EDGE = ("cis_control", "mapped_to", "aws_rule")

# =========================================================
# EDGE SPLITS FROM GRAPH
# =========================================================
print("Preparing edge splits...")

edge_index = data[TARGET_EDGE].edge_index
edge_weight = data[TARGET_EDGE].edge_weight if "edge_weight" in data[TARGET_EDGE] else None

src_all = edge_index[0].tolist()
dst_all = edge_index[1].tolist()

train_idx = data[TARGET_EDGE].train_edge_idx.tolist()
val_idx = data[TARGET_EDGE].val_edge_idx.tolist()
test_idx = data[TARGET_EDGE].test_edge_idx.tolist()

train_edges = [(src_all[i], dst_all[i]) for i in train_idx]
val_edges = [(src_all[i], dst_all[i]) for i in val_idx]
test_edges = [(src_all[i], dst_all[i]) for i in test_idx]

print(f"Train positive edges: {len(train_edges)}")
print(f"Val positive edges: {len(val_edges)}")
print(f"Test positive edges: {len(test_edges)}")

num_cis = data["cis_control"].num_nodes
num_aws = data["aws_rule"].num_nodes

# Full positive set for negative sampling safety
positive_set = set((s, d) for s, d in zip(src_all, dst_all))

# =========================================================
# STRICT OPTION
# Remove direct cis_control <-> risk edges to avoid trivial
# shortcuts if desired.
# =========================================================
REMOVE_DIRECT_CIS_RISK = False

def build_edge_dict(data, remove_direct_cis_risk=False):
    edge_index_dict = {}

    for edge_type in data.edge_types:
        if remove_direct_cis_risk:
            if edge_type == ("cis_control", "causes", "risk"):
                continue
            if edge_type == ("risk", "rev_causes_cis", "cis_control"):
                continue

        # use ONLY train mapped_to edges for message passing
        if edge_type == TARGET_EDGE:
            train_src = [src_all[i] for i in train_idx]
            train_dst = [dst_all[i] for i in train_idx]
            edge_index_dict[edge_type] = torch.tensor(
                [train_src, train_dst],
                dtype=torch.long,
                device=device
            )
            continue

        # use ONLY reverse train mapped_to edges for message passing
        if edge_type == ("aws_rule", "rev_mapped_to", "cis_control"):
            train_src = [src_all[i] for i in train_idx]
            train_dst = [dst_all[i] for i in train_idx]
            edge_index_dict[edge_type] = torch.tensor(
                [train_dst, train_src],
                dtype=torch.long,
                device=device
            )
            continue

        edge_index_dict[edge_type] = data[edge_type].edge_index

    return edge_index_dict

edge_index_dict = build_edge_dict(data, remove_direct_cis_risk=REMOVE_DIRECT_CIS_RISK)

print("Edges used for message passing:")
for et, ei in edge_index_dict.items():
    print(f"  {et}: {ei.shape[1]}")

# =========================================================
# NEGATIVE SAMPLING
# =========================================================
def sample_negative_edges(pos_edges, num_aws, positive_set, num_neg_per_pos=1):
    neg_edges = []

    for s, _ in pos_edges:
        added = 0
        tries = 0
        while added < num_neg_per_pos and tries < 1000:
            d_neg = random.randint(0, num_aws - 1)
            if (s, d_neg) not in positive_set:
                neg_edges.append((s, d_neg))
                added += 1
            tries += 1

    return neg_edges

# =========================================================
# MODEL
# =========================================================
class CKHGTLinkPredictor(nn.Module):
    def __init__(self, data, hidden_dim=256, num_heads=4, num_layers=3, dropout=0.2):
        super().__init__()

        self.lin_dict = nn.ModuleDict()
        for node_type in data.node_types:
            in_dim = data[node_type].x.shape[1]
            self.lin_dict[node_type] = nn.Linear(in_dim, hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                HGTConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    metadata=data.metadata(),
                    heads=num_heads
                )
            )

        self.dropout = nn.Dropout(dropout)

        # Pair scorer
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def encode(self, x_dict, edge_index_dict):
        x_dict = {
            node_type: self.lin_dict[node_type](x).relu()
            for node_type, x in x_dict.items()
        }

        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {
                node_type: self.dropout(x)
                for node_type, x in x_dict.items()
            }

        return x_dict

    def decode(self, cis_emb, aws_emb, edge_pairs):
        """
        edge_pairs: list[(cis_idx, aws_idx)]
        """
        src_idx = torch.tensor([s for s, _ in edge_pairs], dtype=torch.long, device=cis_emb.device)
        dst_idx = torch.tensor([d for _, d in edge_pairs], dtype=torch.long, device=aws_emb.device)

        z_src = cis_emb[src_idx]
        z_dst = aws_emb[dst_idx]

        z = torch.cat([z_src, z_dst], dim=1)
        scores = self.scorer(z).squeeze(-1)
        return scores

    def forward(self, x_dict, edge_index_dict):
        return self.encode(x_dict, edge_index_dict)

# =========================================================
# INITIALIZE MODEL
# =========================================================
model = CKHGTLinkPredictor(
    data=data,
    hidden_dim=256,
    num_heads=4,
    num_layers=3,
    dropout=0.2
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)

# =========================================================
# TRAINING
# =========================================================
def train_one_epoch():
    model.train()
    optimizer.zero_grad()

    z_dict = model(data.x_dict, edge_index_dict)
    cis_emb = z_dict["cis_control"]
    aws_emb = z_dict["aws_rule"]

    pos_edges = train_edges
    neg_edges = sample_negative_edges(
        pos_edges,
        num_aws=num_aws,
        positive_set=positive_set,
        num_neg_per_pos=5
    )

    pos_scores = model.decode(cis_emb, aws_emb, pos_edges)
    neg_scores = model.decode(cis_emb, aws_emb, neg_edges)

    # positive edge weights from graph
    pos_weight_values = []
    for idx in train_idx:
        if edge_weight is not None:
            pos_weight_values.append(float(edge_weight[idx]))
        else:
            pos_weight_values.append(1.0)

    pos_weight_tensor = torch.tensor(pos_weight_values, dtype=torch.float, device=device)

    pos_loss = F.binary_cross_entropy_with_logits(
        pos_scores,
        torch.ones(len(pos_scores), device=device),
        weight=pos_weight_tensor
    )

    neg_loss = F.binary_cross_entropy_with_logits(
        neg_scores,
        torch.zeros(len(neg_scores), device=device)
    )

    loss = pos_loss + neg_loss
    loss.backward()
    optimizer.step()

    return loss.item()

# =========================================================
# RANKING EVALUATION
# =========================================================
def evaluate_ranking(split_edges, split_name="val", k_values=(1, 3, 5), num_eval_neg=100):
    model.eval()

    gt_by_cis = {}
    for s, d in split_edges:
        gt_by_cis.setdefault(s, set()).add(d)

    if len(gt_by_cis) == 0:
        return {
            "MRR": 0.0,
            "Hits@1": 0.0,
            "Hits@3": 0.0,
            "Hits@5": 0.0,
            "Precision@1": 0.0,
            "Precision@3": 0.0,
            "Precision@5": 0.0,
            "Recall@1": 0.0,
            "Recall@3": 0.0,
            "Recall@5": 0.0,
        }

    with torch.no_grad():
        z_dict = model(data.x_dict, edge_index_dict)
        cis_emb = z_dict["cis_control"]
        aws_emb = z_dict["aws_rule"]

        mrr_list = []
        hits = {k: [] for k in k_values}
        precision = {k: [] for k in k_values}
        recall = {k: [] for k in k_values}

        for cis_idx, true_rules in gt_by_cis.items():
            candidate_rules = set(true_rules)

            tries = 0
            while len(candidate_rules) < len(true_rules) + num_eval_neg and tries < 5000:
                neg_rule = random.randint(0, num_aws - 1)
                if (cis_idx, neg_rule) not in positive_set:
                    candidate_rules.add(neg_rule)
                tries += 1

            candidate_rules = list(candidate_rules)

            cis_vec = cis_emb[cis_idx].unsqueeze(0).repeat(len(candidate_rules), 1)
            cand_emb = aws_emb[candidate_rules]
            pair_z = torch.cat([cis_vec, cand_emb], dim=1)
            scores = model.scorer(pair_z).squeeze(-1)

            ranked_local = torch.argsort(scores, descending=True).tolist()
            ranked = [candidate_rules[i] for i in ranked_local]

            rr = 0.0
            for rank, aws_idx in enumerate(ranked, start=1):
                if aws_idx in true_rules:
                    rr = 1.0 / rank
                    break
            mrr_list.append(rr)

            for k in k_values:
                topk = ranked[:k]
                correct = len(set(topk) & true_rules)

                hits[k].append(1.0 if correct > 0 else 0.0)
                precision[k].append(correct / k)
                recall[k].append(correct / len(true_rules))

        results = {
            "MRR": float(sum(mrr_list) / len(mrr_list))
        }

        for k in k_values:
            results[f"Hits@{k}"] = float(sum(hits[k]) / len(hits[k]))
            results[f"Precision@{k}"] = float(sum(precision[k]) / len(precision[k]))
            results[f"Recall@{k}"] = float(sum(recall[k]) / len(recall[k]))

    print(f"\n{split_name.upper()} ranking results:")
    for key, value in results.items():
        print(f"  {key}: {value:.4f}")

    return results

# =========================================================
# TRAIN LOOP
# =========================================================
epochs = 300
best_val_mrr = -1.0
best_state = None
best_val_results = None

print("Starting link prediction training...")

for epoch in range(1, epochs + 1):
    loss = train_one_epoch()

    if epoch % 5 == 0 or epoch == 1:
        val_results = evaluate_ranking(val_edges, split_name="val")
        val_mrr = val_results["MRR"]

        if val_mrr > best_val_mrr:
            best_val_mrr = val_mrr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_results = val_results

        print(f"\nEpoch {epoch:03d} | Loss {loss:.4f} | Val MRR {val_mrr:.4f}")

# If best checkpoint never updated inside loop
if best_state is None:
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_results = evaluate_ranking(val_edges, split_name="val")

model.load_state_dict(best_state)

# =========================================================
# FINAL TEST
# =========================================================
test_results = evaluate_ranking(test_edges, split_name="test")

# =========================================================
# SAVE MODEL + RESULTS
# =========================================================
torch.save({
    "model_state_dict": model.state_dict(),
    "config": {
        "task": "link_prediction",
        "target_edge": TARGET_EDGE,
        "remove_direct_cis_risk": REMOVE_DIRECT_CIS_RISK,
        "hidden_dim": 256,
        "num_heads": 4,
        "num_layers": 3,
        "dropout": 0.2,
        "seed": SEED
    }
}, MODEL_PATH)

results = {
    "best_val_results": best_val_results,
    "test_results": test_results,
    "train_positive_edges": len(train_edges),
    "val_positive_edges": len(val_edges),
    "test_positive_edges": len(test_edges),
    "train_edge_indices": len(train_idx),
    "val_edge_indices": len(val_idx),
    "test_edge_indices": len(test_idx)
}

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"\nModel saved to: {MODEL_PATH}")
print(f"Results saved to: {RESULTS_PATH}")