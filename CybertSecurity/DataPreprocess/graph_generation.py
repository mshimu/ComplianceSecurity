################################################################################
# Graph Generation
################################################################################

import json
import torch
import random
from torch_geometric.data import HeteroData

#############################################
# Load preprocessed datasets
#############################################
BASE = "Database/CyberSecurity/processed"
print("Loading processed files...")

cis_data = json.load(open(f"{BASE}/cis_data.json"))
aws_rules = json.load(open(f"{BASE}/aws_rules_full.json"))
mappings = json.load(open(f"{BASE}/cis_aws_mapping.json"))
cis_causal_edges = json.load(open(f"{BASE}/cis_causal_edges.json"))
aws_rule_causal_edges = json.load(open(f"{BASE}/aws_rule_causal_edges.json"))
embeddings = json.load(open(f"{BASE}/embeddings.json"))
OUTPUT_GRAPH_PATH = f"{BASE}/ckhgt_graph.pt"

# =============================================
# HELPERS
# =============================================
def to_float_tensor(vectors):
    return torch.tensor(vectors, dtype=torch.float)


def deduplicate_edges(src, dst, weights=None):
    if weights is None:
        seen = set()
        new_src, new_dst = [], []
        for s, d in zip(src, dst):
            if (s, d) not in seen:
                seen.add((s, d))
                new_src.append(s)
                new_dst.append(d)
        return new_src, new_dst, None

    best = {}
    for s, d, w in zip(src, dst, weights):
        key = (s, d)
        w = float(w)
        if key not in best or w > best[key]:
            best[key] = w

    new_src, new_dst, new_w = [], [], []
    for (s, d), w in best.items():
        new_src.append(s)
        new_dst.append(d)
        new_w.append(w)

    return new_src, new_dst, new_w


def safe_embedding_lookup(store, key, dim=768):
    vec = store.get(key)
    if vec is None:
        return [0.0] * dim
    return vec

def create_edge_split(num_edges, seed=42, train_ratio=0.7, val_ratio=0.15):
    indices = list(range(num_edges))
    random.seed(seed)
    random.shuffle(indices)

    n_train = int(num_edges * train_ratio)
    n_val = int(num_edges * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return (
        torch.tensor(train_idx, dtype=torch.long),
        torch.tensor(val_idx, dtype=torch.long),
        torch.tensor(test_idx, dtype=torch.long),
    )

# =============================================
# BUILD NODE INDEXES
# =============================================
print("Building node dictionaries...")

cis_to_idx = {}
aws_to_idx = {}
risk_to_idx = {}

# CIS nodes
for c in cis_data:
    cid = str(c["cis_id"]).strip()
    if cid not in cis_to_idx:
        cis_to_idx[cid] = len(cis_to_idx)

# AWS rule nodes
for r in aws_rules:
    rid = str(r["rule_name"]).strip()
    if rid not in aws_to_idx:
        aws_to_idx[rid] = len(aws_to_idx)

# Risk nodes from BOTH causal sources
all_risks = set()
for e in cis_causal_edges:
    all_risks.add(str(e["effect"]).strip())
for e in aws_rule_causal_edges:
    all_risks.add(str(e["effect"]).strip())

for risk in sorted(all_risks):
    risk_to_idx[risk] = len(risk_to_idx)


# =============================================
# BUILD NODE FEATURES FROM embeddings.json
# =============================================
print("Building node features...")

cis_vectors = []
for cid, _ in sorted(cis_to_idx.items(), key=lambda x: x[1]):
    cis_vectors.append(
        safe_embedding_lookup(embeddings.get("cis_control", {}), cid)
    )

aws_vectors = []
for rid, _ in sorted(aws_to_idx.items(), key=lambda x: x[1]):
    aws_vectors.append(
        safe_embedding_lookup(embeddings.get("aws_rule", {}), rid)
    )

risk_vectors = []
for risk, _ in sorted(risk_to_idx.items(), key=lambda x: x[1]):
    risk_vectors.append(
        safe_embedding_lookup(embeddings.get("risk", {}), risk)
    )

cis_features = to_float_tensor(cis_vectors)
aws_features = to_float_tensor(aws_vectors)
risk_features = to_float_tensor(risk_vectors)


# =============================================
# INITIALIZE GRAPH
# =============================================
print("Creating HeteroData graph...")

data = HeteroData()

data["cis_control"].x = cis_features
data["aws_rule"].x = aws_features
data["risk"].x = risk_features

# Save dictionaries for debugging / later use
data.cis_to_idx = cis_to_idx
data.aws_to_idx = aws_to_idx
data.risk_to_idx = risk_to_idx


# =============================================
# EDGE 1: cis_control -> aws_rule
# from cis_aws_mapping.json
# =============================================
"""
print("Adding cis_control -> aws_rule edges...")

src, dst, weights = [], [], []

for m in mappings:
    cis_id = str(m.get("cis_id", "")).strip()
    aws_rule = str(m.get("aws_rule", "")).strip()
    score = float(m.get("score", 1.0))

    if cis_id in cis_to_idx and aws_rule in aws_to_idx:
        src.append(cis_to_idx[cis_id])
        dst.append(aws_to_idx[aws_rule])
        weights.append(score)

src, dst, weights = deduplicate_edges(src, dst, weights)

if src:
    data["cis_control", "mapped_to", "aws_rule"].edge_index = torch.tensor(
        [src, dst], dtype=torch.long
    )
    data["cis_control", "mapped_to", "aws_rule"].edge_weight = torch.tensor(
        weights, dtype=torch.float
    )
"""

# =============================================
# EDGE 2: cis_control -> risk
# from cis_causal_edges.json
# =============================================
print("Adding cis_control -> risk edges...")

src, dst = [], []

for e in cis_causal_edges:
    cause = str(e.get("cause", "")).strip()
    effect = str(e.get("effect", "")).strip()

    if cause in cis_to_idx and effect in risk_to_idx:
        src.append(cis_to_idx[cause])
        dst.append(risk_to_idx[effect])

src, dst, _ = deduplicate_edges(src, dst)

if src:
    data["cis_control", "causes", "risk"].edge_index = torch.tensor(
        [src, dst], dtype=torch.long
    )


# =============================================
# EDGE 3: aws_rule -> risk
# from aws_rule_causal_edges.json
# =============================================
print("Adding aws_rule -> risk edges...")

src, dst = [], []

for e in aws_rule_causal_edges:
    cause = str(e.get("cause", "")).strip()
    effect = str(e.get("effect", "")).strip()

    if cause in aws_to_idx and effect in risk_to_idx:
        src.append(aws_to_idx[cause])
        dst.append(risk_to_idx[effect])

src, dst, _ = deduplicate_edges(src, dst)

if src:
    data["aws_rule", "causes", "risk"].edge_index = torch.tensor(
        [src, dst], dtype=torch.long
    )

# =============================================
# REVERSE EDGES
# =============================================
print("Adding reverse edges.")

if ("cis_control", "mapped_to", "aws_rule") in data.edge_types:
    rev_edge_index = data["cis_control", "mapped_to", "aws_rule"].edge_index.flip(0)
    data["aws_rule", "rev_mapped_to", "cis_control"].edge_index = rev_edge_index

    if "edge_weight" in data["cis_control", "mapped_to", "aws_rule"]:
        data["aws_rule", "rev_mapped_to", "cis_control"].edge_weight = \
            data["cis_control", "mapped_to", "aws_rule"].edge_weight.clone()

if ("cis_control", "causes", "risk") in data.edge_types:
    rev_edge_index = data["cis_control", "causes", "risk"].edge_index.flip(0)
    data["risk", "rev_causes_cis", "cis_control"].edge_index = rev_edge_index

if ("aws_rule", "causes", "risk") in data.edge_types:
    rev_edge_index = data["aws_rule", "causes", "risk"].edge_index.flip(0)
    data["risk", "rev_causes_aws", "aws_rule"].edge_index = rev_edge_index

# =============================================
# EDGE SPLITS FOR LINK PREDICTION
# =============================================
print("Creating edge train/val/test splits.")

if ("cis_control", "mapped_to", "aws_rule") in data.edge_types:
    num_edges = data["cis_control", "mapped_to", "aws_rule"].edge_index.shape[1]
    train_idx, val_idx, test_idx = create_edge_split(num_edges, seed=42)

    data["cis_control", "mapped_to", "aws_rule"].train_edge_idx = train_idx
    data["cis_control", "mapped_to", "aws_rule"].val_edge_idx = val_idx
    data["cis_control", "mapped_to", "aws_rule"].test_edge_idx = test_idx

# =============================================
# SAVE
# =============================================
torch.save(data, OUTPUT_GRAPH_PATH)

print("\nHeterogeneous graph generation completed.")
#print(data)

print("\nNode counts:")
print(f"  cis_control: {data['cis_control'].num_nodes}")
print(f"  aws_rule   : {data['aws_rule'].num_nodes}")
print(f"  risk       : {data['risk'].num_nodes}")

print("\nEdge counts:")
for edge_type in data.edge_types:
    print(f"  {edge_type}: {data[edge_type].edge_index.shape[1]}")

print(f"\nSaved graph to: {OUTPUT_GRAPH_PATH}")