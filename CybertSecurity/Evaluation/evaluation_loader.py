import json
import torch
from torch import nn
from torch_geometric.nn import HGTConv
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from AnalysisApp.config import *


class CKHGTLinkPredictor(nn.Module):
    def __init__(self, data_obj, hidden_dim=256, num_heads=4, num_layers=3, dropout=0.2):
        super().__init__()

        self.lin_dict = nn.ModuleDict()
        for node_type in data_obj.node_types:
            in_dim = data_obj[node_type].x.shape[1]
            self.lin_dict[node_type] = nn.Linear(in_dim, hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                HGTConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    metadata=data_obj.metadata(),
                    heads=num_heads
                )
            )

        self.dropout = nn.Dropout(dropout)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def encode(self, x_dict, edge_index_dict_):
        x_dict = {
            node_type: self.lin_dict[node_type](x).relu()
            for node_type, x in x_dict.items()
        }

        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict_)
            x_dict = {
                node_type: self.dropout(x)
                for node_type, x in x_dict.items()
            }

        return x_dict

    def forward(self, x_dict, edge_index_dict_):
        return self.encode(x_dict, edge_index_dict_)


def load_resources():
    data = torch.load(GRAPH_PATH, map_location="cpu")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    with open(CIS_DATA_PATH, "r") as f:
        cis_data = json.load(f)

    with open(AWS_RULES_PATH, "r") as f:
        aws_rules = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)

    cis_to_idx = data.cis_to_idx
    aws_to_idx = data.aws_to_idx
    risk_to_idx = data.risk_to_idx

    idx_to_cis = {v: k for k, v in cis_to_idx.items()}
    idx_to_aws = {v: k for k, v in aws_to_idx.items()}
    idx_to_risk = {v: k for k, v in risk_to_idx.items()}

    config = checkpoint["config"]

    model = CKHGTLinkPredictor(
        data_obj=data,
        hidden_dim=config.get("hidden_dim", 256),
        num_heads=config.get("num_heads", 4),
        num_layers=config.get("num_layers", 3),
        dropout=config.get("dropout", 0.2)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return {
        "data": data,
        "model": model,
        "device": device,
        "cis_to_idx": cis_to_idx,
        "aws_to_idx": aws_to_idx,
        "risk_to_idx": risk_to_idx,
        "idx_to_cis": idx_to_cis,
        "idx_to_aws": idx_to_aws,
        "idx_to_risk": idx_to_risk,
        "cis_meta": {c["cis_id"]: c for c in cis_data},
        "aws_meta": {r["rule_name"]: r for r in aws_rules},
    }


def compute_embeddings(resources):
    model = resources["model"]
    data = resources["data"]

    with torch.no_grad():
        return model(data.x_dict, data.edge_index_dict)
    

def load_basic_resources():
    data = torch.load(GRAPH_PATH, map_location="cpu")

    with open(CIS_DATA_PATH, "r", encoding="utf-8") as f:
        cis_data = json.load(f)

    with open(AWS_RULES_PATH, "r", encoding="utf-8") as f:
        aws_rules = json.load(f)

    cis_to_idx = data.cis_to_idx
    aws_to_idx = data.aws_to_idx
    risk_to_idx = data.risk_to_idx

    idx_to_cis = {v: k for k, v in cis_to_idx.items()}
    idx_to_aws = {v: k for k, v in aws_to_idx.items()}
    idx_to_risk = {v: k for k, v in risk_to_idx.items()}

    return {
        "data": data,
        "cis_to_idx": cis_to_idx,
        "aws_to_idx": aws_to_idx,
        "risk_to_idx": risk_to_idx,
        "idx_to_cis": idx_to_cis,
        "idx_to_aws": idx_to_aws,
        "idx_to_risk": idx_to_risk,
        "cis_meta": {c["cis_id"]: c for c in cis_data},
        "aws_meta": {r["rule_name"]: r for r in aws_rules},
    }

