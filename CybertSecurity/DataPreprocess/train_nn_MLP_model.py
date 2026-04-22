import json
import torch
import torch.nn as nn
import torch.optim as optim
from sentence_transformers import SentenceTransformer

DATA = "Database/CyberSecurity/processed/candidate_pairs.json"

model_sbert = SentenceTransformer("all-mpnet-base-v2")

class ComplianceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768*2 + 1, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def main():
    data = json.load(open(DATA))

    X = []
    y = []

    for d in data:
        cis_text = d["cis_id"]
        aws_text = d["aws_rule"]

        cis_emb = model_sbert.encode(cis_text)
        aws_emb = model_sbert.encode(aws_text)

        sim = float(torch.nn.functional.cosine_similarity(
            torch.tensor(cis_emb),
            torch.tensor(aws_emb),
            dim=0
        ))

        features = list(cis_emb) + list(aws_emb) + [sim]

        X.append(features)
        y.append(1 if sim > 0.4 else 0)   # weak label

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    model = ComplianceModel()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCELoss()

    for epoch in range(20):
        optimizer.zero_grad()
        preds = model(X)
        loss = loss_fn(preds, y)
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), "Database/CyberSecurity/model/compliance_model.pt")

if __name__ == "__main__":
    main()