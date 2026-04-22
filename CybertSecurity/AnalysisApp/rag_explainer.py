import json
import requests
from typing import Dict, Any, List

MODEL_NAME = "llama3:8b"
OLLAMA_URL = "http://localhost:11434/api/generate"


def build_rag_evidence(context: Dict[str, Any], recommendations: List[Dict[str, Any]]):
    return {
        "cis_id": context.get("cis_id"),
        "cis_title": context.get("cis_title"),
        "cis_description": context.get("cis_description"),
        "cis_risks": context.get("cis_risks", []),
        "covered_risks": context.get("covered_risks", []),
        "azure_covered_risks": context.get("azure_covered_risks", []),
        "missing_risks": context.get("missing_risks", []),
        "support_quality": context.get("support_quality"),
        "confidence_score": context.get("confidence_score"),
        "recommendations": [
            {
                "candidate_id": r.get("candidate_id"),
                "provider": r.get("provider"),
                "mlp_score": r.get("mlp_score"),
                "risk_labels": r.get("risk_labels", []),
                "reduced_risks": r.get("reduced_risks", []),
                "gap_reduction_score": r.get("gap_reduction_score", 0.0),
            }
            for r in recommendations[:5]
        ]
    }


def build_prompt(evidence: Dict[str, Any]):
    return f"""
You are writing a short dashboard explanation for a cloud compliance analysis tool.

Use only the evidence provided below.
Do not add generic security advice.
Do not invent missing facts.
Keep the language direct and readable.

Evidence:
CIS ID: {evidence['cis_id']}
CIS Title: {evidence['cis_title']}
CIS Description: {evidence['cis_description']}
CIS Risks: {json.dumps(evidence['cis_risks'])}
Covered Risks (AWS): {json.dumps(evidence['covered_risks'])}
Covered Risks (Azure): {json.dumps(evidence['azure_covered_risks'])}
Missing Risks: {json.dumps(evidence['missing_risks'])}
Support Quality: {evidence['support_quality']}
Confidence Score: {evidence['confidence_score']}
Top Recommendations: {json.dumps(evidence['recommendations'], indent=2)}

Task:
Write:
1. one short paragraph summarizing the control status,
2. then 3 bullet points explaining the top recommendations.

Rules:
- Mention provider (AWS or Azure) when relevant.
- Mention only the reduced risks actually listed.
- Keep each bullet to one sentence.
- No heading.
- No introduction phrase like "Here is the explanation".
- Final answer only.
""".strip()


def generate_explanation(context: Dict[str, Any], recommendations: List[Dict[str, Any]]) -> str:
    evidence = build_rag_evidence(context, recommendations)
    prompt = build_prompt(evidence)

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=180)
    response.raise_for_status()

    result = response.json()
    return result.get("response", "").strip()