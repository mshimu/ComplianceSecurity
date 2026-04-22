import os

# =========================================================
# PATHS
# =========================================================
BASE_PROCESSED = "Database/CyberSecurity/processed"
GRAPH_PATH = os.path.join(BASE_PROCESSED, "ckhgt_graph.pt")
CIS_DATA_PATH = os.path.join(BASE_PROCESSED, "cis_data.json")
AWS_RULES_PATH = os.path.join(BASE_PROCESSED, "aws_rules_full.json")
DIAGNOSTICS_PATH = os.path.join(BASE_PROCESSED, "graph_diagnostics_report.json")

MODEL_DIR = "Database/CyberSecurity/model"
MODEL_PATH = os.path.join(MODEL_DIR, "ckhgt_link_prediction.pt")

TARGET_EDGE = ("cis_control", "mapped_to", "aws_rule")

# =========================================================
# RISK SEVERITY
# =========================================================
RISK_SEVERITY = {
    "UnauthorizedAccess": 5.0,
    "DataExposure": 5.0,
    "EncryptionRisk": 4.5,
    "NetworkExposure": 4.0,
    "IdentityRisk": 4.0,
    "SystemIntegrityRisk": 4.0,
    "SecurityMisconfiguration": 3.5,
    "AuditFailure": 3.0,
    "AssetVisibilityRisk": 2.5,
}

DEFAULT_RISK_SEVERITY = 2.0