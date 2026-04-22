###############################################################################
# HGT Experiment: Old Graph quality evaluation
###############################################################################

import os
import json
import csv
from typing import Dict, Any

BASE_PROCESSED = "Database/CyberSecurity/processed"
DEFAULT_REPORT_PATH = os.path.join(BASE_PROCESSED, "graph_diagnostics_report.json")
OUTPUT_DIR = os.path.join("Database/CyberSecurity", "evaluation")


def safe_pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 2) if den else 0.0


def summarize(report: Dict[str, Any]) -> Dict[str, Any]:
    graph_summary = report["graph_summary"]
    diag = report["control_diagnostics"]

    total = int(diag["total_controls"])
    reliable = int(diag["quality_counts"].get("RELIABLE", 0))
    partial = int(diag["quality_counts"].get("PARTIAL", 0))
    low = int(diag["quality_counts"].get("LOW", 0))

    summary = {
        "total_controls": total,
        "reliable_count": reliable,
        "partial_count": partial,
        "low_count": low,
        "reliable_pct": safe_pct(reliable, total),
        "partial_pct": safe_pct(partial, total),
        "low_pct": safe_pct(low, total),
        "zero_mapping_count": int(diag["zero_mapping_count"]),
        "zero_mapping_pct": safe_pct(int(diag["zero_mapping_count"]), total),
        "zero_risk_count": int(diag["zero_risk_count"]),
        "zero_risk_pct": safe_pct(int(diag["zero_risk_count"]), total),
        "mapped_but_no_coverage_count": int(diag["mapped_but_no_coverage_count"]),
        "mapped_but_no_coverage_pct": safe_pct(int(diag["mapped_but_no_coverage_count"]), total),
        "mapped_rules_without_risks_count": int(diag["mapped_rules_without_risks_count"]),
        "cis_nodes": int(graph_summary["node_counts"]["cis_control"]),
        "aws_nodes": int(graph_summary["node_counts"]["aws_rule"]),
        "risk_nodes": int(graph_summary["node_counts"]["risk"]),
        "cis_aws_edges": int(graph_summary["edge_counts"]["('cis_control', 'mapped_to', 'aws_rule')"]),
        "cis_risk_edges": int(graph_summary["edge_counts"]["('cis_control', 'causes', 'risk')"]),
        "aws_risk_edges": int(graph_summary["edge_counts"]["('aws_rule', 'causes', 'risk')"]),
        "zero_mapping_controls": diag["zero_mapping_controls"],
        "mapped_but_no_coverage_controls": diag["mapped_but_no_coverage_controls"],
        "top_partial_controls": diag.get("top_partial_controls", [])[:10],
        "top_low_controls": diag.get("top_low_controls", [])[:10],
        "top_reliable_controls": diag.get("top_reliable_controls", [])[:10],
    }
    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n===== GRAPH QUALITY SUMMARY =====\n")
    print(json.dumps({
        "total_controls": summary["total_controls"],
        "reliable_count": summary["reliable_count"],
        "partial_count": summary["partial_count"],
        "low_count": summary["low_count"],
        "reliable_pct": summary["reliable_pct"],
        "partial_pct": summary["partial_pct"],
        "low_pct": summary["low_pct"],
        "zero_mapping_count": summary["zero_mapping_count"],
        "zero_mapping_pct": summary["zero_mapping_pct"],
        "zero_risk_count": summary["zero_risk_count"],
        "mapped_but_no_coverage_count": summary["mapped_but_no_coverage_count"],
        "mapped_rules_without_risks_count": summary["mapped_rules_without_risks_count"],
        "cis_nodes": summary["cis_nodes"],
        "aws_nodes": summary["aws_nodes"],
        "risk_nodes": summary["risk_nodes"],
        "cis_aws_edges": summary["cis_aws_edges"],
        "cis_risk_edges": summary["cis_risk_edges"],
        "aws_risk_edges": summary["aws_risk_edges"],
    }, indent=2))

    print("\n===== REMAINING LOW-SUPPORT CONTROLS =====\n")
    print(summary["zero_mapping_controls"])

    print("\n===== MAPPED BUT NO COVERAGE =====\n")
    print(summary["mapped_but_no_coverage_controls"])


def save_outputs(summary: Dict[str, Any], output_dir: str = OUTPUT_DIR) -> None:
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, "eval_graph_quality.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = os.path.join(output_dir, "eval_graph_quality_summary.csv")
    rows = [
        ["metric", "value"],
        ["total_controls", summary["total_controls"]],
        ["reliable_count", summary["reliable_count"]],
        ["partial_count", summary["partial_count"]],
        ["low_count", summary["low_count"]],
        ["reliable_pct", summary["reliable_pct"]],
        ["partial_pct", summary["partial_pct"]],
        ["low_pct", summary["low_pct"]],
        ["zero_mapping_count", summary["zero_mapping_count"]],
        ["zero_mapping_pct", summary["zero_mapping_pct"]],
        ["zero_risk_count", summary["zero_risk_count"]],
        ["mapped_but_no_coverage_count", summary["mapped_but_no_coverage_count"]],
        ["mapped_but_no_coverage_pct", summary["mapped_but_no_coverage_pct"]],
        ["mapped_rules_without_risks_count", summary["mapped_rules_without_risks_count"]],
        ["cis_nodes", summary["cis_nodes"]],
        ["aws_nodes", summary["aws_nodes"]],
        ["risk_nodes", summary["risk_nodes"]],
        ["cis_aws_edges", summary["cis_aws_edges"]],
        ["cis_risk_edges", summary["cis_risk_edges"]],
        ["aws_risk_edges", summary["aws_risk_edges"]],
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"\nSaved JSON to: {json_path}")
    print(f"Saved CSV to: {csv_path}")


def main(report_path: str = DEFAULT_REPORT_PATH) -> None:
    if not os.path.exists(report_path):
        raise FileNotFoundError(
            f"Diagnostics report not found: {report_path}. Run graph_diagnostics.py first."
        )

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    summary = summarize(report)
    print_summary(summary)
    save_outputs(summary)


if __name__ == "__main__":
    main()
