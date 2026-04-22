# Generate Reports
#####################################################################

def generate_report(context, recommendations):
    top_overall = recommendations.get("top_overall", [])
    top_aws = recommendations.get("top_aws", [])
    top_azure = recommendations.get("top_azure", [])

    top_overall_id = top_overall[0]["candidate_id"] if top_overall else "None"
    top_overall_provider = top_overall[0]["provider"] if top_overall else "N/A"

    top_aws_id = top_aws[0]["candidate_id"] if top_aws else "None"
    top_azure_id = top_azure[0]["candidate_id"] if top_azure else "None"

    report = f"""
CIS Control: {context.get('cis_id', 'N/A')} - {context.get('cis_title', '')}

Description:
{context.get('cis_description', '')}

Support Quality: {context.get('support_quality', 'N/A')}
Confidence Score: {context.get('confidence_score', 0.0):.2f}
Support Score: {context.get('support_score', 0.0):.4f}

CIS Risks:
{', '.join(context.get('cis_risks', [])) if context.get('cis_risks') else 'None'}

Covered Risks:
{', '.join(context.get('covered_risks', [])) if context.get('covered_risks') else 'None'}

Azure Covered Risks:
{', '.join(context.get('azure_covered_risks', [])) if context.get('azure_covered_risks') else 'None'}

Missing Risks:
{', '.join(context.get('missing_risks', [])) if context.get('missing_risks') else 'None'}

AWS Mapped Rules: {context.get('mapped_rule_count', 0)}
Azure Linked Policies: {context.get('azure_policy_count', 0)}

Top Overall Recommendation:
{top_overall_id} ({top_overall_provider})

Top AWS Recommendation:
{top_aws_id}

Top Azure Recommendation:
{top_azure_id}
"""
    return report.strip()


def simulate_risk_reduction(context, rec):
    missing = set(context.get("missing_risks", []))
    reduced = set(rec.get("reduced_risks", [])) & missing
    remaining = missing - reduced

    return {
        "before_risks": sorted(list(missing)),
        "reduced_risks": sorted(list(reduced)),
        "remaining_risks": sorted(list(remaining)),
        "reduction_ratio": 1 - (len(remaining) / max(1, len(missing)))
    }