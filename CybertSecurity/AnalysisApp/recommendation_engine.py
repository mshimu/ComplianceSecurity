def get_cross_cloud_recommendations(resources, cis_id, top_k_overall=10, top_k_provider=5):
    cis_id = str(cis_id).strip()

    ranking = resources["ranking_by_cis"].get(cis_id)
    if not ranking:
        return {
            "cis_id": cis_id,
            "top_overall": [],
            "top_aws": [],
            "top_azure": []
        }

    top_overall = ranking.get("top_overall", [])[:top_k_overall]
    top_aws = ranking.get("top_aws", [])[:top_k_provider]
    top_azure = ranking.get("top_azure", [])[:top_k_provider]

    return {
        "cis_id": cis_id,
        "top_overall": top_overall,
        "top_aws": top_aws,
        "top_azure": top_azure
    }


def get_top_candidate_summary(recommendations):
    top_overall = recommendations.get("top_overall", [])
    top_aws = recommendations.get("top_aws", [])
    top_azure = recommendations.get("top_azure", [])

    return {
        "top_overall": top_overall[0] if top_overall else None,
        "top_aws": top_aws[0] if top_aws else None,
        "top_azure": top_azure[0] if top_azure else None
    }