# Main Streamlit application
# Developed by M. Akter

import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_loader import load_app_resources
from support_analysis import build_control_context
from recommendation_engine import get_cross_cloud_recommendations, get_top_candidate_summary
from ui_components import render_selected_control, render_support_banner, render_risk_tags, render_candidate_card
from rag_explainer import generate_explanation
from report_generator import generate_report, simulate_risk_reduction

st.set_page_config(layout="wide")
st.title("Cross-Cloud Compliance Analysis Dashboard")

resources = load_app_resources()

if "context" not in st.session_state:
    st.session_state.context = None

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

tab1, tab2, tab3 = st.tabs(["Analysis", "Model Results", "Legacy HGT Notes"])


# =========================================================
# TAB 1: ANALYSIS
# =========================================================
with tab1:
    cis_options = sorted(resources["cis_meta"].keys())
    cis_id = st.selectbox("Select CIS ID", cis_options)

    if st.button("Run Analysis"):
        try:
            # support / gap context from current support_analysis.py
            context = build_control_context(resources, cis_id)

            # ranked outputs from new ranking pipeline
            recommendations = get_cross_cloud_recommendations(resources, cis_id)

            st.session_state.context = context
            st.session_state.recommendations = recommendations

        except Exception as e:
            st.error(f"Error: {e}")

    context = st.session_state.get("context")
    recommendations = st.session_state.get("recommendations")

    if context is not None and recommendations is not None:
        render_selected_control(context)
        render_support_banner(context)

        # ===============================
        # CONTROL SUMMARY PANEL
        # ===============================
        with st.container():
            st.subheader("Control Summary")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Support Quality", context.get("support_quality", "N/A"))
            c2.metric("Confidence Score", f"{context.get('confidence_score', 0.0):.2f}")
            c3.metric("Support Score", f"{context.get('support_score', 0.0):.4f}")
            c4.metric("AWS Mapped Rules", context.get("mapped_rule_count", 0))

            c5, c6, c7 = st.columns(3)
            c5.metric("Azure Policies", context.get("azure_policy_count", 0))
            c6.metric("Covered Risks", context.get("covered_risk_count", 0))
            c7.metric("Missing Risks", context.get("missing_risk_count", 0))

        st.markdown("---")

        # -------------------------------------------------
        # RISK BREAKDOWN
        # -------------------------------------------------
        st.subheader("🛡️ Risk Breakdown")
        col1, col2, col3 = st.columns(3)

        with col1:
            render_risk_tags(
                "CIS Risks (Security risks this control should prevent)",
                context.get("cis_risks", []),
                "cis"
            )

        with col2:
            render_risk_tags(
                "Covered Risks (Handled by existing AWS rules)",
                context.get("covered_risks", []),
                "covered"
            )

        with col3:
            render_risk_tags(
                "Missing Risks (Compliance gaps)",
                context.get("missing_risks", []),
                "missing"
            )

        st.markdown("---")

        # ===============================
        # PROVIDER COVERAGE PANEL
        # ===============================
        with st.container():
            st.subheader("☁️ Provider Coverage")

            p1, p2 = st.columns(2)

            with p1:
                render_risk_tags(
                    "AWS Risk Coverage (Risks handled by AWS rules)",
                    context.get("covered_risks", []),
                    "covered"
                )
                st.caption(f"Mapped AWS rules: {context.get('mapped_rule_count', 0)}")

            with p2:
                render_risk_tags(
                    "Azure Risk Coverage (Risks handled by Azure policies)",
                    context.get("azure_covered_risks", []),
                    "azure"
                )
                st.caption(f"Linked Azure policies: {context.get('azure_policy_count', 0)}")

        st.markdown("---")

        # -------------------------------------------------
        # RECOMMENDATIONS / GAP
        # -------------------------------------------------
        if not context.get("missing_risks"):
            st.success("This control is fully covered. No compliance gaps detected.")
            st.info("All required risks are already handled by existing AWS/Azure rules. No additional recommendations are necessary.")
        else:
            # -------------------------------------------------
            # RECOMMENDATION SUMMARY
            # -------------------------------------------------
            with st.container():
                st.subheader("Best Recommendations Overview")
                summary = get_top_candidate_summary(recommendations)

                s1, s2, s3 = st.columns(3)

                with s1:
                    st.markdown("**Best Overall Recommendation (Across AWS & Azure)**")
                    if summary["top_overall"]:
                        st.write(summary["top_overall"]["candidate_id"])
                        st.write(f"Provider: {summary['top_overall']['provider']}")
                        st.write(f"Score: {summary['top_overall']['mlp_score']:.4f}")
                    else:
                        st.info("No overall recommendation.")

                with s2:
                    st.markdown("**Best AWS Rule**")
                    if summary["top_aws"]:
                        st.write(summary["top_aws"]["candidate_id"])
                        st.write(f"Score: {summary['top_aws']['mlp_score']:.4f}")
                    else:
                        st.info("No AWS recommendation.")

                with s3:
                    st.markdown("**Best Azure Policy**")
                    if summary["top_azure"]:
                        st.write(summary["top_azure"]["candidate_id"])
                        st.write(f"Score: {summary['top_azure']['mlp_score']:.4f}")
                    else:
                        st.info("No Azure recommendation.")

            # -------------------------------------------------
            # TOP OVERALL RECOMMENDATIONS
            # -------------------------------------------------
            with st.container():
                st.subheader("⭐ Top Recommendations")
                top_overall = recommendations.get("top_overall", [])

                if not top_overall:
                    st.info("No recommendations found.")
                else:
                    for i, rec in enumerate(top_overall, start=1):
                        render_candidate_card(rec, idx=i)

            st.markdown("---")

            # -------------------------------------------------
            # PROVIDER-SPECIFIC LISTS
            # -------------------------------------------------
            st.subheader("AWS Recommendations")
            aws_recs = recommendations.get("top_aws", [])
            if aws_recs:
                for rec in aws_recs:
                    st.write(
                        f"- {rec['candidate_id']} | "
                        f"score={rec.get('mlp_score', 0.0):.4f} | "
                        f"reduced={rec.get('reduced_risks', [])}"
                    )
            else:
                st.info("No AWS recommendations.")

            st.subheader("Azure Recommendations")
            azure_recs = recommendations.get("top_azure", [])
            if azure_recs:
                for rec in azure_recs:
                    st.write(
                        f"- {rec['candidate_id']} | "
                        f"score={rec.get('mlp_score', 0.0):.4f} | "
                        f"reduced={rec.get('reduced_risks', [])}"
                    )
            else:
                st.info("No Azure recommendations.")

            # -------------------------------------------------
            # RISK REDUCTION SIMULATION
            # -------------------------------------------------
            if top_overall and context.get("missing_risks"):
                st.markdown("---")
                st.subheader("Risk Reduction Simulation")

                option_map = {
                    f"{i+1}. [{rec.get('provider', 'N/A').upper()}] {rec.get('candidate_id', 'Unknown')} | "
                    f"score={rec.get('mlp_score', 0.0):.4f} | "
                    f"gap={rec.get('gap_reduction_score', 0.0):.4f}": rec
                    for i, rec in enumerate(top_overall)
                }

                selected_label = st.selectbox(
                    "Select a recommended candidate",
                    list(option_map.keys())
                )

                selected_rec = option_map[selected_label]
                simulation = simulate_risk_reduction(context, selected_rec)

                sim1, sim2, sim3 = st.columns(3)
                sim1.metric("Missing Risks Before Fix", len(simulation["before_risks"]))
                sim2.metric("Remaining Risks After Applying Candidate", len(simulation["remaining_risks"]))
                sim3.metric("Risk Reduction (%)", f"{simulation['reduction_ratio'] * 100:.1f}%")

                left, middle, right = st.columns(3)

                with left:
                    render_risk_tags("Before Fix", simulation["before_risks"], "missing")

                with middle:
                    render_risk_tags("Fixed by Selected Candidate", simulation["reduced_risks"], "fixed")

                with right:
                    render_risk_tags("Remaining After Fix", simulation["remaining_risks"], "covered")

                if not simulation["reduced_risks"]:
                    st.warning("This candidate does not reduce any currently missing risks.")

            st.markdown("---")

            # -------------------------------------------------
            # RAG EXPLANATION
            # -------------------------------------------------
            if top_overall:
                st.subheader("Model Explanation")

                try:
                    explanation = generate_explanation(context, top_overall)
                    st.write(explanation)
                except Exception as e:
                    st.warning(f"Explanation failed: {e}")

        st.markdown("---")

        # -------------------------------------------------
        # COMPLIANCE REPORT
        # -------------------------------------------------
        st.subheader("📄 Compliance Report")
        st.text(generate_report(context, recommendations))


# =========================================================
# TAB 2: MODEL RESULTS
# =========================================================
with tab2:
    st.subheader("Evaluation Summary")

    final_eval = resources.get("final_eval", {})
    extra_results = resources.get("extra_results", {})

    # Risk model
    risk_model = final_eval.get("risk_model", {})
    risk_logreg = final_eval.get("risk_logreg", {})

    st.markdown("### Risk Prediction")
    if risk_model:
        rm = risk_model.get("test_metrics", {})
        rl = risk_logreg.get("test_metrics", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MLP Micro-F1", f"{rm.get('micro_f1', 0.0):.4f}")
        c2.metric("MLP Macro-F1", f"{rm.get('macro_f1', 0.0):.4f}")
        c3.metric("LogReg Micro-F1", f"{rl.get('micro_f1', 0.0):.4f}")
        c4.metric("LogReg Macro-F1", f"{rl.get('macro_f1', 0.0):.4f}")

    # Candidate model
    st.markdown("### Candidate Usefulness Prediction")
    cand_model = final_eval.get("candidate_model", {})
    cand_logreg = final_eval.get("candidate_logreg", {})

    if cand_model:
        baseline = cand_model.get("baseline_similarity_results", {})
        mlp = cand_model.get("mlp_test_results", {})
        logreg = cand_logreg.get("test_metrics", {})

        c1, c2, c3 = st.columns(3)
        c1.metric("Baseline F1", f"{baseline.get('f1', 0.0):.4f}")
        c2.metric("MLP F1", f"{mlp.get('f1', 0.0):.4f}")
        c3.metric("LogReg F1", f"{logreg.get('f1', 0.0):.4f}")

        d1, d2, d3 = st.columns(3)
        d1.metric("Baseline ROC-AUC", f"{baseline.get('roc_auc', 0.0):.4f}")
        d2.metric("MLP ROC-AUC", f"{mlp.get('roc_auc', 0.0):.4f}")
        d3.metric("LogReg ROC-AUC", f"{logreg.get('roc_auc', 0.0):.4f}")

    # Cross-cloud ranking
    st.markdown("### Cross-Cloud Ranking")
    ranking = final_eval.get("cross_cloud_ranking", {})
    if ranking:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Total Controls", ranking.get("total_controls", 0))
        r2.metric("Controls with AWS", ranking.get("controls_with_aws", 0))
        r3.metric("Controls with Azure", ranking.get("controls_with_azure", 0))
        r4.metric("Controls with Both", ranking.get("controls_with_both", 0))

        r5, r6, r7 = st.columns(3)
        r5.metric("Top-1 AWS", ranking.get("top1_aws_count", 0))
        r6.metric("Top-1 Azure", ranking.get("top1_azure_count", 0))
        r7.metric("Avg Top-1 Score", f"{ranking.get('average_top1_score', 0.0):.4f}")

    # Plots
    st.markdown("### Result Plots")
    plot_dir = "Database/CyberSecurity/output_data/plot"

    plot1 = os.path.join(plot_dir, "candidate_model_f1_comparison.png")
    plot2 = os.path.join(plot_dir, "risk_model_comparison.png")
    plot3 = os.path.join(plot_dir, "candidate_precision_recall_comparison.png")

    if os.path.exists(plot1):
        st.image(plot1, caption="Candidate Usefulness Prediction: F1 Comparison")
    if os.path.exists(plot2):
        st.image(plot2, caption="Risk Prediction Model Comparison")
    if os.path.exists(plot3):
        st.image(plot3, caption="Candidate Model: Precision vs Recall")


# =========================================================
# TAB 3: LEGACY HGT NOTES
# =========================================================
with tab3:
    st.subheader("Exploratory HGT Baseline")

    st.write(
        "A Heterogeneous Graph Transformer (HGT) was initially developed to model "
        "relationships among CIS controls, AWS rules, and risk categories. "
        "Although the formulation was theoretically suitable for multi-hop reasoning, "
        "it did not outperform the semantic baselines under the current data regime."
    )

    st.write(
        "The main causes were sparse graph structure, limited supervision, coarse risk abstraction, "
        "and the dominance of textual semantics in the mapping problem. As a result, HGT was retained "
        "as an exploratory baseline, while the final system was redesigned around SBERT-based supervised models for risk prediction and candidate usefulness estimation."
    )

    st.markdown("### Why HGT Was Not Retained")
    st.write(
        "- The graph contained limited structural diversity relative to the size of the embedding space.\n"
        "- Observed mappings were incomplete and therefore weak as supervision signals.\n"
        "- Most discriminative signal was already captured directly by textual embeddings.\n"
        "- The final supervised models provided better usefulness prediction and cross-cloud ranking."
    )