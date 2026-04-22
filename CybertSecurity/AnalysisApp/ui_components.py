import streamlit as st


def render_selected_control(context):
    st.subheader("Selected CIS Control")
    st.write(f"**CIS ID:** {context.get('cis_id', 'N/A')}")
    st.write(f"**Title:** {context.get('cis_title', '')}")

    if context.get("cis_description"):
        st.write(f"**Description:** {context.get('cis_description')}")

    if context.get("cis_risks"):
        st.write(
            f"**Risk Categories (Security risks addressed by this control):** "
            f"{', '.join(context.get('cis_risks', []))}"
        )


def render_support_banner(context):
    support = context.get("support_quality", "LOW")
    confidence = context.get("confidence_score", None)

    if support == "LOW":
        msg = "Low support: available evidence for this control is weak."
        if confidence is not None:
            msg += f" Confidence score: {confidence:.2f}"
        st.warning(msg)

    elif support == "PARTIAL":
        msg = "Partial support: some evidence exists, but coverage remains incomplete."
        if confidence is not None:
            msg += f" Confidence score: {confidence:.2f}"
        st.info(msg)

    else:
        msg = "Reliable support: the control has strong supporting evidence."
        if confidence is not None:
            msg += f" Confidence score: {confidence:.2f}"
        st.success(msg)


def render_graph_quality_metrics(graph_quality):
    c1, c2, c3 = st.columns(3)
    c1.metric("Reliable Controls", f"{graph_quality.get('reliable_pct', 0.0):.2f}%")
    c2.metric("Partial Controls", f"{graph_quality.get('partial_pct', 0.0):.2f}%")
    c3.metric("Low Support", f"{graph_quality.get('low_pct', 0.0):.2f}%")


def render_risk_tags(title, risks, tag_type="neutral"):
    st.markdown(f"**{title}**")

    if not risks:
        st.caption("None")
        return

    color_map = {
        "covered": "#d1fae5",   # light green
        "missing": "#fecaca",   # light red
        "cis": "#dbeafe",       # light blue
        "azure": "#ede9fe",     # light purple
        "fixed": "#fef3c7",     # light yellow
        "neutral": "#f3f4f6",   # light gray
    }

    bg = color_map.get(tag_type, "#f3f4f6")

    html = ""
    for risk in risks:
        html += (
            f"<span style='display:inline-block;"
            f"background:{bg};"
            f"padding:6px 10px;"
            f"margin:4px;"
            f"border-radius:12px;"
            f"font-size:0.9rem;'>"
            f"{risk}</span>"
        )

    st.markdown(html, unsafe_allow_html=True)


def render_candidate_card(rec, idx=None):
    title = rec.get("candidate_id", "Unknown")
    provider = rec.get("provider", "N/A")
    mlp_score = rec.get("mlp_score", 0.0)
    similarity = rec.get("similarity", 0.0)
    gap_reduction = rec.get("gap_reduction_score", 0.0)
    risk_labels = rec.get("risk_labels", [])
    reduced_risks = rec.get("reduced_risks", [])

    prefix = f"{idx}. " if idx is not None else ""

    st.markdown(
        f"""
        <div style="
            border:1px solid #e5e7eb;
            border-radius:16px;
            padding:16px;
            margin-bottom:12px;
            box-shadow:0 2px 8px rgba(0,0,0,0.05);
        ">
            <h4 style="margin-top:0;">{prefix}{title}</h4>
            <p style="margin-bottom:6px;"><b>Cloud Provider:</b> {provider}</p>
            <p style="margin-bottom:6px;"><b>Usefulness Score (ML Model):</b> {mlp_score:.4f}</p>
            <p style="margin-bottom:6px;"><b>Semantic Similarity (SBERT):</b> {similarity:.4f}</p>
            <p style="margin-bottom:6px;"><b>Gap Reduction (Missing Risks Covered):</b> {gap_reduction:.4f}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    render_risk_tags("Predicted Risks of This Candidate", risk_labels, "neutral")
    render_risk_tags("Missing Risks Fixed by This Candidate", reduced_risks, "fixed")