import json
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.service.investigation_service import InvestigationService
from src.ui.components import (
    metric_card,
    page_header,
    risk_gauge,
    status_pill,
)
from src.ui.report_generator import generate_pdf_report
from src.ui.state import add_investigation
from src.validation import validate_upi_id

CYBERCRIME_CONTACT_TEXT = (
    "Cybercrime helpline: 1930 · Official portal: https://cybercrime.gov.in/"
)
WARNING_LIMITATION_MARKERS = (
    "fallback",
    "failed",
    "validation",
    "unavailable",
    "api error",
    "connection error",
    "rate limit",
)
COMPONENT_LABELS = {
    "ml_classifier": "ML Classifier",
    "rag_retrieval": "RAG Retrieval",
    "groq_llm": "Groq LLM",
    "upi_format_check": "UPI Format Check",
}


@st.cache_resource
def get_investigation_service() -> InvestigationService:
    """Create the backend once and reuse it across Streamlit reruns."""
    return InvestigationService()


def _investigations() -> list[dict[str, Any]]:
    """Return this session's real investigation history."""
    return st.session_state.get("investigations", [])


def _readable_category(category: object) -> str:
    """Make stored category identifiers readable without changing their meaning."""
    label = str(category).strip().replace("_", " ").replace("-", " ")
    if not label or label.casefold() in {
        "unknown",
        "uncategorized",
        "none",
        "null",
        "n/a",
    }:
        return "Uncategorized"
    acronyms = {"id": "ID", "kyc": "KYC", "otp": "OTP", "pin": "PIN", "upi": "UPI"}
    return " ".join(
        acronyms.get(word.casefold(), word.capitalize())
        for word in label.split()
    )


def _display_scam_category(result: dict[str, Any]) -> str:
    """Prefer a validated final label, then show actual rule categories as evidence."""
    category = _readable_category(result.get("scam_category", "unknown"))
    if category != "Uncategorized":
        return category

    rule_categories = []
    for finding in result.get("rule_findings", []):
        category = _readable_category(finding.get("category", ""))
        if category != "Uncategorized" and category not in rule_categories:
            rule_categories.append(category)
    return " · ".join(rule_categories) if rule_categories else "Uncategorized"


def _dashboard_category_labels(result: dict[str, Any]) -> list[str]:
    """Return each display category separately for dashboard aggregation."""
    return [
        category.strip()
        for category in _display_scam_category(result).split(" · ")
        if category.strip()
    ]


def _display_limitation(limitation: str) -> str:
    """Keep internal prompt-safety wording out of user-facing limitations."""
    lowered = limitation.casefold()
    if "untrusted" in lowered and any(
        word in lowered for word in ("retrieved", "document", "evidence")
    ):
        return (
            "Retrieved supporting material may be incomplete or outdated; "
            "verify important details through official channels."
        )
    return limitation


def _is_warning_limitation(limitation: str) -> bool:
    """Identify operational limitations that should be shown as warnings."""
    lowered = limitation.casefold()
    return any(marker in lowered for marker in WARNING_LIMITATION_MARKERS)


def _component_status_label(component: str) -> str:
    """Preserve standard acronym capitalization in component labels."""
    return COMPONENT_LABELS.get(component, component.replace("_", " ").title())


def _component_status_text(status: str) -> str:
    """Render enum-like status values as readable UI text."""
    if status.casefold() == "not_applicable":
        return "Not applicable"
    return status.replace("_", " ").capitalize()


def _dashboard_trend_figure(investigations: list[dict[str, Any]]) -> go.Figure:
    """Build whole-number cumulative counts for all dashboard risk bands."""
    chronological = list(reversed(investigations))
    sequence = list(range(1, len(chronological) + 1))
    counts = {
        "High risk": 0,
        "Moderate risk": 0,
        "Lower risk": 0,
    }
    series: dict[str, list[int]] = {label: [] for label in counts}
    for item in chronological:
        verdict = item["verdict"]
        if verdict in {"High risk", "Very high risk"}:
            counts["High risk"] += 1
        elif verdict == "Moderate risk":
            counts["Moderate risk"] += 1
        elif verdict == "Lower detected risk":
            counts["Lower risk"] += 1
        for label in series:
            series[label].append(counts[label])

    colors = {
        "High risk": "#ff5570",
        "Moderate risk": "#f6c85f",
        "Lower risk": "#42d392",
    }
    trend = go.Figure()
    for label, values in series.items():
        trend.add_trace(go.Scatter(
            x=sequence,
            y=values,
            name=label,
            mode="lines+markers",
            line={"color": colors[label], "width": 3},
            hovertemplate=f"Investigation %{{x}}<br>Cumulative {label.lower()} cases: %{{y}}<extra></extra>",
        ))
    trend.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#091725",
        font={"color": "#edf6ff"},
        legend={"orientation": "h", "y": 1.12},
        margin={"l": 40, "r": 18, "t": 25, "b": 35},
        height=300,
        xaxis={
            "title": "Investigation sequence",
            "gridcolor": "#18314a",
            "dtick": 1,
            "tickformat": ".0f",
        },
        yaxis={
            "title": "Cumulative investigations",
            "gridcolor": "#18314a",
            "dtick": 1,
            "tickformat": ".0f",
        },
    )
    return trend


def render_dashboard() -> None:
    page_header(
        "",
        "UPI Fraud Detection Dashboard",
        "Live overview based on investigations completed in this session",
    )
    investigations = _investigations()

    high = sum(item["verdict"] in {"High risk", "Very high risk"} for item in investigations)
    moderate = sum(item["verdict"] == "Moderate risk" for item in investigations)
    lower = sum(item["verdict"] == "Lower detected risk" for item in investigations)

    dashboard_metrics = [
        ("Total Investigations", str(len(investigations)), "#31d7ff"),
        ("High-Risk Detections", str(high), "#ff5570"),
        ("Moderate-Risk Detections", str(moderate), "#f6c85f"),
        ("Lower-Risk Detections", str(lower), "#42d392"),
        ("Scam Messages Identified", str(high + moderate), "#9a7cff"),
    ]
    for row_index, start in enumerate(range(0, len(dashboard_metrics), 3)):
        if row_index:
            st.markdown(
                '<div class="dashboard-kpi-row-gap" aria-hidden="true"></div>',
                unsafe_allow_html=True,
            )
        metric_row = dashboard_metrics[start:start + 3]
        columns = st.columns(3, gap="small")
        for column, (label, value, accent) in zip(columns, metric_row):
            with column:
                metric_card(label, value, accent)

    st.markdown(
        '<div class="dashboard-kpi-row-gap" aria-hidden="true"></div>',
        unsafe_allow_html=True,
    )

    if not investigations:
        st.info(
            "No investigations have been recorded in this session. "
            "Open Investigate to create the first evidence-based result."
        )
        st.warning(
            "Educational risk-assessment tool — not a bank verification service."
        )
        return

    top_left, top_right = st.columns([1, 1], gap="medium")
    with top_left:
        st.subheader("Risk Distribution")
        risk_counts = {
            "Lower": sum(item["verdict"] == "Lower detected risk" for item in investigations),
            "Moderate": moderate,
            "High": sum(item["verdict"] == "High risk" for item in investigations),
            "Very High": sum(item["verdict"] == "Very high risk" for item in investigations),
        }
        visible_risk_counts = {
            label: count for label, count in risk_counts.items() if count > 0
        }
        fig = px.pie(
            names=list(visible_risk_counts),
            values=list(visible_risk_counts.values()),
            hole=0.68,
            color=list(visible_risk_counts),
            color_discrete_map={
                "Lower": "#42d392",
                "Moderate": "#f6c85f",
                "High": "#ff9e64",
                "Very High": "#ff5570",
            },
        )
        fig.update_traces(
            textinfo="percent",
            texttemplate="%{label}<br>%{percent}",
            textfont={"color": "#edf6ff", "size": 11},
            hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#edf6ff"},
            showlegend=False,
            margin={"l": 15, "r": 15, "t": 10, "b": 10},
            height=300,
        )
        st.plotly_chart(fig, use_container_width=True)

    with top_right:
        st.subheader("Investigation Trend")
        st.plotly_chart(
            _dashboard_trend_figure(investigations),
            use_container_width=True,
        )

    bottom_left, bottom_center, bottom_right = st.columns(3, gap="medium")
    with bottom_left:
        st.subheader("Scam Categories")
        category_counts = Counter(
            category
            for item in investigations
            for category in _dashboard_category_labels(item)
        )
        category_names = list(
            reversed(sorted(category_counts, key=lambda name: (category_counts[name], name)))
        )
        category_fig = px.bar(
            x=[category_counts[name] for name in category_names],
            y=category_names,
            orientation="h",
            text=[category_counts[name] for name in category_names],
            color_discrete_sequence=["#31d7ff"],
        )
        category_fig.update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Investigations: %{x}<extra></extra>",
        )
        category_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#091725",
            font={"color": "#edf6ff"},
            showlegend=False,
            margin={"l": 145, "r": 24, "t": 10, "b": 25},
            height=min(390, max(260, 42 * len(category_names))),
            xaxis={"title": "Investigations", "gridcolor": "#18314a", "dtick": 1},
            yaxis={"title": ""},
        )
        st.plotly_chart(category_fig, use_container_width=True)

    with bottom_center:
        st.subheader("Model Performance")
        model_path = Path("evaluation/model_results.json")
        if model_path.is_file():
            results = json.loads(model_path.read_text(encoding="utf-8"))
            best_name = results["best_model"]
            best = results["model_comparison"][best_name]["test_metrics"]
            metrics = [
                ("Accuracy", best["accuracy"]),
                ("Precision", best["precision_scam"]),
                ("Recall", best["recall_scam"]),
                ("F1-score", best["f1_scam"]),
            ]
            for label, value in metrics:
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"padding:9px 2px;border-bottom:1px solid #18314a'>"
                    f"<span style='color:#a7b7c7'>{label}</span>"
                    f"<b style='color:#edf6ff'>{value:.3f}</b></div>",
                    unsafe_allow_html=True,
                )
            st.caption("Synthetic-test evaluation · Logistic Regression")
        else:
            st.caption("No model evaluation results are available.")

    with bottom_right:
        st.subheader("Recent Investigations")
        if investigations:
            recent = investigations[:6]
            for item in recent:
                st.markdown(
                    "<div class='evidence-box'>"
                    f"<b style='color:#31d7ff'>{escape(str(item['investigation_id'])[:8].upper())}</b>"
                    f"<span style='float:right'>{escape(str(item['risk_score']))} / 100</span>"
                    f"<br/><span style='color:#a7b7c7'>{escape(str(item['input_type']))} · "
                    f"{escape(str(item['verdict']))}</span></div>",
                    unsafe_allow_html=True,
                )

def render_investigate() -> None:
    page_header(
        "AI INVESTIGATION",
        "Scam Investigation Workspace",
        "Analyze message or UPI text through the hybrid evidence pipeline",
    )
    input_type = st.segmented_control(
        "Input type",
        ["SMS message", "WhatsApp message", "UPI ID"],
        default="SMS message",
    )
    if input_type is None:
        input_type = "SMS message"
    type_map = {
        "SMS message": "sms",
        "WhatsApp message": "whatsapp",
        "UPI ID": "upi_id",
    }

    sample = st.selectbox(
        "Load a safe sample",
        [
            "Select a sample",
            "Urgent OTP request",
            "UPI PIN collect request",
            "Legitimate payment confirmation",
        ],
    )
    samples = {
        "Urgent OTP request": "Share the OTP shown on your phone immediately or your account will be blocked.",
        "UPI PIN collect request": "Approve this collect request and share your UPI PIN to receive the refund.",
        "Legitimate payment confirmation": "Your payment of 550 rupees was received successfully. No action is required.",
    }
    if sample != "Select a sample":
        st.session_state.investigation_text = samples[sample]

    message = st.text_area(
        "Pasted content",
        value=st.session_state.get("investigation_text", ""),
        height=160,
        placeholder="Paste only the suspicious message or UPI ID. Do not enter secrets.",
        max_chars=2000,
    )
    if message is None:
        message = ""

    if st.button("Run investigation", type="primary", use_container_width=True):
        if not message.strip():
            st.error("Enter a message or UPI ID before analyzing.")
        elif input_type == "UPI ID":
            st.session_state.selected_investigation = None
            format_result = validate_upi_id(message)
            if format_result.is_valid_format:
                st.success(
                    "UPI ID format check passed. No fraud risk score was generated."
                )
            else:
                st.error(format_result.message)
        else:
            try:
                with st.spinner("Running rule, ML, RAG and investigation workflow..."):
                    result = get_investigation_service().investigate(
                        message,
                        type_map[input_type],
                    )
                add_investigation(result)
                st.success("Investigation completed.")
            except Exception as exc:
                st.error(f"Investigation could not be completed: {exc.__class__.__name__}")

    if input_type == "UPI ID":
        st.info(
            "UPI ID input is checked for format only. Ownership, legitimacy, "
            "and fraud risk are not assessed."
        )
        return

    result = st.session_state.get("selected_investigation")
    if not result:
        st.info("Analysis results will appear here after an investigation.")
        return

    with st.container(border=True):
        st.subheader("Investigation results")
        left, right = st.columns([0.9, 1.1], gap="medium")
        with left:
            st.plotly_chart(risk_gauge(result["risk_score"]), use_container_width=True)
            st.markdown(f"### {result['verdict']}")
            st.caption(_display_scam_category(result))
        with right:
            st.subheader("Evidence summary")
            st.write(result["scoring_explanation"])
            st.subheader("Suspicious phrases")
            if result["suspicious_phrases"]:
                st.warning(" · ".join(result["suspicious_phrases"]))
            else:
                st.caption("No suspicious phrase matched.")

            st.subheader("Component status")
            for label, status in result["component_status"].items():
                st.markdown(
                    status_pill(
                        _component_status_label(label),
                        _component_status_text(status),
                    ),
                    unsafe_allow_html=True,
                )

    with st.container(border=True):
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            st.subheader("Rule engine findings")
            if result["rule_findings"]:
                for finding in result["rule_findings"]:
                    st.markdown(
                        f"- **{finding['category']}** — {finding['description']}"
                    )
            else:
                st.caption("No rule category matched.")
            st.subheader("ML prediction")
            prediction = result.get("ml_prediction") or {}
            predicted_class = str(prediction.get("predicted_class", "unknown"))
            st.write(f"**Prediction:** {predicted_class.title()}")
            probabilities = prediction.get("probabilities") or {}
            scam_probability = probabilities.get("scam")
            if isinstance(scam_probability, (int, float)):
                st.write(f"**Scam probability:** {scam_probability:.1%}")
            else:
                st.caption("Scam probability unavailable.")

        with col2:
            st.subheader("RAG supporting evidence")
            if result["retrieved_evidence"]:
                for evidence in result["retrieved_evidence"]:
                    st.markdown(
                        "<div class='evidence-box'>"
                        f"<b>{escape(str(evidence['source']))}</b>"
                        f" · similarity {evidence['similarity_score']:.3f}"
                        f"<br/>{escape(str(evidence['text']))}</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No retrieved evidence was available.")

        st.divider()
        st.subheader("Groq AI explanation")
        conclusion = result["ai_explanation"]["conclusion"]
        if not result["ai_explanation"].get("available", False):
            st.warning("AI explanation is unavailable; the other findings remain available.")
        st.write(conclusion.get("explanation", "AI explanation unavailable."))
        st.caption(CYBERCRIME_CONTACT_TEXT)

    with st.container(border=True):
        st.subheader("Recommended actions")
        for recommendation in result["recommendations"]:
            st.write(f"- {recommendation}")
        st.subheader("Limitations")
        for limitation in result["limitations"]:
            limitation = _display_limitation(str(limitation))
            if _is_warning_limitation(limitation):
                st.warning(limitation)
            else:
                st.caption(f"- {limitation}")


def render_reports() -> None:
    page_header("REPORT CENTER", "Investigation Reports", "Generate a professional PDF from stored results")
    investigations = _investigations()
    if not investigations:
        st.info("No investigation report is available yet.")
        return
    choices = {
        f"{item['investigation_id']} · {item['verdict']} · {item['risk_score']}": item
        for item in investigations
    }
    selected = st.selectbox("Select investigation", list(choices))
    result = choices[selected]
    with st.container(border=True):
        st.subheader("Report preview")
        left, right = st.columns(2, gap="medium")
        with left:
            st.write(f"**Investigation ID:** {result['investigation_id']}")
            st.write(f"**Input type:** {result['input_type']}")
            st.write(f"**Risk score:** {result['risk_score']} / 100")
        with right:
            st.write(f"**Verdict:** {result['verdict']}")
            st.write(f"**Scam category:** {_display_scam_category(result)}")
        st.caption(
            "Educational risk assessment only · " + CYBERCRIME_CONTACT_TEXT
        )
    pdf_result = {
        **result,
        "scam_category": _display_scam_category(result),
    }
    pdf_bytes = generate_pdf_report(pdf_result)
    st.download_button(
        "Download PDF report",
        data=pdf_bytes,
        file_name=f"upi-investigation-{result['investigation_id']}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


def render_model_performance() -> None:
    page_header("MODEL GOVERNANCE", "Model Performance", "Actual Phase 2 evaluation on the labeled synthetic dataset")
    path = Path("evaluation/model_results.json")
    if not path.is_file():
        st.info("No model evaluation results are available.")
        return
    results = json.loads(path.read_text(encoding="utf-8"))
    st.warning(
        "Synthetic-data performance only. These results do not establish real-world performance."
    )

    rows = []
    for name, metrics in results["model_comparison"].items():
        test = metrics["test_metrics"]
        rows.append(
            {
                "Model": name,
                "CV F1": round(metrics["cv_f1_macro_mean"], 4),
                "Accuracy": round(test["accuracy"], 4),
                "Scam Precision": round(test["precision_scam"], 4),
                "Scam Recall": round(test["recall_scam"], 4),
                "Scam F1": round(test["f1_scam"], 4),
            }
        )
    table = (
        pd.DataFrame(rows)
        .rename(columns={"Scam Precision": "Precision", "Scam Recall": "Recall"})
        .set_index("Model")
    )
    st.table(table.style.format("{:.4f}"))
    st.caption("Precision, recall and F1 are for the scam class.")
    st.success(f"Best validated model: {results['best_model']}")

    best = results["model_comparison"][results["best_model"]]["test_metrics"]
    with st.container(border=True):
        st.subheader("Best-model confusion matrix")
        labels = best["confusion_matrix_labels"]
        matrix = best["confusion_matrix"]
        fig = px.imshow(
            matrix,
            text_auto=True,
            x=[_readable_category(label) for label in labels],
            y=[_readable_category(label) for label in labels],
            color_continuous_scale=["#10243a", "#31d7ff"],
            aspect="auto",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#edf6ff"},
            coloraxis_showscale=False,
            xaxis={"title": "Predicted class"},
            yaxis={"title": "Actual class"},
            margin={"l": 80, "r": 24, "t": 16, "b": 55},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Error examples")
    errors = results["false_positive_and_negative_examples"]
    st.write("False positives:")
    for item in errors["false_positives"][:5]:
        if "अपना यूपीआई पिन" in item:
            st.caption("Never share your UPI PIN or OTP with anyone.")
        else:
            st.caption(item)
    st.write("False negatives:")
    if errors["false_negatives"]:
        for item in errors["false_negatives"][:5]:
            st.caption(item)
    else:
        st.caption("None recorded in the saved test result.")


def render_settings() -> None:
    page_header("SYSTEM", "Settings", "Session and safety configuration")
    with st.container(border=True):
        st.subheader("Safety notice")
        st.warning(
            "This application is an educational risk-assessment tool, "
            "not a bank verification service."
        )
        st.write("Never enter UPI PINs, OTPs, passwords, or bank details.")
        st.write("Cybercrime helpline: **1930**")
        st.markdown(
            "Official portal: https://cybercrime.gov.in/",
        )

    if st.button("Clear investigation session"):
        st.session_state.investigations = []
        st.session_state.selected_investigation = None
        st.success("Investigation session cleared.")