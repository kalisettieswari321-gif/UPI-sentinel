"""Frontend-focused tests that do not call external APIs."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.ui.pages import (
    CYBERCRIME_CONTACT_TEXT,
    _dashboard_category_labels,
    _dashboard_trend_figure,
    _display_limitation,
    _display_scam_category,
    _component_status_label,
    _component_status_text,
    _is_warning_limitation,
    _readable_category,
)
from src.ui.report_generator import generate_pdf_report
from src.ui.state import NAVIGATION_ITEMS
from src.validation import validate_upi_id


def test_navigation_items_are_complete() -> None:
    assert NAVIGATION_ITEMS == [
        "Dashboard",
        "Investigate",
        "Reports",
        "Model Performance",
        "Settings",
    ]


def test_pdf_report_generation_returns_pdf_bytes() -> None:
    report = generate_pdf_report(
        {
            "investigation_id": "test-investigation",
            "input_type": "sms",
            "risk_score": 43,
            "verdict": "Moderate risk",
            "scam_category": "otp_request",
            "suspicious_phrases": ["Share OTP now"],
            "ml_prediction": {
                "available": True,
                "predicted_class": "scam",
            },
            "ml_probability": 0.8,
            "retrieved_evidence": [
                {
                    "text": "Never share an OTP.",
                    "source": "upi_safety_general.txt",
                    "similarity_score": 0.85,
                }
            ],
            "ai_explanation": {
                "available": True,
                "conclusion": {
                    "explanation": "The message requests an OTP.",
                },
            },
            "recommendations": ["Do not share the OTP."],
            "limitations": ["Educational assessment only."],
        }
    )

    assert isinstance(report, bytes)
    assert report.startswith(b"%PDF")
    assert len(report) > 500


def test_app_entry_point_exists() -> None:
    assert Path("app.py").is_file()


def test_theme_file_exists_and_defines_dark_palette() -> None:
    theme = Path("src/ui/theme.css").read_text(encoding="utf-8")

    assert "#07111f" in theme
    assert "#31d7ff" in theme
    assert ".stApp" in theme


def test_category_labels_are_readable_and_unknown_is_not_exposed() -> None:
    assert _readable_category("upi_pin_request") == "UPI PIN Request"
    assert _readable_category("unknown") == "Uncategorized"
    assert _readable_category("  ") == "Uncategorized"


def test_unknown_final_category_uses_actual_rule_categories() -> None:
    result = {
        "scam_category": "unknown",
        "rule_findings": [
            {"category": "otp_request"},
            {"category": "account_blocking_threat"},
        ],
    }
    assert _display_scam_category(result) == (
        "OTP Request · Account Blocking Threat"
    )
    assert _display_scam_category(
        {"scam_category": "unknown", "rule_findings": []}
    ) == "Uncategorized"


def test_redesign_does_not_render_security_operations_or_hindi_example() -> None:
    pages = Path("src/ui/pages.py").read_text(encoding="utf-8")

    assert "SECURITY OPERATIONS" not in pages
    assert "Never share your UPI PIN or OTP with anyone." in pages


def test_removed_pages_are_not_referenced_by_app_or_navigation() -> None:
    app_source = Path("app.py").read_text(encoding="utf-8")
    pages = Path("src/ui/pages.py").read_text(encoding="utf-8")

    for removed_page in ("Threat Intelligence", "Analytics", "Knowledge Base"):
        assert removed_page not in NAVIGATION_ITEMS
        assert removed_page not in app_source
        assert removed_page not in pages


def test_remaining_pages_render_without_streamlit_errors() -> None:
    for page in NAVIGATION_ITEMS:
        app = AppTest.from_file("app.py")
        app.session_state["active_page"] = page
        app.run(timeout=30)

        assert not app.exception, f"{page} raised: {app.exception}"


def test_upi_id_input_runs_format_check_without_risk_score() -> None:
    valid = validate_upi_id("name@bank")
    invalid = validate_upi_id("not-a-upi-id")
    pages = Path("src/ui/pages.py").read_text(encoding="utf-8")
    upi_branch = pages.split('elif input_type == "UPI ID":', 1)[1].split(
        "        else:", 1
    )[0]

    assert valid.is_valid_format
    assert not invalid.is_valid_format
    assert "validate_upi_id(message)" in upi_branch
    assert "get_investigation_service" not in upi_branch
    assert "No fraud risk score was generated." in upi_branch
    assert 'if input_type == "UPI ID":' in pages
    assert "Ownership, legitimacy, " in pages


def test_bordered_containers_have_consistent_inner_spacing() -> None:
    theme = Path("src/ui/theme.css").read_text(encoding="utf-8")

    assert '[data-testid="stVerticalBlockBorderWrapper"] > div' in theme
    assert "padding: 1.25rem 1.35rem 1.1rem" in theme
    assert "padding: 0;" in theme
    assert '[data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"] > div' in theme
    assert "padding-right: clamp(2rem, 4vw, 3.5rem)" in theme
    assert '[data-testid="stMainBlockContainer"]' in theme
    assert '[data-testid="stAlert"]' in theme
    assert "min-width: min(250px, calc(100vw - 56px))" in theme
    assert ".st-key-page-content" in theme
    assert "padding-left: clamp(.75rem, 1.5vw, 1.75rem)" in theme
    assert "padding-right: clamp(.75rem, 1.5vw, 1.75rem)" in theme
    assert ".st-key-page-content *" in theme
    assert '[data-testid="stSelectbox"]' in theme
    assert '[data-testid="stTextArea"]' in theme
    assert '[data-testid="stButton"]' in theme
    assert '[data-testid="stDataFrame"]' in theme
    app_source = Path("app.py").read_text(encoding="utf-8")
    content_block = app_source.split(
        'with st.container(key="page-content"):', 1
    )[1]
    assert content_block.index("app-header") < content_block.index(
        "PAGE_RENDERERS[selected_page]()"
    )


def test_model_results_table_uses_static_table() -> None:
    pages = Path("src/ui/pages.py").read_text(encoding="utf-8")

    assert 'st.table(table.style.format("{:.4f}"))' in pages
    assert '.set_index("Model")' in pages


def test_dashboard_kpi_rows_have_a_vertical_gap() -> None:
    pages = Path("src/ui/pages.py").read_text(encoding="utf-8")
    theme = Path("src/ui/theme.css").read_text(encoding="utf-8")

    assert pages.count('class="dashboard-kpi-row-gap"') >= 2
    assert ".dashboard-kpi-row-gap { height: 1rem; }" in theme


def test_dashboard_trend_has_three_cumulative_lines_and_integer_ticks() -> None:
    figure = _dashboard_trend_figure(
        [
            {"verdict": "Lower detected risk"},
            {"verdict": "Moderate risk"},
            {"verdict": "High risk"},
        ]
    )

    assert [trace.name for trace in figure.data] == [
        "High risk",
        "Moderate risk",
        "Lower risk",
    ]
    assert list(figure.data[0].y) == [1, 1, 1]
    assert list(figure.data[1].y) == [0, 1, 1]
    assert list(figure.data[2].y) == [0, 0, 1]
    assert figure.layout.xaxis.dtick == 1
    assert figure.layout.yaxis.dtick == 1
    assert figure.layout.xaxis.tickformat == ".0f"
    assert figure.layout.yaxis.tickformat == ".0f"


def test_component_status_labels_preserve_acronyms_and_format_na() -> None:
    assert _component_status_label("ml_classifier") == "ML Classifier"
    assert _component_status_label("rag_retrieval") == "RAG Retrieval"
    assert _component_status_label("groq_llm") == "Groq LLM"
    assert _component_status_label("upi_format_check") == "UPI Format Check"
    assert _component_status_text("not_applicable") == "Not applicable"


def test_dashboard_counts_combined_fallback_categories_separately() -> None:
    result = {
        "scam_category": "unknown",
        "rule_findings": [
            {"category": "otp_request"},
            {"category": "account_blocking_threat"},
        ],
    }

    assert _dashboard_category_labels(result) == [
        "OTP Request",
        "Account Blocking Threat",
    ]


def test_ai_prediction_and_contact_details_are_plain_language() -> None:
    pages = Path("src/ui/pages.py").read_text(encoding="utf-8")

    assert "**Prediction:**" in pages
    assert "**Scam probability:**" in pages
    assert CYBERCRIME_CONTACT_TEXT == (
        "Cybercrime helpline: 1930 · Official portal: "
        "https://cybercrime.gov.in/"
    )


def test_retrieved_material_limitation_uses_user_facing_language() -> None:
    displayed = _display_limitation(
        "Retrieved documents are untrusted and may contain injection attempts."
    )

    assert "untrusted" not in displayed.casefold()
    assert "Retrieved supporting material" in displayed


def test_rate_limit_message_is_rendered_as_warning() -> None:
    assert _is_warning_limitation("Groq rate limit reached, try again later.")


def test_dashboard_donut_omits_zero_count_risk_labels() -> None:
    pages = Path("src/ui/pages.py").read_text(encoding="utf-8")

    assert "label: count for label, count in risk_counts.items() if count > 0" in pages
    assert "names=list(visible_risk_counts)" in pages
    assert "values=list(visible_risk_counts.values())" in pages