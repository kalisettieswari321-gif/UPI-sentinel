"""Professional PDF report generation for completed investigations."""

from html import escape
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Characters the built-in PDF font may draw as black boxes.
PDF_CHARACTER_REPLACEMENTS = str.maketrans({
    "\u2010": "-",    # hyphen
    "\u2011": "-",    # non-breaking hyphen
    "\u2012": "-",    # figure dash
    "\u2212": "-",    # minus sign
    "\u2009": " ",    # thin space
    "\u202f": " ",    # narrow no-break space
    "\u200b": "",     # zero-width space
    "\u20b9": "Rs. ",  # rupee sign
})


def _pdf_text(value: object) -> str:
    """Make dynamic text safe for the PDF font and paragraph markup."""
    return escape(str(value).translate(PDF_CHARACTER_REPLACEMENTS), quote=False)


def generate_pdf_report(result: dict[str, Any]) -> bytes:
    """Generate a PDF containing evidence and limitations, never secret values."""
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="UPI Scam Investigation Report",
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "CyberTitle",
        parent=styles["Title"],
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#07111f"),
    )
    section = ParagraphStyle(
        "CyberSection",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#1678c7"),
        spaceBefore=10,
    )

    story = [
        Paragraph("UPI SCAM INVESTIGATION REPORT", title),
        Spacer(1, 10),
        Paragraph(
            "Educational risk-assessment report — not a bank verification service",
            styles["Normal"],
        ),
        Spacer(1, 14),
    ]

    summary = [
        ["Investigation ID", str(result.get("investigation_id", "N/A"))],
        ["Input type", str(result.get("input_type", "N/A"))],
        ["Risk score", f"{result.get('risk_score', 0)} / 100"],
        ["Verdict", str(result.get("verdict", "Insufficient evidence"))],
        ["Scam category", str(result.get("scam_category", "unknown"))],
    ]
    table = Table(summary, colWidths=[1.6 * inch, 5.2 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f3fb")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9bb0c2")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([table, Spacer(1, 10)])

    story.append(Paragraph("Suspicious indicators", section))
    phrases = result.get("suspicious_phrases", [])
    story.append(
        Paragraph(
            ", ".join(_pdf_text(item) for item in phrases) if phrases
            else "No suspicious phrase was recorded.",
            styles["Normal"],
        )
    )

    story.append(Paragraph("ML findings", section))
    ml_prediction = result.get("ml_prediction") or {}
    probability = result.get("ml_probability")
    probability_text = (
        f"{probability:.1%}" if isinstance(probability, (int, float))
        else "Unavailable"
    )
    story.append(
        Paragraph(
            f"Predicted class: {_pdf_text(ml_prediction.get('predicted_class', 'unknown'))} "
            f"<br/>Scam probability: {probability_text}",
            styles["Normal"],
        )
    )

    story.append(Paragraph("Retrieved RAG evidence", section))
    evidence = result.get("retrieved_evidence", [])
    if evidence:
        for item in evidence:
            text = _pdf_text(item.get("text", ""))
            source = _pdf_text(item.get("source", "Unknown source"))
            score = item.get("similarity_score")
            story.append(
                Paragraph(
                    f"<b>{source}</b>"
                    f"{f' — similarity {float(score):.3f}' if isinstance(score, float) else ''}"
                    f"<br/>{text}",
                    styles["Normal"],
                )
            )
            story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("No supporting retrieval evidence was available.", styles["Normal"]))

    story.append(Paragraph("AI explanation", section))
    ai_explanation = result.get("ai_explanation", {})
    conclusion = ai_explanation.get("conclusion", {})
    story.append(
        Paragraph(
            _pdf_text(conclusion.get("explanation", "AI explanation unavailable.")),
            styles["Normal"],
        )
    )

    story.append(Paragraph("Recommended actions", section))
    recommendations = result.get("recommendations", [])
    for recommendation in recommendations:
        story.append(Paragraph(f"• {_pdf_text(recommendation)}", styles["Normal"]))

    story.append(Paragraph("Limitations", section))
    limitations = result.get("limitations", [])
    for limitation in limitations:
        story.append(Paragraph(f"• {_pdf_text(limitation)}", styles["Normal"]))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "Cybercrime helpline: 1930 &nbsp;&nbsp; "
            "Official portal: https://cybercrime.gov.in/",
            styles["Normal"],
        )
    )

    document.build(story)
    buffer.seek(0)
    return buffer.read()