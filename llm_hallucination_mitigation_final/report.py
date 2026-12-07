import io
import pandas as pd

def make_csv_report(rows):
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

def make_pdf_report(summary_df, detail_rows):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("LLM Hallucination Mitigation Framework", styles["Title"]),
        Paragraph("Comparison Report", styles["Heading2"]),
        Spacer(1, 12),
    ]

    data = [list(summary_df.columns)] + summary_df.astype(str).values.tolist()
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
    ]))
    story.append(table)
    story.append(Spacer(1, 15))
    story.append(Paragraph(
        "Hallucination rate is calculated here as 100% minus benchmark accuracy. "
        "Reasoning quality is a transparent heuristic for the prototype and should be "
        "supplemented with human evaluation in the final research report.",
        styles["BodyText"]
    ))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Detailed evaluated responses: {len(detail_rows)}", styles["BodyText"]))
    doc.build(story)
    return buffer.getvalue()
