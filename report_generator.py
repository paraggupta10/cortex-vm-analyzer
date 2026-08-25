"""
report_generator.py

Generates a downloadable PDF report summarizing either a single-VM
analysis or a comparative multi-VM analysis. Uses ReportLab for page
layout/text and Matplotlib (Agg backend, headless-safe) for embedded
charts.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless backend -- no display required
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
)


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", fontSize=20, leading=24, spaceAfter=12))
    styles.add(ParagraphStyle(name="SectionHeading", fontSize=14, leading=18, spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="Body", fontSize=10, leading=14))
    return styles


def _chart_image(df, columns: List[str], title: str) -> RLImage:
    """Render a simple line chart for the given columns to an in-memory PNG."""
    fig, ax = plt.subplots(figsize=(6.5, 2.5), dpi=140)
    for col in columns:
        if col in df.columns:
            ax.plot(df["timestamp"], df[col], label=col, linewidth=1.2)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(axis="x", labelsize=6, rotation=30)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return RLImage(buf, width=6.5 * inch, height=2.5 * inch)


def _summary_table(summary: Dict) -> Table:
    rows = [["Metric", "Min", "Avg", "P95", "Max"]]
    for key in ("cpu_pct", "memory_pct", "disk_io_pct"):
        stats = summary.get(key, {})
        rows.append([
            key, f"{stats.get('min', 0):.1f}", f"{stats.get('avg', 0):.1f}",
            f"{stats.get('p95', 0):.1f}", f"{stats.get('max', 0):.1f}",
        ])
    for mount, stats in summary.get("disk_pct", {}).items():
        rows.append([
            f"disk_pct[{mount}]", f"{stats.get('min', 0):.1f}", f"{stats.get('avg', 0):.1f}",
            f"{stats.get('p95', 0):.1f}", f"{stats.get('max', 0):.1f}",
        ])
    for iface, stats in summary.get("network_mbps", {}).items():
        rows.append([
            f"network_mbps[{iface}]", f"{stats.get('min', 0):.1f}", f"{stats.get('avg', 0):.1f}",
            f"{stats.get('p95', 0):.1f}", f"{stats.get('max', 0):.1f}",
        ])

    table = Table(rows, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b2f38")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ]))
    return table


def _process_anomalies_table(process_anomalies: List[Dict]) -> Table:
    rows = [["Severity", "Process / metric", "Message"]]
    for a in process_anomalies:
        rows.append([a["severity"], a["subsystem"], a["message"]])
    table = Table(rows, hAlign="LEFT", colWidths=[0.9 * inch, 1.3 * inch, 4.3 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b2f38")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return table


def _process_summary_table(process_summary: Dict[str, Dict]) -> Table:
    rows = [["Process", "Metric", "Min", "Avg", "P95", "Max"]]
    for process, stats_by_metric in process_summary.items():
        for metric_name, stats in stats_by_metric.items():
            rows.append([
                process, metric_name, f"{stats.get('min', 0):.1f}", f"{stats.get('avg', 0):.1f}",
                f"{stats.get('p95', 0):.1f}", f"{stats.get('max', 0):.1f}",
            ])
    table = Table(rows, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b2f38")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ]))
    return table


def generate_single_vm_report(
    hostname: str,
    window: str,
    summary: Dict,
    anomalies: List[Dict],
    analysis: Dict,
    df=None,
    process_summary: Optional[Dict] = None,
    process_anomalies: Optional[List[Dict]] = None,
) -> bytes:
    """Build a PDF report for a single-VM analysis. Returns raw PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title=f"Cortex VM Analyzer report - {hostname}")
    styles = _styles()
    story = []

    story.append(Paragraph("Cortex VM Analyzer -- Analysis Report", styles["ReportTitle"]))
    story.append(Paragraph(
        f"Host: <b>{hostname}</b> &nbsp;|&nbsp; Window: <b>{window}</b> &nbsp;|&nbsp; "
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        styles["Body"],
    ))
    story.append(Paragraph(
        "Synthetic demo data -- no real infrastructure was queried.",
        styles["Body"],
    ))
    story.append(Spacer(1, 12))

    story.append(Paragraph("AI / Rule-Based Narrative", styles["SectionHeading"]))
    story.append(Paragraph(f"Source: {analysis.get('source', 'unknown')}", styles["Body"]))
    story.append(Paragraph(analysis.get("summary", ""), styles["Body"]))
    story.append(Spacer(1, 6))

    diagnostics = analysis.get("diagnostics", {})
    for key, text in diagnostics.items():
        story.append(Paragraph(f"<b>{key.capitalize()}:</b> {text}", styles["Body"]))
    story.append(Spacer(1, 6))

    issues = analysis.get("issues", [])
    if issues:
        story.append(Paragraph("Issues", styles["SectionHeading"]))
        for issue in issues:
            story.append(Paragraph(f"&bull; {issue}", styles["Body"]))

    recommendations = analysis.get("recommendations", [])
    if recommendations:
        story.append(Paragraph("Recommendations", styles["SectionHeading"]))
        for rec in recommendations:
            story.append(Paragraph(f"&bull; {rec}", styles["Body"]))

    story.append(Paragraph("Summary Statistics", styles["SectionHeading"]))
    story.append(_summary_table(summary))
    story.append(Spacer(1, 12))

    if process_summary:
        story.append(Paragraph("Per-Process Summary Statistics", styles["SectionHeading"]))
        story.append(_process_summary_table(process_summary))
        story.append(Spacer(1, 12))

    if df is not None and not df.empty:
        story.append(Paragraph("Charts", styles["SectionHeading"]))
        story.append(_chart_image(df, ["cpu_pct", "memory_pct"], "CPU & Memory (%)"))
        story.append(Spacer(1, 6))
        disk_cols = [c for c in df.columns if c.startswith("disk_pct")]
        if disk_cols:
            story.append(_chart_image(df, disk_cols, "Disk Usage (%)"))
            story.append(Spacer(1, 6))
        net_cols = [c for c in df.columns if c.startswith("network_mbps")]
        if net_cols:
            story.append(_chart_image(df, net_cols, "Network Throughput (Mbps)"))

    if anomalies:
        story.append(Paragraph("Rule-Based Detected Anomalies", styles["SectionHeading"]))
        rows = [["Severity", "Subsystem", "Message"]]
        for a in anomalies:
            rows.append([a["severity"], a["subsystem"], a["message"]])
        table = Table(rows, hAlign="LEFT", colWidths=[0.9 * inch, 1.3 * inch, 4.3 * inch])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b2f38")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(table)

    if process_anomalies:
        story.append(Spacer(1, 12))
        story.append(Paragraph("Rule-Based Detected Process Anomalies", styles["SectionHeading"]))
        story.append(_process_anomalies_table(process_anomalies))

    doc.build(story)
    buf.seek(0)
    return buf.read()


def generate_comparison_report(
    hostnames: List[str],
    window: str,
    summaries: List[Dict],
    analysis: Dict,
    process_summaries_by_host: Optional[Dict[str, Dict]] = None,
) -> bytes:
    """Build a PDF report for a comparative multi-VM analysis."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title="Cortex VM Analyzer comparative report")
    styles = _styles()
    story = []

    story.append(Paragraph("Cortex VM Analyzer -- Comparative Report", styles["ReportTitle"]))
    story.append(Paragraph(
        f"Hosts: <b>{', '.join(hostnames)}</b> &nbsp;|&nbsp; Window: <b>{window}</b> &nbsp;|&nbsp; "
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        styles["Body"],
    ))
    story.append(Paragraph(
        "Synthetic demo data -- no real infrastructure was queried.",
        styles["Body"],
    ))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Comparative Narrative", styles["SectionHeading"]))
    story.append(Paragraph(f"Source: {analysis.get('source', 'unknown')}", styles["Body"]))
    story.append(Paragraph(analysis.get("summary", ""), styles["Body"]))
    story.append(Spacer(1, 6))

    diagnostics = analysis.get("diagnostics", {})
    for key, text in diagnostics.items():
        story.append(Paragraph(f"<b>{key.capitalize()}:</b> {text}", styles["Body"]))

    issues = analysis.get("issues", [])
    if issues:
        story.append(Paragraph("Issues", styles["SectionHeading"]))
        for issue in issues:
            story.append(Paragraph(f"&bull; {issue}", styles["Body"]))

    recommendations = analysis.get("recommendations", [])
    if recommendations:
        story.append(Paragraph("Recommendations", styles["SectionHeading"]))
        for rec in recommendations:
            story.append(Paragraph(f"&bull; {rec}", styles["Body"]))

    story.append(Paragraph("Per-Host Summary Statistics", styles["SectionHeading"]))
    for summary in summaries:
        story.append(Paragraph(f"<b>{summary.get('hostname', 'unknown')}</b>", styles["Body"]))
        story.append(_summary_table(summary))
        story.append(Spacer(1, 8))

    if process_summaries_by_host:
        story.append(Paragraph("Per-Host Process Summary Statistics", styles["SectionHeading"]))
        for host, process_summary in process_summaries_by_host.items():
            if not process_summary:
                continue
            story.append(Paragraph(f"<b>{host}</b>", styles["Body"]))
            story.append(_process_summary_table(process_summary))
            story.append(Spacer(1, 8))

    doc.build(story)
    buf.seek(0)
    return buf.read()
