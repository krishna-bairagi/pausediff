"""Terminal, SARIF 2.1.0, and zero-CDN HTML reporters for PauseDiff."""

from pausediff.report.html_report import render_diff_html, render_scan_html
from pausediff.report.sarif import diff_report_to_sarif, lint_report_to_sarif
from pausediff.report.terminal import (
    render_bench_summary,
    render_diff_report,
    render_lint_report,
    render_scan_report,
)

__all__ = [
    "diff_report_to_sarif",
    "lint_report_to_sarif",
    "render_bench_summary",
    "render_diff_html",
    "render_diff_report",
    "render_lint_report",
    "render_scan_html",
    "render_scan_report",
]
