"""Zero-CDN standalone HTML reports for PauseDiff diff and production scan results."""

from __future__ import annotations

import html

from pausediff.models import DiffReport, EpistemicVerdict, ScanReport


def render_diff_html(report: DiffReport) -> str:
    """Render standalone HTML diff report with mutually exclusive SAFE/UNSAFE/UNKNOWN/error banners (P1-18)."""
    title = html.escape(f"PauseDiff Report — {report.verdict.value}")
    diagnostics_html = ""
    if report.input_errors:
        items = "".join(f"<li>{html.escape(e)}</li>" for e in report.input_errors)
        diagnostics_html += f"<div class='banner error'><strong>Input / Parse Errors:</strong><ul>{items}</ul></div>"
    if report.unknown_reasons:
        items = "".join(f"<li>{html.escape(r)}</li>" for r in report.unknown_reasons)
        diagnostics_html += (
            f"<div class='banner warn'><strong>Uncertainty / Unmodeled Dynamics (UNKNOWN):</strong>"
            f"<ul>{items}</ul></div>"
        )

    rows: list[str] = []
    for f in report.findings:
        witness_html = ""
        if f.witness is not None:
            witness_html = (
                f"<pre>{html.escape(f.witness.explanation)}\n"
                f"state = {html.escape(str(f.witness.initial_state))}\n"
                f"persisted = {html.escape(str(f.witness.persisted_answers))}\n"
                f"v1_out = {html.escape(str(f.witness.v1_output))}\n"
                f"v2_out = {html.escape(str(f.witness.v2_output))}</pre>"
            )
        rows.append(
            "<tr>"
            f"<td><span class='badge {html.escape(f.severity.value.lower())}'>{html.escape(f.severity.value)}</span></td>"
            f"<td>{html.escape(f.kind.value)}</td>"
            f"<td>{html.escape(f.node_name or f.field_name or 'graph')}</td>"
            f"<td>{html.escape(f.message)}<br/><strong>Fix:</strong> {html.escape(f.recommendation)}{witness_html}</td>"
            "</tr>"
        )

    if rows:
        body_html = (
            "<table><thead><tr><th>Severity</th><th>Kind</th><th>Target</th><th>Details &amp; Witness</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    elif (
        report.verdict == EpistemicVerdict.SAFE
        and not report.input_errors
        and not report.unknown_reasons
    ):
        body_html = "<p class='clean'>DEPLOYMENT SAFE: No compatibility divergences detected.</p>"
    else:
        body_html = (
            "<p class='uncertain'>ANALYSIS INCOMPLETE / UNKNOWN: Cannot certify SAFE. "
            "Review the diagnostics above or drain in-flight threads before deploy.</p>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #020617; color: #e2e8f0; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 960px; margin: 0 auto; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 0.75rem; }}
  .badge.critical {{ background: #7f1d1d; color: #fecaca; }}
  .badge.high {{ background: #991b1b; color: #fee2e2; }}
  .badge.medium {{ background: #78350f; color: #fef3c7; }}
  .banner {{ padding: 12px 16px; border-radius: 8px; margin-top: 14px; font-size: 0.9rem; }}
  .banner.error {{ background: #450a0a; border: 1px solid #991b1b; color: #fecaca; }}
  .banner.warn {{ background: #451a03; border: 1px solid #b45309; color: #fde68a; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; background: #0f172a; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #1e293b; font-size: 0.88rem; vertical-align: top; }}
  th {{ background: #1e293b; }}
  pre {{ background: #020617; padding: 8px; border-radius: 6px; overflow-x: auto; font-size: 0.8rem; }}
  .clean {{ color: #4ade80; font-weight: 600; }}
  .uncertain {{ color: #fbbf24; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{title}</h1>
  <p><strong>v1:</strong> {html.escape(report.v1_path)} &rarr; <strong>v2:</strong> {html.escape(report.v2_path)} &middot; Replay cases evaluated: {report.replay_cases_evaluated}</p>
  {diagnostics_html}
  {body_html}
</div>
</body>
</html>
"""


def render_scan_html(report: ScanReport) -> str:
    """Render standalone HTML checkpoint scan report with namespace/checkpoint IDs and error banners (P1-18, P2-02)."""
    title = html.escape(f"PauseDiff Blast-Radius Scan — {report.verdict.value}")
    diagnostics_html = ""
    if report.input_errors:
        items = "".join(f"<li>{html.escape(e)}</li>" for e in report.input_errors)
        diagnostics_html += f"<div class='banner error'><strong>Input / Parse Errors:</strong><ul>{items}</ul></div>"
    if report.decode_errors:
        items = "".join(f"<li>{html.escape(e)}</li>" for e in report.decode_errors)
        diagnostics_html += f"<div class='banner error'><strong>Checkpoint Decode Errors:</strong><ul>{items}</ul></div>"

    rows: list[str] = []
    for t in report.threads:
        ns_label = t.checkpoint_ns or "root"
        rows.append(
            "<tr>"
            f"<td>{html.escape(t.thread_id)}</td>"
            f"<td>{html.escape(ns_label)}</td>"
            f"<td>{html.escape(t.checkpoint_id)}</td>"
            f"<td>{html.escape(', '.join(t.pending_nodes) or '-')}</td>"
            f"<td><strong>{html.escape(t.impact.value)}</strong></td>"
            f"<td>{html.escape(t.reason)}</td>"
            "</tr>"
        )

    if rows:
        body_html = (
            "<table><thead><tr><th>Thread ID</th><th>Namespace</th><th>Checkpoint ID</th>"
            "<th>Pending Nodes</th><th>Impact</th><th>Reason</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    elif (
        report.verdict == EpistemicVerdict.SAFE
        and not report.input_errors
        and not report.decode_errors
    ):
        body_html = (
            f"<p class='clean'>No incompatible suspended threads found "
            f"({report.completed_threads_skipped} completed thread(s) skipped).</p>"
        )
    else:
        body_html = (
            "<p class='uncertain'>SCAN INCOMPLETE / UNKNOWN: Unable to certify checkpoints SAFE. "
            "Inspect errors above.</p>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #020617; color: #e2e8f0; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 1040px; margin: 0 auto; }}
  .banner {{ padding: 12px 16px; border-radius: 8px; margin-top: 14px; font-size: 0.9rem; }}
  .banner.error {{ background: #450a0a; border: 1px solid #991b1b; color: #fecaca; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; background: #0f172a; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #1e293b; font-size: 0.88rem; }}
  th {{ background: #1e293b; }}
  .clean {{ color: #4ade80; font-weight: 600; }}
  .uncertain {{ color: #fbbf24; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{title}</h1>
  <p><strong>Checkpoint Store:</strong> {html.escape(report.checkpoint_source)} &middot; Suspended threads scanned: {report.total_threads} &middot; Completed skipped: {report.completed_threads_skipped}</p>
  {diagnostics_html}
  {body_html}
</div>
</body>
</html>
"""
