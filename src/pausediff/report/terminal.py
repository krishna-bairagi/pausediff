"""Rich terminal rendering with strict markup escaping for PauseDiff reports."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from pausediff.models import (
    BenchSummary,
    DiffReport,
    EpistemicVerdict,
    LintReport,
    ScanReport,
    Severity,
    ThreadImpactKind,
)


def _verdict_style(verdict: EpistemicVerdict) -> str:
    if verdict == EpistemicVerdict.SAFE:
        return "bold green"
    if verdict == EpistemicVerdict.UNSAFE:
        return "bold red"
    return "bold yellow"


def _sev_style(sev: Severity) -> str:
    if sev == Severity.CRITICAL:
        return "bold red"
    if sev == Severity.HIGH:
        return "red"
    if sev == Severity.MEDIUM:
        return "yellow"
    return "cyan"


def render_diff_report(report: DiffReport, console: Console | None = None) -> None:
    out = console if console is not None else Console()
    vstyle = _verdict_style(report.verdict)

    lines = [
        f"[bold]Verdict:[/bold] [{vstyle}]{escape(report.verdict.value)}[/{vstyle}]",
        f"[bold]v1 -> v2:[/bold] {escape(report.v1_path)} -> {escape(report.v2_path)}",
        (
            f"[bold]Surface Checks:[/bold] "
            f"State schema {'unchanged' if report.schema_unchanged else 'CHANGED'} | "
            f"Node names {'unchanged' if report.node_names_unchanged else 'CHANGED'} | "
            f"Interrupt counts {'unchanged' if report.interrupt_counts_unchanged else 'CHANGED'}"
        ),
        (
            f"[bold]Bounded Replay:[/bold] {report.replay_cases_evaluated} cases evaluated "
            f"(item bound={report.replay_bound_items}"
            f"{', TRUNCATED' if report.exploration_truncated else ''})"
        ),
    ]
    if report.input_errors:
        lines.append(
            "[bold red]Input / Parse Errors:[/bold red] "
            + "; ".join(escape(e) for e in report.input_errors[:4])
        )
    if report.unknown_reasons:
        lines.append(
            "[bold yellow]Unknown / Unmodeled Reasons:[/bold yellow] "
            + "; ".join(escape(r) for r in report.unknown_reasons[:4])
        )

    out.print(
        Panel("\n".join(lines), title="PauseDiff Deployment Compatibility", border_style="cyan")
    )

    if not report.findings:
        if report.verdict == EpistemicVerdict.SAFE:
            out.print("[bold green]DEPLOYMENT SAFE: zero replay divergences detected.[/bold green]")
        else:
            out.print(
                "[bold yellow]VERDICT UNKNOWN: manual review or thread draining required.[/bold yellow]"
            )
        return

    table = Table(title=f"Compatibility Findings ({len(report.findings)})", show_lines=True)
    table.add_column("Severity", width=10)
    table.add_column("Kind")
    table.add_column("Target")
    table.add_column("Details & Fix")

    for f in report.findings:
        target = f.node_name or f.field_name or "graph"
        detail = f"{escape(f.message)}\n[green]Fix:[/green] {escape(f.recommendation)}"
        if f.witness is not None:
            detail += (
                f"\n[cyan]Witness:[/cyan] state={escape(str(f.witness.initial_state))} "
                f"| persisted={escape(str(f.witness.persisted_answers))}"
            )
        table.add_row(
            f"[{_sev_style(f.severity)}]{escape(f.severity.value)}[/]",
            escape(f.kind.value),
            escape(target),
            detail,
        )
    out.print(table)


def render_scan_report(report: ScanReport, console: Console | None = None) -> None:
    out = console if console is not None else Console()
    vstyle = _verdict_style(report.verdict)

    counts_str = (
        ", ".join(
            f"{k.value}={v}"
            for k, v in sorted(report.impact_counts.items(), key=lambda kv: kv[0].value)
        )
        or "none"
    )
    out.print(
        Panel(
            (
                f"[bold]Verdict:[/bold] [{vstyle}]{escape(report.verdict.value)}[/{vstyle}]\n"
                f"[bold]Checkpoint Store:[/bold] {escape(report.checkpoint_source)}\n"
                f"[bold]Suspended Threads Scanned:[/bold] {report.total_threads} "
                f"(completed skipped={report.completed_threads_skipped})\n"
                f"[bold]Impact Breakdown:[/bold] {escape(counts_str)}"
            ),
            title="PauseDiff Production Checkpoint Blast-Radius Scan",
            border_style="cyan",
        )
    )
    if report.input_errors:
        for err in report.input_errors:
            out.print(f"[bold red]Input Error:[/bold red] {escape(err)}")
    if report.decode_errors:
        for err in report.decode_errors:
            out.print(f"[bold red]Decode Error:[/bold red] {escape(err)}")

    if report.threads:
        table = Table(title="Per-Thread Impact Classification", show_lines=True)
        table.add_column("Thread ID", style="bold")
        table.add_column("Namespace")
        table.add_column("Checkpoint")
        table.add_column("Pending Nodes")
        table.add_column("Impact")
        table.add_column("Reason")
        for t in report.threads:
            style = (
                "green"
                if t.impact == ThreadImpactKind.COMPATIBLE
                else ("yellow" if t.impact == ThreadImpactKind.UNKNOWN else "bold red")
            )
            table.add_row(
                escape(t.thread_id),
                escape(t.checkpoint_ns or "root"),
                escape(t.checkpoint_id),
                escape(", ".join(t.pending_nodes) or "-"),
                f"[{style}]{escape(t.impact.value)}[/]",
                escape(t.reason),
            )
        out.print(table)


def render_lint_report(report: LintReport, console: Console | None = None) -> None:
    out = console if console is not None else Console()
    if report.parse_errors:
        for err in report.parse_errors:
            out.print(f"[bold red]Parse Error:[/bold red] {escape(err)}")
    if not report.findings:
        if report.parse_errors:
            out.print(
                f"[bold yellow]Incomplete scan:[/bold yellow] {len(report.parse_errors)} "
                f"parse error(s) across {report.files_scanned} file(s)."
            )
            return
        out.print(
            f"[bold green]Clean:[/bold green] scanned {report.files_scanned} file(s), 0 replay traps found."
        )
        return

    table = Table(
        title=f"PauseDiff Replay-Determinism Lint ({len(report.findings)} finding(s))",
        show_lines=True,
    )
    table.add_column("Rule", width=8)
    table.add_column("Severity", width=10)
    table.add_column("Location")
    table.add_column("Message & Suggestion")
    for f in report.findings:
        # P2-02: Display 1-based columns matching SARIF & editor conventions
        table.add_row(
            escape(f.rule_id.value),
            f"[{_sev_style(f.severity)}]{escape(f.severity.value)}[/]",
            f"{escape(f.file_path)}:{f.line}:{f.column + 1}",
            f"{escape(f.message)}\n[green]Fix:[/green] {escape(f.suggestion)}",
        )
    out.print(table)


def render_bench_summary(summary: BenchSummary, console: Console | None = None) -> None:
    out = console if console is not None else Console()
    table = Table(title="PauseDiffBench Verification Suite", show_lines=False)
    table.add_column("Case ID", style="bold")
    table.add_column("Category")
    table.add_column("Expected")
    table.add_column("Actual")
    table.add_column("Result", justify="center")

    for r in summary.results:
        badge = "[bold green]PASS[/bold green]" if r.passed else "[bold red]FAIL[/bold red]"
        exp = f"{r.expected_verdict.value} ({','.join(r.expected_kinds) or 'clean'})"
        act = f"{r.actual_verdict.value} ({','.join(r.actual_kinds) or 'clean'})"
        table.add_row(escape(r.case_id), escape(r.category), escape(exp), escape(act), badge)
    out.print(table)
    out.print(
        Panel(
            (
                f"[bold]Passed:[/bold] {summary.passed_cases}/{summary.total_cases} "
                f"(Exact-Set Accuracy: {summary.exact_set_accuracy * 100:.1f}%)\n"
                f"[bold]Case Recall:[/bold] {summary.recall * 100:.1f}% "
                f"({summary.true_positives}/{summary.positive_cases} positive cases, "
                f"{summary.finding_hits}/{summary.finding_total} findings) | "
                f"[bold]FPR:[/bold] {summary.false_positive_rate * 100:.1f}% "
                f"({summary.false_positives}/{summary.negative_cases}) | "
                f"[bold]Honest UNKNOWN:[/bold] {summary.unknown_accurate}/{summary.unknown_cases}\n"
                f"[bold]Total Runtime:[/bold] {summary.total_duration_ms:.1f} ms (CPU-only, 0 LLMs)"
            ),
            title="PauseDiffBench Summary",
            border_style="green" if summary.passed_cases == summary.total_cases else "red",
        )
    )
