"""Typer CLI for PauseDiff (`pausediff` / `pd`).

Exit code contract:
  - 0: SAFE / clean
  - 1: UNSAFE / compatibility violations or lint findings exceeding threshold
  - 2: Usage, parse, input, or I/O error (strict precedence over SAFE / UNKNOWN!)
  - 3: UNKNOWN verdict when `--strict-unknown` is enabled
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unicodedata
from pathlib import Path

import typer
from rich.console import Console

from pausediff.bench.suite import run_benchmark
from pausediff.checkpoint.sqlite_scanner import scan_checkpoints
from pausediff.demo import render_demo, run_demo
from pausediff.diff.automata import diff_workflow_files
from pausediff.diff.replay_oracle import generate_reproducer_script
from pausediff.ir.workflow_compiler import compile_workflow_file
from pausediff.lint.replay_linter import iter_python_files, lint_paths
from pausediff.models import EpistemicVerdict
from pausediff.report.html_report import render_diff_html, render_scan_html
from pausediff.report.sarif import diff_report_to_sarif, lint_report_to_sarif
from pausediff.report.terminal import (
    render_bench_summary,
    render_diff_report,
    render_lint_report,
    render_scan_report,
)

# Claude P1-9: disable local-variable dumps in crash tracebacks so checkpoint state/PII never leaks!
app = typer.Typer(
    name="pausediff",
    help=(
        "Zero-LLM backward-compatibility and semantic-replay verifier for durable AI agents "
        "and LangGraph checkpoints."
    ),
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
_console = Console()
_err_console = Console(stderr=True)


def _norm_path_key(p: Path) -> str:
    return unicodedata.normalize("NFC", os.path.normcase(str(p.resolve()))).casefold()


def _paths_collide(a: Path, b: Path) -> bool:
    if a.exists() and b.exists():
        try:
            return os.path.samefile(a, b)
        except OSError:
            pass
    return _norm_path_key(a) == _norm_path_key(b)


def _validate_outputs(
    outputs: list[Path | None], protected_inputs: list[Path] | None = None
) -> None:
    concrete = [p for p in outputs if p is not None]
    for i, p in enumerate(concrete):
        if p.exists() and p.is_dir():
            raise typer.BadParameter(f"Output path is a directory: {p}")
        for q in concrete[i + 1 :]:
            if _paths_collide(p, q):
                raise typer.BadParameter(f"Multiple output flags target the same file: {p}")
        if protected_inputs:
            for inp in protected_inputs:
                if _paths_collide(p, inp):
                    raise typer.BadParameter(
                        f"Refusing to overwrite input file with output path: {p}"
                    )


def _atomic_write_text(path: Path, content: str, *, default_mode: int = 0o600) -> None:
    """Atomically write output text; defaults to 0o600 so checkpoint reports aren't world-readable."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else default_mode
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
            os.chmod(tmp_path, mode)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
    except OSError as exc:
        _err_console.print(f"[red]Failed to write output file {path}: {exc}[/red]")
        raise typer.Exit(code=2) from exc


def _resolve_lint_targets(paths: list[Path], *, allow_empty: bool = False) -> list[Path]:
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise typer.BadParameter(f"Path(s) not found: {', '.join(str(m) for m in missing)}")
    non_py = [p for p in paths if p.is_file() and p.suffix != ".py"]
    if non_py:
        raise typer.BadParameter(
            f"Unsupported non-Python file target(s): {', '.join(str(f) for f in non_py)}"
        )
    resolved = iter_python_files(paths)
    if not resolved and not allow_empty:
        raise typer.BadParameter(
            "No Python (.py) files found under target path(s). Pass --allow-empty to permit 0-file scans."
        )
    return resolved


@app.command()
def demo() -> None:
    """Run the zero-LLM PauseDiff showcase reproducing the $25/$2,500 approval swap (<1s)."""
    result = run_demo()
    render_demo(result, _console)


@app.command()
def diff(
    v1: Path = typer.Argument(..., help="Path to old (deployed) workflow Python file."),
    v2: Path = typer.Argument(..., help="Path to new (candidate) workflow Python file."),
    bound_items: int = typer.Option(
        3, "--bound-items", min=1, max=6, help="Maximum list items explored in bounded replay."
    ),
    strict_unknown: bool = typer.Option(
        False, "--strict-unknown", help="Exit with code 3 when verdict is UNKNOWN."
    ),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write DiffReport JSON."),
    sarif_out: Path | None = typer.Option(None, "--sarif-out", help="Write SARIF 2.1.0 report."),
    html_out: Path | None = typer.Option(None, "--html-out", help="Write zero-CDN HTML report."),
    repro_out: Path | None = typer.Option(
        None, "--repro-out", help="Write standalone zero-pausediff Python witness playback script."
    ),
) -> None:
    """Verify backward-compatibility of deploying v2 over suspended v1 agent checkpoints."""
    for p in (v1, v2):
        if not p.is_file():
            raise typer.BadParameter(f"Workflow file not found: {p}")
    _validate_outputs([json_out, sarif_out, html_out, repro_out], protected_inputs=[v1, v2])

    try:
        report = diff_workflow_files(v1, v2, bound_items=bound_items)
    except Exception as exc:
        _err_console.print(f"[red]Failed to analyze workflows: {type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    render_diff_report(report, _console)

    if json_out is not None:
        _atomic_write_text(json_out, report.model_dump_json(indent=2) + "\n")
    if sarif_out is not None:
        _atomic_write_text(sarif_out, json.dumps(diff_report_to_sarif(report), indent=2) + "\n")
    if html_out is not None:
        _atomic_write_text(html_out, render_diff_html(report))
    if repro_out is not None:
        witness = next((f.witness for f in report.findings if f.witness is not None), None)
        if witness is not None:
            _atomic_write_text(repro_out, generate_reproducer_script(witness, str(v1), str(v2)))
        else:
            # P2-01: Explicitly report that no witness was produced rather than leaving silent state
            _err_console.print(
                f"[yellow]Notice: no replay witness produced; `{repro_out}` was not modified.[/yellow]"
            )

    # P0-28: Input/parse errors ALWAYS take strict precedence -> exit 2!
    if report.input_errors:
        raise typer.Exit(code=2)
    if report.verdict == EpistemicVerdict.UNSAFE:
        raise typer.Exit(code=1)
    if report.verdict == EpistemicVerdict.UNKNOWN and strict_unknown:
        raise typer.Exit(code=3)


@app.command()
def scan(
    checkpoints: Path = typer.Argument(
        ..., help="Read-only LangGraph SqliteSaver (.sqlite/.db) or JSON/JSONL checkpoint export."
    ),
    v1: Path = typer.Option(..., "--v1", help="Old (deployed) workflow Python file."),
    v2: Path = typer.Option(..., "--v2", help="New (candidate) workflow Python file."),
    strict_unknown: bool = typer.Option(
        False, "--strict-unknown", help="Exit with code 3 if any thread is UNKNOWN."
    ),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write ScanReport JSON."),
    html_out: Path | None = typer.Option(None, "--html-out", help="Write zero-CDN HTML report."),
) -> None:
    """Offline read-only blast-radius scan across suspended production checkpoint threads."""
    for p in (checkpoints, v1, v2):
        if not p.is_file():
            raise typer.BadParameter(f"File not found: {p}")
    _validate_outputs([json_out, html_out], protected_inputs=[checkpoints, v1, v2])

    try:
        ir1 = compile_workflow_file(v1)
        ir2 = compile_workflow_file(v2)
        report = scan_checkpoints(checkpoints, ir1, ir2)
    except Exception as exc:
        _err_console.print(f"[red]Failed to scan checkpoints: {type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    render_scan_report(report, _console)

    if json_out is not None:
        _atomic_write_text(json_out, report.model_dump_json(indent=2) + "\n")
    if html_out is not None:
        _atomic_write_text(html_out, render_scan_html(report))

    # P0-28 & Claude P0-3: Parse errors or unreadable checkpoint DB/JSON -> exit 2!
    if report.input_errors:
        raise typer.Exit(code=2)
    if report.decode_errors and report.total_threads == 0:
        raise typer.Exit(code=2)
    if report.verdict == EpistemicVerdict.UNSAFE:
        raise typer.Exit(code=1)
    if report.verdict == EpistemicVerdict.UNKNOWN and strict_unknown:
        raise typer.Exit(code=3)


@app.command()
def lint(
    paths: list[Path] = typer.Argument(..., help="Python files or directories to scan."),
    allow_empty: bool = typer.Option(False, "--allow-empty", help="Permit 0-file scans."),
    sarif_out: Path | None = typer.Option(None, "--sarif-out", help="Write SARIF 2.1.0 report."),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write LintReport JSON."),
) -> None:
    """Static non-executing Python AST linter for replay-determinism & reducer traps."""
    resolved = _resolve_lint_targets(paths, allow_empty=allow_empty)
    _validate_outputs([json_out, sarif_out], protected_inputs=resolved)

    report = lint_paths(resolved)
    render_lint_report(report, _console)

    if json_out is not None:
        _atomic_write_text(json_out, report.model_dump_json(indent=2) + "\n")
    if sarif_out is not None:
        _atomic_write_text(sarif_out, json.dumps(lint_report_to_sarif(report), indent=2) + "\n")

    if report.parse_errors:
        raise typer.Exit(code=2)
    if report.findings:
        raise typer.Exit(code=1)


@app.command()
def check(
    paths: list[Path] = typer.Argument(..., help="Python files or directories for CI gate."),
    max_findings: int = typer.Option(
        0, "--max-findings", min=0, help="Maximum permitted replay-determinism lint findings."
    ),
    allow_empty: bool = typer.Option(False, "--allow-empty", help="Permit 0-file scans."),
    sarif_out: Path | None = typer.Option(None, "--sarif-out", help="Write SARIF 2.1.0 report."),
) -> None:
    """CI regression gate failing with non-zero exit code if replay traps exceed threshold."""
    resolved = _resolve_lint_targets(paths, allow_empty=allow_empty)
    _validate_outputs([sarif_out], protected_inputs=resolved)

    report = lint_paths(resolved)
    render_lint_report(report, _console)

    if sarif_out is not None:
        _atomic_write_text(sarif_out, json.dumps(lint_report_to_sarif(report), indent=2) + "\n")

    if report.parse_errors:
        _err_console.print(f"[red]Failed with {len(report.parse_errors)} parse error(s).[/red]")
        raise typer.Exit(code=2)
    if len(report.findings) > max_findings:
        _err_console.print(
            f"[red]CI Gate Failed: {len(report.findings)} finding(s) > max {max_findings}.[/red]"
        )
        raise typer.Exit(code=1)


@app.command()
def bench(
    json_out: Path | None = typer.Option(None, "--json-out", help="Write BenchSummary JSON."),
) -> None:
    """Run the 28-case zero-LLM PauseDiffBench verification suite."""
    _validate_outputs([json_out])
    summary = run_benchmark()
    render_bench_summary(summary, _console)
    if json_out is not None:
        _atomic_write_text(json_out, summary.model_dump_json(indent=2) + "\n")
    if summary.passed_cases != summary.total_cases:
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
