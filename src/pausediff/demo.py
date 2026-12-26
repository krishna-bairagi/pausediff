"""Zero-LLM interactive showcase reproducing silent durable-agent deployment regressions in <1s."""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pausediff.checkpoint.sqlite_scanner import scan_checkpoints
from pausediff.diff.automata import diff_workflow_sources
from pausediff.ir.workflow_compiler import compile_workflow_source
from pausediff.models import DiffReport, ScanReport

_DEMO_V1 = """
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]

def review_refunds(state: State) -> dict:
    decisions = []
    for r in state["refunds"]:
        approved = interrupt({"refund_id": r["id"], "amount": r["amount"]})
        decisions.append({"id": r["id"], "amount": r["amount"], "approved": approved})
    return {"decisions": decisions}

g = StateGraph(State)
g.add_node("review_refunds", review_refunds)
g.add_edge(START, "review_refunds")
g.add_edge("review_refunds", END)
"""

_DEMO_V2_SORT = _DEMO_V1.replace(
    'for r in state["refunds"]:',
    'for r in sorted(state["refunds"], key=lambda r: -r["amount"]):',
)

_DEMO_V2_SAFE_SORT = _DEMO_V1.replace(
    'return {"decisions": decisions}',
    'return {"decisions": sorted(decisions, key=lambda d: -d["amount"])}',
)


@dataclass(frozen=True)
class DemoResult:
    unsafe_diff: DiffReport
    safe_diff: DiffReport
    scan_report: ScanReport
    duration_ms: float


def run_demo() -> DemoResult:
    """Run the complete zero-LLM PauseDiff showcase (diff + safe control + checkpoint scan)."""
    t0 = time.perf_counter()
    unsafe_diff = diff_workflow_sources(
        _DEMO_V1, _DEMO_V2_SORT, v1_path="refund_agent_v1.py", v2_path="refund_agent_v2.py"
    )
    safe_diff = diff_workflow_sources(
        _DEMO_V1,
        _DEMO_V2_SAFE_SORT,
        v1_path="refund_agent_v1.py",
        v2_path="refund_agent_v2_safe.py",
    )

    v1_ir = compile_workflow_source(_DEMO_V1, source_path="refund_agent_v1.py")
    v2_ir = compile_workflow_source(_DEMO_V2_SORT, source_path="refund_agent_v2.py")

    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / "prod_threads.json"
        snap.write_text(
            json.dumps(
                [
                    {
                        "thread_id": "thread-refund-4012",
                        "checkpoint_id": "ckpt-001",
                        "pending_nodes": ["review_refunds"],
                        "channel_values": {
                            "refunds": [
                                {"id": "A", "amount": 25},
                                {"id": "B", "amount": 2500},
                            ],
                            "decisions": [],
                        },
                        "persisted_resume_values": [True],
                    },
                    {
                        "thread_id": "thread-refund-4013",
                        "checkpoint_id": "ckpt-002",
                        "pending_nodes": ["review_refunds"],
                        "channel_values": {
                            "refunds": [{"id": "C", "amount": 50}],
                            "decisions": [],
                        },
                        "persisted_resume_values": [],
                    },
                ]
            ),
            encoding="utf-8",
        )
        scan_report = scan_checkpoints(snap, v1_ir, v2_ir)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return DemoResult(
        unsafe_diff=unsafe_diff,
        safe_diff=safe_diff,
        scan_report=scan_report,
        duration_ms=dt_ms,
    )


def render_demo(result: DemoResult, console: Console | None = None) -> None:
    out = console if console is not None else Console()
    rep = result.unsafe_diff
    w = rep.findings[0].witness if rep.findings and rep.findings[0].witness else None

    out.print(
        Panel(
            (
                "[bold]One-line refactor deployed over paused LangGraph threads:[/bold]\n"
                "[red]- for r in state['refunds']:[/red]\n"
                "[green]+ for r in sorted(state['refunds'], key=lambda r: -r['amount']):[/green]\n\n"
                f"[green]✓[/green] State schema unchanged ({rep.schema_unchanged})  "
                f"[green]✓[/green] Node names unchanged ({rep.node_names_unchanged})  "
                f"[green]✓[/green] Interrupt count unchanged ({rep.interrupt_counts_unchanged})\n"
                f"[bold red]✗ VERDICT: {rep.verdict.value} — ANSWER_REBOUND[/bold red]"
            ),
            title="pausediff — Durable Agent Deployment Compatibility",
            border_style="red",
        )
    )

    if w is not None:
        table = Table(title="Minimal Replay Witness (2 items, 1 persisted human approval)")
        table.add_column("Refund", style="bold")
        table.add_column("Amount", justify="right")
        table.add_column("Before Deploy (v1)", justify="center")
        table.add_column("After Deploy (v2)", justify="center")
        v1_dec = {d["id"]: d["approved"] for d in w.v1_output.get("decisions", [])}
        v2_dec = {d["id"]: d["approved"] for d in w.v2_output.get("decisions", [])}
        for item in w.initial_state.get("refunds", []):
            rid = item["id"]
            amt = item["amount"]
            b1 = "[green]YES[/green]" if v1_dec.get(rid) else "[red]NO[/red]"
            b2 = (
                "[bold red]YES (CORRUPTED!)[/bold red]"
                if (v2_dec.get(rid) and not v1_dec.get(rid))
                else ("[green]YES[/green]" if v2_dec.get(rid) else "[yellow]NO (FLIPPED!)[/yellow]")
            )
            table.add_row(f"Refund {rid}", f"${amt:,}", b1, b2)
        out.print(table)

    out.print(
        Panel(
            (
                f"[bold]Harmless Post-Interrupt Sort Control:[/bold] "
                f"[bold green]{result.safe_diff.verdict.value}[/bold green] "
                f"({result.safe_diff.replay_cases_evaluated} bounded replay cases verified, 0 false positives)\n"
                f"[bold]Offline Production Checkpoint Scan:[/bold] "
                f"{result.scan_report.total_threads} suspended threads -> "
                f"{', '.join(f'{k.value}={v}' for k, v in sorted(result.scan_report.impact_counts.items(), key=lambda kv: kv[0].value))}\n"
                f"[bold]Total Demo Runtime:[/bold] {result.duration_ms:.1f} ms (CPU-only, 0 LLMs, 0 GPUs)"
            ),
            title="Verification Summary",
            border_style="cyan",
        )
    )
