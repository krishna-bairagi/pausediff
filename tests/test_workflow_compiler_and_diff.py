"""Unit tests for Engine 1 AST compiler, Engine 2 automata, and Engine 3 symbolic replay."""

from __future__ import annotations

from pathlib import Path

from pausediff.diff.automata import diff_workflow_files, diff_workflow_sources
from pausediff.diff.replay_oracle import generate_reproducer_script
from pausediff.ir.workflow_compiler import compile_workflow_file, compile_workflow_source
from pausediff.models import EpistemicVerdict, FindingKind


def test_workflow_compiler_never_executes_user_code(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    evil = tmp_path / "evil_workflow.py"
    evil.write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('PWNED')\n"
        "raise SystemExit(99)\n",
        encoding="utf-8",
    )
    ir = compile_workflow_file(evil)
    assert not marker.exists()
    assert ir.parse_errors == []


def test_compiler_extracts_command_send_and_misplaced_reducer() -> None:
    src = """
import operator
from typing import Annotated, Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send

class State(TypedDict):
    logs: Annotated[list[str], operator.add, "trailing doc breaks LangGraph reducer"]
    ok: bool

def router(state: State) -> Command[Literal["worker", "__end__"]]:
    if state["ok"]:
        return Command(goto="worker", update={"logs": ["routed"]})
    return Command(goto="__end__")

def fanout(state: State) -> list:
    return [Send("worker", {"item": 1})]

def worker(state: State) -> dict:
    return {"logs": ["done"]}

g = StateGraph(State)
g.add_node("router", router)
g.add_node("fanout", fanout)
g.add_node("worker", worker)
"""
    ir = compile_workflow_source(src)
    assert ir.state_fields["logs"].misplaced_reducer is True
    assert ir.state_fields["logs"].misplaced_reducer_name == "operator.add"
    assert set(ir.nodes["router"].command_goto_targets) == {"worker", "__end__"}
    assert ir.nodes["fanout"].send_targets == ["worker"]


def test_reproducer_script_is_valid_standalone_python() -> None:
    v1 = """
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]
def review(state: State) -> dict:
    out = []
    for r in state["refunds"]:
        ok = interrupt({"id": r["id"], "amount": r["amount"]})
        out.append({"id": r["id"], "ok": ok})
    return {"decisions": out}
g = StateGraph(State)
g.add_node("review", review)
"""
    v2 = v1.replace(
        'for r in state["refunds"]:',
        'for r in sorted(state["refunds"], key=lambda r: -r["amount"]):',
    )
    rep = diff_workflow_sources(v1, v2)
    assert rep.verdict == EpistemicVerdict.UNSAFE
    assert rep.finding_kinds == {FindingKind.ANSWER_REBOUND}
    w = rep.findings[0].witness
    assert w is not None
    script = generate_reproducer_script(w, "v1.py", "v2.py")
    assert "pausediff" not in script.split('"""', 2)[2]
    assert "CONFIRMED: Silent semantic divergence" in script
    compile(script, "<repro>", "exec")


def test_diff_workflow_files_boundary_threshold_off_by_one(tmp_path: Path) -> None:
    f1 = tmp_path / "v1.py"
    f2 = tmp_path / "v2.py"
    base = """
from typing import TypedDict
from langgraph.graph import StateGraph
from langgraph.types import interrupt
class State(TypedDict):
    amount: int
    ok: bool
def gate(state: State) -> dict:
    if state["amount"] > 100:
        _ = interrupt({"step": "escalate"})
    ok = interrupt({"step": "approve"})
    return {"ok": ok}
g = StateGraph(State)
g.add_node("gate", gate)
"""
    f1.write_text(base, encoding="utf-8")
    f2.write_text(base.replace("> 100", ">= 100"), encoding="utf-8")
    rep = diff_workflow_files(f1, f2)
    assert rep.verdict == EpistemicVerdict.UNSAFE
    assert rep.finding_kinds == {FindingKind.ANSWER_REBOUND}
