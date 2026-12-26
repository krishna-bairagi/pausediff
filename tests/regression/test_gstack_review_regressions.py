"""Comprehensive regression suite covering every P0/P1/P2 finding from gstack /review & /test-audit."""

from __future__ import annotations

import json
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.func import task
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from typer.testing import CliRunner

from pausediff.bench.suite import _build_cases, run_benchmark
from pausediff.checkpoint.sqlite_scanner import (
    load_json_checkpoints,
    load_sqlite_checkpoints,
    scan_checkpoints,
)
from pausediff.cli import app
from pausediff.diff.automata import diff_workflow_sources
from pausediff.diff.replay_oracle import generate_reproducer_script
from pausediff.ir.workflow_compiler import compile_workflow_source
from pausediff.lint.replay_linter import lint_source
from pausediff.models import (
    EpistemicVerdict,
    FindingKind,
    LintRuleId,
    ThreadImpactKind,
)
from pausediff.report.sarif import diff_report_to_sarif

_RUNNER = CliRunner()


# =============================================================================
# 1. Compiler & Structural Compatibility Regressions (P0-01 .. P0-08, P1-01 .. P1-04)
# =============================================================================


def test_p0_01_aliased_interrupt_detected() -> None:
    v1 = """
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt as ask

def review(s):
    ask("Approve refund?")
    ask("Delete account?")
    return {}

g = StateGraph(dict)
g.add_node("review", review)
g.add_edge(START, "review")
g.add_edge("review", END)
"""
    v2 = v1.replace(
        '    ask("Approve refund?")\n    ask("Delete account?")',
        '    ask("Delete account?")\n    ask("Approve refund?")',
    )
    rep = diff_workflow_sources(v1, v2)
    assert rep.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.ANSWER_REBOUND in rep.finding_kinds


def test_p0_02_helper_hiding_interrupt_never_safe() -> None:
    v1 = """
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

def helper(s):
    return interrupt("A")

def review(s):
    return helper(s)

g = StateGraph(dict)
g.add_node("review", review)
"""
    v2 = v1.replace('interrupt("A")', 'interrupt("B")')
    rep = diff_workflow_sources(v1, v2)
    assert rep.verdict != EpistemicVerdict.SAFE


def test_p0_03_nested_function_does_not_overwrite_top_level_node() -> None:
    v1 = """
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

def review(s):
    return {"x": interrupt("A")}

def unrelated_factory():
    def review(s):
        return {}

g = StateGraph(dict)
g.add_node("review", review)
"""
    v2 = v1.replace('interrupt("A")', 'interrupt("B")')
    rep = diff_workflow_sources(v1, v2)
    assert rep.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.ANSWER_REBOUND in rep.finding_kinds


def test_p0_04_multiple_stategraphs_never_silently_merge_to_safe() -> None:
    v1 = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt

def first(s):
    return {"a": interrupt("A")}

def second(s):
    return {}

g = StateGraph(dict)
g.add_node("review", first)

h = StateGraph(dict)
h.add_node("review", second)
"""
    v2 = v1.replace('interrupt("A")', 'interrupt("B")')
    rep = diff_workflow_sources(v1, v2)
    assert rep.verdict != EpistemicVerdict.SAFE


def test_p0_05_keyword_and_fluent_graph_registration() -> None:
    v1 = """
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

def review(s):
    return {"ok": interrupt("A")}

def other(s):
    return {}

g = StateGraph(dict).add_node(node="review", action=review).add_node(other)
g.add_edge(START, "review").add_edge("review", "other").add_edge("other", END)
"""
    v2 = v1.replace('interrupt("A")', 'interrupt("B")')
    rep = diff_workflow_sources(v1, v2)
    assert rep.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.ANSWER_REBOUND in rep.finding_kinds


def test_p0_06_edge_validation_and_edge_change() -> None:
    v1 = """
from langgraph.graph import StateGraph, START, END

def review(s): return {}
def apply(s): return {}
def audit(s): return {}

g = StateGraph(dict)
g.add_node("review", review)
g.add_node("apply", apply)
g.add_node("audit", audit)
g.add_edge(START, "review")
g.add_edge("review", "apply")
"""
    v2_missing = """
from langgraph.graph import StateGraph, START, END

def review(s): return {}
def apply(s): return {}
def audit(s): return {}

g = StateGraph(dict)
g.add_node("review", review)
g.add_node("apply", apply)
g.add_node("audit", audit)
g.add_edge(START, "review")
g.add_edge("review", "missing")
"""
    rep_missing = diff_workflow_sources(v1, v2_missing)
    assert rep_missing.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.MISSING_EDGE_TARGET in rep_missing.finding_kinds

    v2_changed = v1.replace('g.add_edge("review", "apply")', 'g.add_edge("review", "audit")')
    rep_changed = diff_workflow_sources(v1, v2_changed)
    assert rep_changed.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.EDGE_CHANGED in rep_changed.finding_kinds


def test_p0_07_and_p1_02_schema_type_drift_optional_typeddict_pydantic_and_safe_get() -> None:
    # Type change int -> str
    v1_type = """
from typing import TypedDict
from langgraph.graph import StateGraph

class State(TypedDict):
    amount: int

def review(s: State): return {"amount": s["amount"]}
g = StateGraph(State); g.add_node("review", review)
"""
    v2_type = v1_type.replace("amount: int", "amount: str")
    rep_type = diff_workflow_sources(v1_type, v2_type)
    assert rep_type.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.SCHEMA_DRIFT in rep_type.finding_kinds

    # TypedDict new `Optional[str]` read via s["currency"] IS required key -> SCHEMA_DRIFT
    v2_opt_hard = """
from typing import Optional, TypedDict
from langgraph.graph import StateGraph

class State(TypedDict):
    amount: int
    currency: Optional[str]

def review(s: State): return {"amount": s["amount"], "currency": s["currency"]}
g = StateGraph(State); g.add_node("review", review)
"""
    rep_opt_hard = diff_workflow_sources(v1_type, v2_opt_hard)
    assert rep_opt_hard.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.SCHEMA_DRIFT in rep_opt_hard.finding_kinds

    # P1-02: TypedDict new field read safely via s.get("currency", "USD") -> SAFE!
    v2_soft_get = """
from typing import TypedDict
from langgraph.graph import StateGraph

class State(TypedDict):
    amount: int
    currency: str

def review(s: State): return {"amount": s["amount"], "currency": s.get("currency", "USD")}
g = StateGraph(State); g.add_node("review", review)
"""
    rep_soft = diff_workflow_sources(v1_type, v2_soft_get)
    assert rep_soft.verdict == EpistemicVerdict.SAFE

    # Pydantic BaseModel new required field without default -> SCHEMA_DRIFT even with NO reader!
    v1_pyd = """
from pydantic import BaseModel
from langgraph.graph import StateGraph

class State(BaseModel):
    amount: int = 0

def review(s: State): return {}
g = StateGraph(State); g.add_node("review", review)
"""
    v2_pyd = """
from pydantic import BaseModel
from langgraph.graph import StateGraph

class State(BaseModel):
    amount: int = 0
    currency: str

def review(s: State): return {}
g = StateGraph(State); g.add_node("review", review)
"""
    rep_pyd = diff_workflow_sources(v1_pyd, v2_pyd)
    assert rep_pyd.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.SCHEMA_DRIFT in rep_pyd.finding_kinds


def test_p0_08_lambda_reducer_change_and_custom_reducer_drop() -> None:
    v1_lam = """
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph

class State(TypedDict):
    events: Annotated[list[str], lambda a, b: a + b]

def review(s: State): return {}
g = StateGraph(State); g.add_node("review", review)
"""
    v2_lam = v1_lam.replace("lambda a, b: a + b", "lambda a, b: b")
    rep_lam = diff_workflow_sources(v1_lam, v2_lam)
    assert rep_lam.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.SCHEMA_DRIFT in rep_lam.finding_kinds

    v1_custom = """
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph

def accumulate(a, b): return a + b

class State(TypedDict):
    events: Annotated[list[str], accumulate]

def review(s: State): return {}
g = StateGraph(State); g.add_node("review", review)
"""
    v2_custom = v1_custom.replace("Annotated[list[str], accumulate]", "list[str]")
    rep_custom = diff_workflow_sources(v1_custom, v2_custom)
    assert rep_custom.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.REDUCER_DROPPED in rep_custom.finding_kinds


def test_claude_pass1_comprehensions_receiver_purity_and_parse_short_circuit() -> None:
    # Comprehension reorder
    v1_comp = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt

def review(s):
    return {"ans": [interrupt(q) for q in ["a", "b"]]}

g = StateGraph(dict); g.add_node("review", review)
"""
    v2_comp = v1_comp.replace('["a", "b"]', '["b", "a"]')
    rep_comp = diff_workflow_sources(v1_comp, v2_comp)
    assert rep_comp.verdict == EpistemicVerdict.UNSAFE
    assert FindingKind.ANSWER_REBOUND in rep_comp.finding_kinds

    # Receiver-aware purity: db.get("pending") before interrupt MUST be UNKNOWN!
    v1_db = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt

def review(s):
    for q in db.get("pending"):
        interrupt(q)
    return {}

g = StateGraph(dict); g.add_node("review", review)
"""
    rep_db = diff_workflow_sources(v1_db, v1_db)
    assert rep_db.verdict == EpistemicVerdict.UNKNOWN

    # P1-04: Invalid v2 syntax -> UNKNOWN with input_errors, ZERO fabricated MISSING_NODE!
    rep_bad = diff_workflow_sources(v1_comp, "def broken(:\n")
    assert rep_bad.verdict == EpistemicVerdict.UNKNOWN
    assert rep_bad.input_errors
    assert FindingKind.MISSING_NODE not in rep_bad.finding_kinds


# =============================================================================
# 2. Replay Oracle Regressions (P0-09 .. P0-18, P0-30, P1-06 .. P1-08, P1-16 .. P1-17)
# =============================================================================


@pytest.mark.parametrize(
    ("v1", "v2"),
    [
        # P0-09: False first answer branch
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    if not interrupt("Q"): interrupt("A")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    if not interrupt("Q"): interrupt("B")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-10: Sort by item["id"]
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    for x in s["items"]: interrupt(x["id"])\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    for x in sorted(s["items"], key=lambda i: i["id"]): interrupt(x["id"])\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-12a: String literal else branch
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    if s.get("mode") == "hold": interrupt("Q")\n    else: interrupt("A")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    if s.get("mode") == "hold": interrupt("Q")\n    else: interrupt("B")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-12b: Float threshold 0.5 (>= vs >, and > vs >= with downstream interrupt)
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    if s["amount"] >= 0.5: interrupt("A")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    if s["amount"] > 0.5: interrupt("A")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    if s["amount"] > 0.5: interrupt("A")\n    interrupt("B")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    if s["amount"] >= 0.5: interrupt("A")\n    interrupt("B")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-13: Swapped answer destinations on identical prompts
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    a = interrupt("Approve?")\n    b = interrupt("Approve?")\n    return {"refund": a, "delete": b}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    a = interrupt("Approve?")\n    b = interrupt("Approve?")\n    return {"refund": b, "delete": a}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-14: Dict literal evaluation order (key before value)
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    return {interrupt("K"): interrupt("V")}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    v = interrupt("V")\n    k = interrupt("K")\n    return {k: v}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-15a: Formatted value spec
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s): return {"x": interrupt(f"{12:03d}")}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s): return {"x": interrupt(f"{12:04d}")}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-15b: In-place list += aliasing
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    a = []\n    b = a\n    a += [1]\n    return {"x": interrupt(b)}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    a = []\n    b = a\n    a = a + [1]\n    return {"x": interrupt(b)}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-15c: **kwargs expansion on @task
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.func import task\nfrom langgraph.types import interrupt\n"
            '@task\ndef fetch(x, region="us"): return x\n'
            'def n(s):\n    r = fetch(1, **{"region": "us"}).result()\n    return {"ok": interrupt("go"), "r": r}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.func import task\nfrom langgraph.types import interrupt\n"
            '@task\ndef fetch(x, region="us"): return x\n'
            'def n(s):\n    r = fetch(1, **{"region": "eu"}).result()\n    return {"ok": interrupt("go"), "r": r}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-17: False-valued @task result unlocks branch
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.func import task\nfrom langgraph.types import interrupt\n"
            "@task\ndef flag(): return False\n"
            'def n(s):\n    if not flag().result(): interrupt("A")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.func import task\nfrom langgraph.types import interrupt\n"
            "@task\ndef flag(): return False\n"
            'def n(s):\n    if not flag().result(): interrupt("B")\n    return {}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P0-18: response_schema change
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    _ = interrupt("one", response_schema=str)\n    return {"x": interrupt("next")}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s):\n    _ = interrupt("one", response_schema=int)\n    return {"x": interrupt("next")}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
        # P1-08: Type-sensitive 1 vs True payload comparison
        (
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s): return {"x": interrupt({"id": 1})}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
            "from langgraph.graph import StateGraph\nfrom langgraph.types import interrupt\n"
            'def n(s): return {"x": interrupt({"id": True})}\n'
            'g = StateGraph(dict); g.add_node("n", n)\n',
        ),
    ],
)
def test_p0_30_epistemic_soundness_matrix_never_false_safe(v1: str, v2: str) -> None:
    rep = diff_workflow_sources(v1, v2)
    assert rep.verdict == EpistemicVerdict.UNSAFE


def test_p0_11_bound_items_strictly_honored() -> None:
    pos01 = _build_cases()[0]
    rep = diff_workflow_sources(pos01.v1_src, pos01.v2_src, bound_items=1)
    # With max 1 item, sorting a 0- or 1-element list NEVER changes order!
    assert rep.verdict == EpistemicVerdict.SAFE


def test_p0_16_task_containing_interrupt_returns_unknown_never_safe() -> None:
    v1 = """
from langgraph.graph import StateGraph
from langgraph.func import task
from langgraph.types import interrupt

@task
def ask():
    return interrupt("A")

def review(s):
    return {"decision": ask().result()}

g = StateGraph(dict); g.add_node("review", review)
"""
    v2 = v1.replace('interrupt("A")', 'interrupt("B")')
    rep = diff_workflow_sources(v1, v2)
    assert rep.verdict == EpistemicVerdict.UNKNOWN


def test_claude_p0_6_identical_async_await_task_is_safe_not_false_unsafe() -> None:
    src = """
from langgraph.graph import StateGraph
from langgraph.func import task
from langgraph.types import interrupt

@task
async def fetch(x: str) -> str:
    return x

async def review(s):
    r = await fetch("ok")
    return {"ans": interrupt(r)}

g = StateGraph(dict); g.add_node("review", review)
"""
    rep = diff_workflow_sources(src, src)
    assert rep.verdict == EpistemicVerdict.SAFE


def test_claude_p1_9_and_p1_10_dos_bounds_and_no_unhandled_crash() -> None:
    # Hostile exponent / range / TypeError must return UNKNOWN cleanly without hanging or crashing!
    hostile_pow = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt
def n(s):
    x = 2 ** (10 ** 9)
    return {"ok": interrupt(x)}
g = StateGraph(dict); g.add_node("n", n)
"""
    rep_pow = diff_workflow_sources(hostile_pow, hostile_pow)
    assert rep_pow.verdict == EpistemicVerdict.UNKNOWN

    # 7 sequential interrupts should NOT crash with IndexError (P1-06)
    seven_int = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt
def n(s):
    for i in range(7):
        interrupt(i)
    return {}
g = StateGraph(dict); g.add_node("n", n)
"""
    rep_seven = diff_workflow_sources(seven_int, seven_int)
    assert rep_seven.verdict == EpistemicVerdict.UNKNOWN  # Depth truncated -> UNKNOWN, zero crash!


def test_p1_16_and_p1_17_all_benchmark_reproducers_execute_cleanly(tmp_path: Path) -> None:
    # Execute EVERY generated replay witness script in a real Python subprocess!
    executed = 0
    for c in _build_cases():
        rep = diff_workflow_sources(c.v1_src, c.v2_src, v1_path="v1.py", v2_path="v2.py")
        for f in rep.findings:
            if f.witness is not None:
                script = generate_reproducer_script(f.witness, "v1.py", "v2.py")
                out = tmp_path / f"{c.case_id}_{executed}.py"
                out.write_text(script, encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, str(out)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                assert proc.returncode == 0, f"Reproducer failed for {c.case_id}: {proc.stderr}"
                executed += 1
    assert executed >= 9

    # Claude P0-2: Docstring breakout injection payload in PR interrupt string must NOT execute!
    v1_inj = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt
def n(s): return {"x": interrupt('x\"\"\"\\nraise RuntimeError("injected")\\n\"\"\"')}
g = StateGraph(dict); g.add_node("n", n)
"""
    v2_inj = v1_inj.replace("injected", "other")
    rep_inj = diff_workflow_sources(v1_inj, v2_inj)
    w = next(f.witness for f in rep_inj.findings if f.witness is not None)
    script = generate_reproducer_script(w, 'v1"""bad.py', "v2.py")
    inj_path = tmp_path / "inj_repro.py"
    inj_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(inj_path)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# =============================================================================
# 3. Real LangGraph 1.3.6 Checkpoint Scanner & Task Cache Regressions (P0-19 .. P0-25, P0-29)
# =============================================================================


def test_p0_19_real_langgraph_parallel_interrupts_isolated_per_task(tmp_path: Path) -> None:
    class _ParState(TypedDict):
        ok: bool

    def a(s: _ParState) -> dict[str, Any]:
        first = interrupt("a1")
        if first:
            interrupt("a2")
        return {}

    def b(s: _ParState) -> dict[str, Any]:
        first = interrupt("b1")
        if first:
            interrupt("b2")
        return {}

    db_path = tmp_path / "parallel.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        g = StateGraph(_ParState)
        g.add_node("a", a)
        g.add_node("b", b)
        g.add_edge(START, "a")
        g.add_edge(START, "b")
        g.add_edge("a", END)
        g.add_edge("b", END)
        compiled = g.compile(checkpointer=saver)
        cfg: Any = {"configurable": {"thread_id": "par-1"}}
        compiled.invoke({"ok": True}, cfg)
        st = compiled.get_state(cfg)
        resume_map = {intr.id: (intr.value == "a1") for t in st.tasks for intr in t.interrupts}
        compiled.invoke(Command(resume=resume_map), cfg)
    finally:
        conn.close()

    v1_src = """
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class _ParState(TypedDict):
    ok: bool

def a(s: _ParState):
    first = interrupt("a1")
    if first:
        interrupt("a2")
    return {}

def b(s: _ParState):
    first = interrupt("b1")
    if first:
        interrupt("b2")
    return {}

g = StateGraph(_ParState)
g.add_node("a", a)
g.add_node("b", b)
g.add_edge(START, "a")
g.add_edge(START, "b")
"""
    v2_src = v1_src.replace('interrupt("a2")', 'interrupt("a2_changed")')
    scan = scan_checkpoints(
        db_path,
        compile_workflow_source(v1_src, source_path="v1.py"),
        compile_workflow_source(v2_src, source_path="v2.py"),
    )
    assert scan.verdict == EpistemicVerdict.UNSAFE
    assert scan.threads[0].impact == ThreadImpactKind.ANSWER_REBOUND


def test_p0_20_real_langgraph_send_worker_interrupt_detected(tmp_path: Path) -> None:
    def route(s: dict[str, Any]) -> list[Send]:
        return [Send("worker", {"x": s["x"]})]

    def worker(s: dict[str, Any]) -> dict[str, Any]:
        return {"x": interrupt(s["x"])}

    db_path = tmp_path / "send.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        g = StateGraph(dict)
        g.add_node("worker", worker)
        g.add_conditional_edges(START, route)
        g.add_edge("worker", END)
        compiled = g.compile(checkpointer=saver)
        compiled.invoke({"x": "Q1"}, {"configurable": {"thread_id": "send-1"}})
    finally:
        conn.close()

    v1_src = """
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, interrupt

class _SendState(TypedDict):
    x: str

def route(s: _SendState):
    return [Send("worker", {"x": s["x"]})]

def worker(s: _SendState):
    return {"x": interrupt(s["x"])}

g = StateGraph(_SendState)
g.add_node("worker", worker)
g.add_conditional_edges(START, route)
g.add_edge("worker", END)
"""
    v2_src = v1_src.replace('interrupt(s["x"])', 'interrupt("CHANGED")')
    scan = scan_checkpoints(
        db_path,
        compile_workflow_source(v1_src, source_path="v1.py"),
        compile_workflow_source(v2_src, source_path="v2.py"),
    )
    assert scan.verdict == EpistemicVerdict.UNSAFE
    assert scan.threads[0].impact == ThreadImpactKind.ANSWER_REBOUND


def test_p0_21_and_p0_22_set_exttype_and_root_dict_state_real_sqlite(tmp_path: Path) -> None:
    # P0-21: empty set() must decode as falsy set(), NOT truthy dict stub!
    class _SetState(TypedDict):
        x: set[str]

    def review_set(s: _SetState) -> dict[str, Any]:
        if not s["x"]:
            interrupt("A")
        return {}

    db_set = tmp_path / "set_state.sqlite"
    conn = sqlite3.connect(str(db_set), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        g = StateGraph(_SetState)
        g.add_node("review", review_set)
        g.add_edge(START, "review")
        g.add_edge("review", END)
        g.compile(checkpointer=saver).invoke({"x": set()}, {"configurable": {"thread_id": "s1"}})
    finally:
        conn.close()

    v1_set = """
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
class _SetState(TypedDict):
    x: set[str]
def review(s: _SetState):
    if not s["x"]:
        interrupt("A")
    return {}
g = StateGraph(_SetState); g.add_node("review", review); g.add_edge(START, "review")
"""
    v2_set = v1_set.replace('interrupt("A")', 'interrupt("B")')
    scan_set = scan_checkpoints(
        db_set,
        compile_workflow_source(v1_set),
        compile_workflow_source(v2_set),
    )
    assert scan_set.verdict == EpistemicVerdict.UNSAFE
    assert scan_set.threads[0].impact == ThreadImpactKind.ANSWER_REBOUND

    # P0-22: StateGraph(dict) stores state under `__root__`
    def review_root(s: dict[str, Any]) -> dict[str, Any]:
        if s.get("flag", False):
            interrupt("A")
        return {}

    db_root = tmp_path / "root_dict.sqlite"
    conn2 = sqlite3.connect(str(db_root), check_same_thread=False)
    try:
        saver2 = SqliteSaver(conn2)
        g2 = StateGraph(dict)
        g2.add_node("review", review_root)
        g2.add_edge(START, "review")
        g2.add_edge("review", END)
        g2.compile(checkpointer=saver2).invoke(
            {"flag": True}, {"configurable": {"thread_id": "r1"}}
        )
    finally:
        conn2.close()

    v1_root = """
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
def review(s):
    if s.get("flag", False):
        interrupt("A")
    return {}
g = StateGraph(dict); g.add_node("review", review); g.add_edge(START, "review")
"""
    v2_root = v1_root.replace('interrupt("A")', 'interrupt("B")')
    scan_root = scan_checkpoints(
        db_root,
        compile_workflow_source(v1_root),
        compile_workflow_source(v2_root),
    )
    assert scan_root.verdict == EpistemicVerdict.UNSAFE
    assert scan_root.threads[0].impact == ThreadImpactKind.ANSWER_REBOUND


def test_p0_23_p0_24_p0_25_and_p1_09_scanner_soundness(tmp_path: Path) -> None:
    # P0-25: Mismatched pending_interrupt payload -> UNKNOWN (never COMPATIBLE!)
    snap = tmp_path / "snap.json"
    snap.write_text(
        json.dumps(
            [
                {
                    "thread_id": "T1",
                    "checkpoint_id": "C1",
                    "pending_nodes": ["review"],
                    "channel_values": {},
                    "pending_interrupts": [{"value": "Actual question"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    src_diff = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt
def review(s):
    interrupt("Different question")
    return {}
g = StateGraph(dict); g.add_node("review", review)
"""
    ir = compile_workflow_source(src_diff)
    rep_25 = scan_checkpoints(snap, ir, ir)
    assert rep_25.verdict == EpistemicVerdict.UNKNOWN
    assert rep_25.threads[0].impact == ThreadImpactKind.UNKNOWN

    # P0-23: Syntax error in v1 -> UNKNOWN with input_errors (never COMPATIBLE!)
    rep_23 = scan_checkpoints(snap, compile_workflow_source("def bad(:"), ir)
    assert rep_23.verdict == EpistemicVerdict.UNKNOWN
    assert rep_23.input_errors

    # P0-24: Dropped reducer projected onto checkpoint -> REDUCER_DROPPED!
    snap_red = tmp_path / "snap_red.json"
    snap_red.write_text(
        json.dumps(
            [
                {
                    "thread_id": "T2",
                    "checkpoint_id": "C2",
                    "pending_nodes": ["review"],
                    "channel_values": {"events": ["old"]},
                    "pending_interrupts": [{"value": "go"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    v1_red = """
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph
from langgraph.types import interrupt
class S(TypedDict):
    events: Annotated[list[str], operator.add]
def review(s: S):
    interrupt("go")
    return {"events": ["new"]}
g = StateGraph(S); g.add_node("review", review)
"""
    v2_red = v1_red.replace("Annotated[list[str], operator.add]", "list[str]")
    rep_24 = scan_checkpoints(
        snap_red, compile_workflow_source(v1_red), compile_workflow_source(v2_red)
    )
    assert rep_24.verdict == EpistemicVerdict.UNSAFE
    assert rep_24.threads[0].impact == ThreadImpactKind.REDUCER_DROPPED

    # P1-09: Completed root thread is skipped from suspended count!
    class _Simple(TypedDict):
        v: int

    db_done = tmp_path / "done.sqlite"
    conn = sqlite3.connect(str(db_done), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        g = StateGraph(_Simple)
        g.add_node("step", lambda s: {"v": s["v"] + 1})
        g.add_edge(START, "step")
        g.add_edge("step", END)
        g.compile(checkpointer=saver).invoke({"v": 1}, {"configurable": {"thread_id": "done-1"}})
    finally:
        conn.close()
    recs, errs = load_sqlite_checkpoints(db_done)
    assert errs == []
    assert recs[0].is_completed is True


def test_p0_29_real_langgraph_diff_task_swap_recomputes_not_stale_reuse(tmp_path: Path) -> None:
    """Verify LangGraph 1.3.6 recomputes differently-named swapped @tasks (not stale cache reuse)."""
    calls: list[str] = []

    @task
    def load_limits(user_id: str) -> int:
        calls.append("limits")
        return 500

    @task
    def load_tier(user_id: str) -> str:
        calls.append("tier")
        return "gold"

    class _S(TypedDict):
        user_id: str
        out: tuple[int, str]

    def make_app(saver: SqliteSaver, *, swap: bool) -> Any:
        def approve(s: _S) -> dict[str, Any]:
            if not swap:
                lim = load_limits(s["user_id"]).result()
                tier = load_tier(s["user_id"]).result()
            else:
                tier = load_tier(s["user_id"]).result()
                lim = load_limits(s["user_id"]).result()
            _ = interrupt("ok")
            return {"out": (lim, tier)}

        g = StateGraph(_S)
        g.add_node("approve", approve)
        g.add_edge(START, "approve")
        g.add_edge("approve", END)
        return g.compile(checkpointer=saver)

    db_path = tmp_path / "diff_task_swap.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        cfg: Any = {"configurable": {"thread_id": "swap-1"}}
        make_app(saver, swap=False).invoke({"user_id": "u1", "out": (0, "")}, cfg)
        res = make_app(saver, swap=True).invoke(Command(resume=True), cfg)
        # Real LangGraph 1.3.6 recomputed BOTH (never returned 500 for tier or "gold" for lim)!
        assert res["out"] == (500, "gold")
        assert calls == ["limits", "tier", "tier", "limits"]
    finally:
        conn.close()

    # PauseDiff matches LangGraph 1.3.6: does NOT falsely emit STALE_TASK_RESULT for diff-named swap!
    v1_src = """
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.func import task
from langgraph.types import interrupt
class _S(TypedDict):
    user_id: str
@task
def load_limits(u: str) -> int: return 500
@task
def load_tier(u: str) -> str: return "gold"
def approve(s: _S):
    lim = load_limits(s["user_id"]).result()
    tier = load_tier(s["user_id"]).result()
    _ = interrupt("ok")
    return {}
g = StateGraph(_S); g.add_node("approve", approve)
"""
    v2_src = v1_src.replace(
        '    lim = load_limits(s["user_id"]).result()\n    tier = load_tier(s["user_id"]).result()',
        '    tier = load_tier(s["user_id"]).result()\n    lim = load_limits(s["user_id"]).result()',
    )
    rep = diff_workflow_sources(v1_src, v2_src)
    assert FindingKind.STALE_TASK_RESULT not in rep.finding_kinds


def test_claude_p1_9_json_validation_error_redacts_pii(tmp_path: Path) -> None:
    bad = tmp_path / "pii.json"
    bad.write_text(
        json.dumps([{"thread_id": 12345, "secret_email": "alice@secret-bank.example"}]),
        encoding="utf-8",
    )
    recs, errs = load_json_checkpoints(bad)
    assert recs == []
    assert errs
    assert "alice@secret-bank.example" not in "\n".join(errs)


# =============================================================================
# 4. Replay Linter Regressions (P0-26, P0-27, P1-13 .. P1-15, P1-22)
# =============================================================================


def test_linter_loop_backedge_task_interrupt_chains_aliases_and_no_false_positives() -> None:
    # P0-26: Loop back-edge side effect AFTER interrupt() inside loop -> PD002!
    rep_loop = lint_source(
        """
import requests
from langgraph.types import interrupt

def review(s):
    for item in s["items"]:
        interrupt(item)
        requests.post("https://api.example/pay", json=item)
    return {}
""",
        file_path="loop.py",
    )
    assert any(f.rule_id == LintRuleId.PD002_UNGUARDED_SIDE_EFFECT for f in rep_loop.findings)

    # P0-27: Interruptible @task body with side effect before interrupt -> PD002!
    rep_task = lint_source(
        """
from langgraph.func import task
from langgraph.types import interrupt

@task
def ask():
    send_email("user@example.com")
    return interrupt("Q")
""",
        file_path="task_int.py",
    )
    assert any(f.rule_id == LintRuleId.PD002_UNGUARDED_SIDE_EFFECT for f in rep_task.findings)

    # P1-13, P1-14, Claude P0-1/P0-2/P1-8: chained calls, aliases, stripe, httpx client
    rep_chain = lint_source(
        """
from datetime import datetime as dt
import time as t
import httpx
import stripe
from langgraph.types import interrupt as ask

def review(s):
    ts = dt.now().isoformat()
    sec = t.time()
    stripe.PaymentIntent.create(amount=2500)
    client = httpx.Client()
    client.post("https://api.example/charge").raise_for_status()
    fn = getattr(s, "handler")()
    return ask({"ts": ts, "sec": sec, "fn": fn})
""",
        file_path="chain.py",
    )
    rules = {f.rule_id for f in rep_chain.findings}
    assert LintRuleId.PD001_NONDETERMINISTIC_PRE_INTERRUPT in rules
    assert LintRuleId.PD002_UNGUARDED_SIDE_EFFECT in rules
    assert LintRuleId.PD005_OPAQUE_DYNAMIC_PRE_INTERRUPT in rules

    # P1-15 & Claude P0-2: mutually exclusive if/else, uncalled lambda, post_process -> ZERO FP!
    rep_clean = lint_source(
        """
import requests
from langgraph.types import interrupt

def review(s):
    deferred = lambda: requests.post("https://api.example/never")
    cleaned = post_process(s["text"])
    if s["fast"]:
        requests.post("https://api.example/fast")
        return {"ok": True, "cleaned": cleaned}
    else:
        ok = interrupt("Confirm?")
        return {"ok": ok, "deferred": bool(deferred)}
""",
        file_path="clean.py",
    )
    assert rep_clean.findings == []


# =============================================================================
# 5. CLI, HTML, SARIF & Benchmark Accounting Regressions (P0-28, P1-18..P1-21, P2-03)
# =============================================================================


def test_p0_28_cli_parse_and_bad_db_exit_2_and_html_never_clean(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# Not Python\n- markdown list\n", encoding="utf-8")
    html_diff = tmp_path / "diff.html"
    res = _RUNNER.invoke(app, ["diff", str(readme), str(readme), "--html-out", str(html_diff)])
    assert res.exit_code == 2
    html_text = html_diff.read_text(encoding="utf-8")
    assert "DEPLOYMENT SAFE" not in html_text
    assert "Input / Parse Errors" in html_text

    # Unreadable SQLite DB -> exit 2 + HTML error banner (P0-28, Claude P0-3, P1-18)
    valid_wf = tmp_path / "wf.py"
    valid_wf.write_text(
        "from langgraph.graph import StateGraph\ndef n(s): return {}\ng = StateGraph(dict); g.add_node('n', n)\n",
        encoding="utf-8",
    )
    garbage = tmp_path / "garbage.db"
    garbage.write_text("not a sqlite db", encoding="utf-8")
    html_scan = tmp_path / "scan.html"
    res_scan = _RUNNER.invoke(
        app,
        [
            "scan",
            str(garbage),
            "--v1",
            str(valid_wf),
            "--v2",
            str(valid_wf),
            "--html-out",
            str(html_scan),
        ],
    )
    assert res_scan.exit_code == 2
    scan_html_text = html_scan.read_text(encoding="utf-8")
    assert "No incompatible suspended threads found" not in scan_html_text
    assert "Checkpoint Decode Errors" in scan_html_text
    # Claude P1-9: Report file created with 0o600 permissions!
    assert stat.S_IMODE(html_scan.stat().st_mode) == 0o600


def test_p1_19_sarif_v1_vs_v2_attribution_and_p2_03_bench_accounting() -> None:
    v1_opaq = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt
def review(s):
    x = external_only_in_v1()
    return {"ok": interrupt(x)}
g = StateGraph(dict); g.add_node("review", review)
"""
    v2_clean = """
from langgraph.graph import StateGraph
from langgraph.types import interrupt
def review(s):
    x = 3
    return {"ok": interrupt(x)}
g = StateGraph(dict); g.add_node("review", review)
"""
    rep = diff_workflow_sources(v1_opaq, v2_clean, v1_path="old_v1.py", v2_path="new_v2.py")
    assert rep.verdict == EpistemicVerdict.UNKNOWN
    sarif = diff_report_to_sarif(rep)
    results = sarif["runs"][0]["results"]
    assert results
    # Primary location MUST point to old_v1.py because opaque call exists ONLY in v1!
    uri = results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert uri == "old_v1.py"

    # P2-03: Benchmark case accounting adds up cleanly!
    summary = run_benchmark()
    assert (
        summary.positive_cases + summary.negative_cases + summary.unknown_cases
        == summary.total_cases
    )
    assert summary.total_cases == 28
    assert summary.passed_cases == 28
    assert summary.finding_hits == summary.finding_total == 17
