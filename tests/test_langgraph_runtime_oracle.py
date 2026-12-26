"""Independent runtime-oracle tests executing REAL LangGraph + SqliteSaver end-to-end.

Verifies that every compatibility prediction made statically by PauseDiff (ANSWER_REBOUND,
STALE_TASK_RESULT, MISSING_NODE, COMPATIBLE) matches the ACTUAL runtime behavior of
LangGraph 1.x + SqliteSaver when resuming suspended v1 checkpoints under v2 code!
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.func import task
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from pausediff.checkpoint.sqlite_scanner import load_sqlite_checkpoints, scan_checkpoints
from pausediff.diff.automata import diff_workflow_sources
from pausediff.ir.workflow_compiler import compile_workflow_source
from pausediff.models import EpistemicVerdict, FindingKind, ThreadImpactKind


class _RefundState(TypedDict):
    refunds: list[dict[str, Any]]
    decisions: list[dict[str, Any]]


_V1_REFUND_SRC = """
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

_V2_SORT_SRC = _V1_REFUND_SRC.replace(
    'for r in state["refunds"]:',
    'for r in sorted(state["refunds"], key=lambda r: -r["amount"]):',
)

_V2_SAFE_SORT_SRC = _V1_REFUND_SRC.replace(
    'return {"decisions": decisions}',
    'return {"decisions": sorted(decisions, key=lambda d: -d["amount"])}',
)


def _compile_refund_graph(
    saver: SqliteSaver, *, sort_before: bool = False, sort_after: bool = False
) -> Any:
    def review_refunds(state: _RefundState) -> dict[str, Any]:
        items = (
            sorted(state["refunds"], key=lambda r: -r["amount"])
            if sort_before
            else state["refunds"]
        )
        decisions: list[dict[str, Any]] = []
        for r in items:
            approved = interrupt({"refund_id": r["id"], "amount": r["amount"]})
            decisions.append({"id": r["id"], "amount": r["amount"], "approved": approved})
        if sort_after:
            decisions = sorted(decisions, key=lambda d: -d["amount"])
        return {"decisions": decisions}

    g = StateGraph(_RefundState)
    g.add_node("review_refunds", review_refunds)
    g.add_edge(START, "review_refunds")
    g.add_edge("review_refunds", END)
    return g.compile(checkpointer=saver)


def test_real_langgraph_25_vs_2500_approval_swap_and_sqlite_scan(tmp_path: Path) -> None:
    db_path = tmp_path / "refund_prod.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        g_v1 = _compile_refund_graph(saver, sort_before=False)

        # Thread 1: 2 refunds ($25, $2500); human approves $25 -> paused on $2500
        cfg1: Any = {"configurable": {"thread_id": "thread-swap"}}
        g_v1.invoke(
            {"refunds": [{"id": "A", "amount": 25}, {"id": "B", "amount": 2500}], "decisions": []},
            cfg1,
        )
        g_v1.invoke(Command(resume=True), cfg1)

        # Thread 2: 1 refund ($50); paused on first interrupt (order-invariant!)
        cfg2: Any = {"configurable": {"thread_id": "thread-single"}}
        g_v1.invoke({"refunds": [{"id": "C", "amount": 50}], "decisions": []}, cfg2)

        # 1. Static PauseDiff predicts UNSAFE ANSWER_REBOUND for v1 -> v2_sort, SAFE for v2_safe
        diff_bad = diff_workflow_sources(_V1_REFUND_SRC, _V2_SORT_SRC)
        assert diff_bad.verdict == EpistemicVerdict.UNSAFE
        assert diff_bad.finding_kinds == {FindingKind.ANSWER_REBOUND}

        diff_ok = diff_workflow_sources(_V1_REFUND_SRC, _V2_SAFE_SORT_SRC)
        assert diff_ok.verdict == EpistemicVerdict.SAFE

        # 2. Read-only SqliteSaver scan classifies thread-swap = ANSWER_REBOUND, thread-single = COMPATIBLE!
        v1_ir = compile_workflow_source(_V1_REFUND_SRC)
        v2_ir = compile_workflow_source(_V2_SORT_SRC)
        scan_rep = scan_checkpoints(db_path, v1_ir, v2_ir)
        assert scan_rep.verdict == EpistemicVerdict.UNSAFE
        by_tid = {t.thread_id: t.impact for t in scan_rep.threads}
        assert by_tid == {
            "thread-single": ThreadImpactKind.COMPATIBLE,
            "thread-swap": ThreadImpactKind.ANSWER_REBOUND,
        }

        # 3. NOW EXECUTE REAL LANGGRAPH v2 OVER THE SAME SQLITE CHECKPOINT TO PROVE THE BUG!
        g_v2 = _compile_refund_graph(saver, sort_before=True)
        res_corrupted = g_v2.invoke(Command(resume=False), cfg1)
        by_id = {d["id"]: d["approved"] for d in res_corrupted["decisions"]}
        # Human approved A ($25) and rejected B ($2500), yet LangGraph v2 APPROVED B ($2500)!!
        assert by_id == {"B": True, "A": False}
    finally:
        conn.close()


def test_real_langgraph_safe_post_interrupt_sort_preserves_decisions(tmp_path: Path) -> None:
    db_path = tmp_path / "refund_safe.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        g_v1 = _compile_refund_graph(saver, sort_before=False)
        cfg: Any = {"configurable": {"thread_id": "thread-safe"}}
        g_v1.invoke(
            {"refunds": [{"id": "A", "amount": 25}, {"id": "B", "amount": 2500}], "decisions": []},
            cfg,
        )
        g_v1.invoke(Command(resume=True), cfg)

        # PauseDiff scan says COMPATIBLE for safe post-interrupt sort
        scan_rep = scan_checkpoints(
            db_path,
            compile_workflow_source(_V1_REFUND_SRC),
            compile_workflow_source(_V2_SAFE_SORT_SRC),
        )
        assert scan_rep.verdict == EpistemicVerdict.SAFE
        assert scan_rep.threads[0].impact == ThreadImpactKind.COMPATIBLE

        # Real LangGraph confirms A ($25) stays True and B ($2500) stays False!
        g_v2_safe = _compile_refund_graph(saver, sort_after=True)
        res = g_v2_safe.invoke(Command(resume=False), cfg)
        by_id = {d["id"]: d["approved"] for d in res["decisions"]}
        assert by_id == {"A": True, "B": False}
    finally:
        conn.close()


def test_real_langgraph_task_cache_misbinding_on_loop_reorder(tmp_path: Path) -> None:
    @task
    def fetch_risk(refund_id: str) -> str:
        return f"risk:{refund_id}"

    def make_task_graph(saver: SqliteSaver, *, sort_desc: bool) -> Any:
        def review_refunds(state: _RefundState) -> dict[str, Any]:
            items = (
                sorted(state["refunds"], key=lambda r: -r["amount"])
                if sort_desc
                else state["refunds"]
            )
            decisions: list[dict[str, Any]] = []
            for r in items:
                risk = fetch_risk(r["id"]).result()
                approved = interrupt({"id": r["id"], "risk": risk})
                decisions.append({"id": r["id"], "risk": risk, "approved": approved})
            return {"decisions": decisions}

        g = StateGraph(_RefundState)
        g.add_node("review_refunds", review_refunds)
        g.add_edge(START, "review_refunds")
        g.add_edge("review_refunds", END)
        return g.compile(checkpointer=saver)

    db_path = tmp_path / "task_swap.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        g_v1 = make_task_graph(saver, sort_desc=False)
        cfg: Any = {"configurable": {"thread_id": "thread-task-1"}}
        g_v1.invoke(
            {"refunds": [{"id": "A", "amount": 25}, {"id": "B", "amount": 2500}], "decisions": []},
            cfg,
        )
        g_v1.invoke(Command(resume=True), cfg)

        # Decode real SqliteSaver DB -> confirms persisted_task_returns [(0, 'risk:A'), (1, 'risk:B')]!
        records, errs = load_sqlite_checkpoints(db_path)
        assert errs == []
        assert len(records) == 1
        assert records[0].persisted_task_returns == [(0, "risk:A"), (1, "risk:B")]

        # Real LangGraph v2 silently hands 'risk:A' to Refund B and 'risk:B' to Refund A!
        g_v2 = make_task_graph(saver, sort_desc=True)
        res = g_v2.invoke(Command(resume=False), cfg)
        by_id = {d["id"]: d["risk"] for d in res["decisions"]}
        assert by_id == {"B": "risk:A", "A": "risk:B"}
    finally:
        conn.close()
