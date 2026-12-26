"""Tests for read-only SQLite & JSON checkpoint scanner, zero-pickle fail-closed safety."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from pausediff.checkpoint.sqlite_scanner import (
    load_json_checkpoints,
    load_sqlite_checkpoints,
    scan_checkpoints,
)
from pausediff.ir.workflow_compiler import compile_workflow_source
from pausediff.models import EpistemicVerdict, ThreadImpactKind


def test_sqlite_scanner_refuses_pickle_blobs_fail_closed(tmp_path: Path) -> None:
    db = tmp_path / "evil_pickle.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE checkpoints (thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
        "parent_checkpoint_id TEXT, type TEXT, checkpoint BLOB, metadata BLOB)"
    )
    # Craft a pickle payload that would crash or execute if unpickled!
    conn.execute(
        "INSERT INTO checkpoints VALUES ('t-pickle', '', 'ckpt-1', NULL, 'pickle', ?, NULL)",
        (b"cos\nsystem\n(S'echo PWNED'\ntR.",),
    )
    conn.commit()
    conn.close()

    records, errs = load_sqlite_checkpoints(db)
    assert errs == []
    assert len(records) == 1
    assert any("pickle" in w.lower() for w in records[0].decode_warnings)

    src = """
from typing import TypedDict
from langgraph.graph import StateGraph
class State(TypedDict):
    x: int
def n(state: State) -> dict:
    return {}
g = StateGraph(State)
g.add_node("n", n)
"""
    rep = scan_checkpoints(db, compile_workflow_source(src), compile_workflow_source(src))
    assert rep.verdict == EpistemicVerdict.UNKNOWN
    assert rep.threads[0].impact == ThreadImpactKind.UNKNOWN


def test_json_and_jsonl_checkpoint_scan_missing_node_and_schema_drift(tmp_path: Path) -> None:
    v1 = """
from typing import TypedDict
from langgraph.graph import StateGraph
class State(TypedDict):
    amount: int
def approve(state: State) -> dict:
    return {"amount": state["amount"]}
def notify(state: State) -> dict:
    return {}
g = StateGraph(State)
g.add_node("approve", approve)
g.add_node("notify", notify)
"""
    v2 = """
from typing import TypedDict
from langgraph.graph import StateGraph
class State(TypedDict):
    amount: int
    currency: str
def approve(state: State) -> dict:
    cur = state["currency"]
    return {"amount": state["amount"], "currency": cur}
g = StateGraph(State)
g.add_node("approve", approve)
"""
    snap = tmp_path / "threads.jsonl"
    snap.write_text(
        json.dumps(
            {
                "thread_id": "t-orphaned",
                "checkpoint_id": "c1",
                "pending_nodes": ["notify"],
                "channel_values": {"amount": 100},
            }
        )
        + "\n"
        + json.dumps(
            {
                "thread_id": "t-schema",
                "checkpoint_id": "c2",
                "pending_nodes": ["approve"],
                "channel_values": {"amount": 100},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    recs, errs = load_json_checkpoints(snap)
    assert errs == []
    assert len(recs) == 2

    rep = scan_checkpoints(snap, compile_workflow_source(v1), compile_workflow_source(v2))
    assert rep.verdict == EpistemicVerdict.UNSAFE
    impacts = {t.thread_id: t.impact for t in rep.threads}
    assert impacts == {
        "t-orphaned": ThreadImpactKind.MISSING_NODE,
        "t-schema": ThreadImpactKind.SCHEMA_DRIFT,
    }
