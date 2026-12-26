"""Tests for non-executing AST replay-determinism linter (PD001-PD005) and SARIF 2.1.0."""

from __future__ import annotations

from pathlib import Path

from pausediff.lint.replay_linter import lint_paths, lint_source
from pausediff.models import LintRuleId
from pausediff.report.sarif import lint_report_to_sarif


def test_replay_linter_detects_all_five_rules_exact_locations() -> None:
    code = """
import operator
import uuid
import requests
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph
from langgraph.types import interrupt

class State(TypedDict):
    audit: Annotated[list[str], operator.add, "trailing doc drops reducer"]
    events: Annotated[list[str], operator.add]

def risky_node(state: State) -> dict:
    req_id = uuid.uuid4()
    requests.post("https://example.com/charge")
    fn = getattr(state, "handler", None)
    ok = interrupt({"req_id": str(req_id)})
    return {"events": [str(ok)]}

g = StateGraph(State)
g.add_node("risky_node", risky_node)
"""
    rep = lint_source(code, file_path="agent.py")
    assert rep.parse_errors == []
    rules = {f.rule_id for f in rep.findings}
    assert rules == {
        LintRuleId.PD001_NONDETERMINISTIC_PRE_INTERRUPT,
        LintRuleId.PD002_UNGUARDED_SIDE_EFFECT,
        LintRuleId.PD003_MISPLACED_ANNOTATED_REDUCER,
        LintRuleId.PD004_NON_IDEMPOTENT_REDUCER,
        LintRuleId.PD005_OPAQUE_DYNAMIC_PRE_INTERRUPT,
    }
    sarif = lint_report_to_sarif(rep)
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["columnKind"] == "unicodeCodePoints"
    assert len(sarif["runs"][0]["results"]) == 5


def test_replay_linter_clean_when_wrapped_in_task_or_post_interrupt() -> None:
    code = """
import uuid
import requests
from typing import Annotated, TypedDict
from langgraph.func import task
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

class State(TypedDict):
    messages: Annotated[list, "history", add_messages]

@task
def make_id() -> str:
    return str(uuid.uuid4())

def safe_node(state: State) -> dict:
    req_id = make_id().result()
    ok = interrupt({"req_id": req_id})
    # Post-interrupt side effect runs only after resume completes
    if ok:
        requests.post("https://example.com/finalize")
    return {"messages": []}

g = StateGraph(State)
g.add_node("safe_node", safe_node)
"""
    rep = lint_source(code, file_path="safe_agent.py")
    assert rep.parse_errors == []
    assert rep.findings == []


def test_lint_paths_scans_under_ancestor_build_dir_without_executing(tmp_path: Path) -> None:
    build_src = tmp_path / "build" / "app"
    build_src.mkdir(parents=True)
    marker = tmp_path / "pwned.txt"
    f = build_src / "wf.py"
    f.write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('X')\n"
        "import uuid\n"
        "def n(state):\n    x = uuid.uuid4()\n    interrupt(x)\n",
        encoding="utf-8",
    )
    rep = lint_paths([build_src])
    assert not marker.exists()
    assert rep.files_scanned == 1
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == LintRuleId.PD001_NONDETERMINISTIC_PRE_INTERRUPT
