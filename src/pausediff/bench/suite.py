"""28-case PauseDiffBench verifying precision, recall, FPR, and honest-UNKNOWN soundness.

Covers:
  - 16 positive UNSAFE cases:
      1. Loop sort reorder ($25/$2500 answer swap, identical schema/node/interrupt count)
      2. Loop reversed() reorder
      3. Prepended guard interrupt() before existing interrupt
      4. Swapped order of two sequential interrupts (approve_refund vs delete_account)
      5. Conditional interrupt branch flipped (`>` -> `<`)
      6. Removed intermediate interrupt shifting downstream resume slots
      7. Stale `@task` positional cache misbinding via loop reorder
      8. Stale `@task` cache misbinding via newly inserted `@task` call before existing `@task`
      9. Stale `@task` cache misbinding via swapped two `@task` calls
     10. Renamed paused node (MISSING_NODE)
     11. Deleted paused node (MISSING_NODE)
     12. Deleted Command(goto=...) target (MISSING_EDGE_TARGET)
     13. Deleted Send(...) target (MISSING_EDGE_TARGET)
     14. Removed state channel (SCHEMA_DRIFT)
     15. Newly added required state field read via state['field'] (SCHEMA_DRIFT)
     16. Misplaced Annotated reducer not in final metadata position (LangGraph #10302, REDUCER_DROPPED)
  - 9 clean SAFE negative controls (0% FPR target):
      1. Identical workflow unchanged
      2. Post-interrupt output sorting refactor (decisions sorted AFTER all interrupts)
      3. Local variable rename & comment/docstring refactor
      4. Adding new optional state field with default / NotRequired
      5. Adding a brand-new downstream node while keeping all v1 nodes
      6. Refactoring pure node without interrupts or @task calls
      7. Adding logging/formatting expression strictly AFTER all interrupts
      8. Reordering dict keys in post-interrupt return payload
      9. Adding a new node with safe ID-deduplicated reducer (`add_messages`)
  - 3 honest-UNKNOWN soundness cases (must NEVER falsely certify SAFE!):
      1. Opaque external helper call upstream of `interrupt()`
      2. Dynamic `eval()` / `getattr()` upstream of `interrupt()`
      3. Dynamic `add_node(node_name_var, fn)` topology
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from pausediff.diff.automata import diff_workflow_sources
from pausediff.models import BenchCaseResult, BenchSummary, EpistemicVerdict, FindingKind


@dataclass(frozen=True)
class _BenchCase:
    case_id: str
    category: str
    description: str
    expected_verdict: EpistemicVerdict
    expected_kinds: frozenset[FindingKind]
    v1_src: str
    v2_src: str


_BASE_REFUND_V1 = """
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


def _build_cases() -> list[_BenchCase]:
    return [
        # ---- 16 POSITIVES (UNSAFE) ----
        _BenchCase(
            case_id="POS-01-loop-sort-answer-swap",
            category="answer_rebound",
            description="1-line sorted(refunds, key=lambda r: -r['amount']) swaps $25/$2500 approvals",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.ANSWER_REBOUND}),
            v1_src=_BASE_REFUND_V1,
            v2_src=_BASE_REFUND_V1.replace(
                'for r in state["refunds"]:',
                'for r in sorted(state["refunds"], key=lambda r: -r["amount"]):',
            ),
        ),
        _BenchCase(
            case_id="POS-02-loop-reversed-answer-swap",
            category="answer_rebound",
            description="reversed(state['refunds']) reverses positional interrupt binding",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.ANSWER_REBOUND}),
            v1_src=_BASE_REFUND_V1,
            v2_src=_BASE_REFUND_V1.replace(
                'for r in state["refunds"]:',
                'for r in reversed(state["refunds"]):',
            ),
        ),
        _BenchCase(
            case_id="POS-03-prepended-guard-interrupt",
            category="answer_rebound",
            description="Inserting a new guard interrupt() ahead of existing approval shifts slot 0 -> 1",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.ANSWER_REBOUND}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    amount: int
    approved: bool

def approve(state: State) -> dict:
    ok = interrupt({"action": "wire_transfer", "amount": state["amount"]})
    return {"approved": ok}

g = StateGraph(State)
g.add_node("approve", approve)
g.add_edge(START, "approve")
g.add_edge("approve", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    amount: int
    approved: bool

def approve(state: State) -> dict:
    mfa = interrupt({"action": "confirm_mfa"})
    ok = interrupt({"action": "wire_transfer", "amount": state["amount"]})
    return {"approved": bool(mfa and ok)}

g = StateGraph(State)
g.add_node("approve", approve)
g.add_edge(START, "approve")
g.add_edge("approve", END)
""",
        ),
        _BenchCase(
            case_id="POS-04-swapped-sequential-interrupts",
            category="answer_rebound",
            description="Swapping two sequential interrupts binds refund YES to delete_account",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.ANSWER_REBOUND}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    user_id: str
    out: dict

def actions(state: State) -> dict:
    a1 = interrupt({"action": "refund_small"})
    a2 = interrupt({"action": "delete_account"})
    return {"out": {"refund": a1, "delete": a2}}

g = StateGraph(State)
g.add_node("actions", actions)
g.add_edge(START, "actions")
g.add_edge("actions", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    user_id: str
    out: dict

def actions(state: State) -> dict:
    a2 = interrupt({"action": "delete_account"})
    a1 = interrupt({"action": "refund_small"})
    return {"out": {"refund": a1, "delete": a2}}

g = StateGraph(State)
g.add_node("actions", actions)
g.add_edge(START, "actions")
g.add_edge("actions", END)
""",
        ),
        _BenchCase(
            case_id="POS-05-conditional-interrupt-flipped",
            category="answer_rebound",
            description="Flipping conditional guard displaces downstream interrupt slots",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.ANSWER_REBOUND}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    amount: int
    ok: bool

def gate(state: State) -> dict:
    if state["amount"] > 1000:
        _ = interrupt({"step": "compliance_review"})
    ok = interrupt({"step": "final_approve"})
    return {"ok": ok}

g = StateGraph(State)
g.add_node("gate", gate)
g.add_edge(START, "gate")
g.add_edge("gate", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    amount: int
    ok: bool

def gate(state: State) -> dict:
    if state["amount"] > 10:
        _ = interrupt({"step": "compliance_review"})
    ok = interrupt({"step": "final_approve"})
    return {"ok": ok}

g = StateGraph(State)
g.add_node("gate", gate)
g.add_edge(START, "gate")
g.add_edge("gate", END)
""",
        ),
        _BenchCase(
            case_id="POS-06-removed-intermediate-interrupt",
            category="answer_rebound",
            description="Deleting first interrupt causes persisted answer 0 to bind to second question",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.ANSWER_REBOUND}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    ok: bool

def flow(state: State) -> dict:
    _ = interrupt({"question": "confirm_identity"})
    ok = interrupt({"question": "execute_payout"})
    return {"ok": ok}

g = StateGraph(State)
g.add_node("flow", flow)
g.add_edge(START, "flow")
g.add_edge("flow", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    ok: bool

def flow(state: State) -> dict:
    ok = interrupt({"question": "execute_payout"})
    return {"ok": ok}

g = StateGraph(State)
g.add_node("flow", flow)
g.add_edge(START, "flow")
g.add_edge("flow", END)
""",
        ),
        _BenchCase(
            case_id="POS-07-task-loop-reorder-stale-cache",
            category="stale_task",
            description="Reordering loop with @task + interrupt misbinds BOTH @task cache and interrupt",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.STALE_TASK_RESULT, FindingKind.ANSWER_REBOUND}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.func import task

class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]

@task
def fetch_risk(refund_id: str) -> str:
    return refund_id

def review(state: State) -> dict:
    decisions = []
    for r in state["refunds"]:
        risk = fetch_risk(r["id"]).result()
        ok = interrupt({"id": r["id"], "risk": risk})
        decisions.append({"id": r["id"], "ok": ok})
    return {"decisions": decisions}

g = StateGraph(State)
g.add_node("review", review)
g.add_edge(START, "review")
g.add_edge("review", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.func import task

class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]

@task
def fetch_risk(refund_id: str) -> str:
    return refund_id

def review(state: State) -> dict:
    decisions = []
    for r in sorted(state["refunds"], key=lambda r: -r["amount"]):
        risk = fetch_risk(r["id"]).result()
        ok = interrupt({"id": r["id"], "risk": risk})
        decisions.append({"id": r["id"], "ok": ok})
    return {"decisions": decisions}

g = StateGraph(State)
g.add_node("review", review)
g.add_edge(START, "review")
g.add_edge("review", END)
""",
        ),
        _BenchCase(
            case_id="POS-08-inserted-same-task-before-existing",
            category="stale_task",
            description="Inserting an extra call to the SAME @task before existing call shifts LangGraph 1.3.x (slot, name) cache",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.STALE_TASK_RESULT}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.func import task

class State(TypedDict):
    order_id: str
    ok: bool

@task
def check_balance(account_id: str) -> int:
    return 100

def process(state: State) -> dict:
    bal = check_balance(state["order_id"]).result()
    ok = interrupt({"action": "pay"})
    return {"ok": bool(ok and bal)}

g = StateGraph(State)
g.add_node("process", process)
g.add_edge(START, "process")
g.add_edge("process", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.func import task

class State(TypedDict):
    order_id: str
    ok: bool

@task
def check_balance(account_id: str) -> int:
    return 100

def process(state: State) -> dict:
    _ = check_balance("fee_reserve").result()
    bal = check_balance(state["order_id"]).result()
    ok = interrupt({"action": "pay"})
    return {"ok": bool(ok and bal)}

g = StateGraph(State)
g.add_node("process", process)
g.add_edge(START, "process")
g.add_edge("process", END)
""",
        ),
        _BenchCase(
            case_id="POS-09-swapped-same-task-calls",
            category="stale_task",
            description="Swapping two calls to the SAME @task feeds primary's cached return to backup on LangGraph 1.3.x",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.STALE_TASK_RESULT}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.func import task

class State(TypedDict):
    primary_id: str
    backup_id: str
    ok: bool

@task
def load_account(acct_id: str) -> str:
    return acct_id

def approve(state: State) -> dict:
    p = load_account(state["primary_id"]).result()
    b = load_account(state["backup_id"]).result()
    ok = interrupt({"action": "approve"})
    return {"ok": bool(ok and p and b)}

g = StateGraph(State)
g.add_node("approve", approve)
g.add_edge(START, "approve")
g.add_edge("approve", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.func import task

class State(TypedDict):
    primary_id: str
    backup_id: str
    ok: bool

@task
def load_account(acct_id: str) -> str:
    return acct_id

def approve(state: State) -> dict:
    b = load_account(state["backup_id"]).result()
    p = load_account(state["primary_id"]).result()
    ok = interrupt({"action": "approve"})
    return {"ok": bool(ok and p and b)}

g = StateGraph(State)
g.add_node("approve", approve)
g.add_edge(START, "approve")
g.add_edge("approve", END)
""",
        ),
        _BenchCase(
            case_id="POS-10-renamed-paused-node",
            category="topology",
            description="Renaming paused node review_refunds -> review_refunds_v2 orphans checkpoints",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.MISSING_NODE}),
            v1_src=_BASE_REFUND_V1,
            v2_src=_BASE_REFUND_V1.replace('"review_refunds"', '"review_refunds_v2"'),
        ),
        _BenchCase(
            case_id="POS-11-deleted-node",
            category="topology",
            description="Deleting an intermediate approval node orphans suspended threads",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.MISSING_NODE}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    x: int

def step_a(state: State) -> dict:
    return {"x": state["x"] + 1}

def step_b(state: State) -> dict:
    return {"x": state["x"] * 2}

g = StateGraph(State)
g.add_node("step_a", step_a)
g.add_node("step_b", step_b)
g.add_edge(START, "step_a")
g.add_edge("step_a", "step_b")
g.add_edge("step_b", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    x: int

def step_a(state: State) -> dict:
    return {"x": state["x"] + 1}

g = StateGraph(State)
g.add_node("step_a", step_a)
g.add_edge(START, "step_a")
g.add_edge("step_a", END)
""",
        ),
        _BenchCase(
            case_id="POS-12-missing-command-goto-target",
            category="topology",
            description="Command(goto='escalate') points to unregistered node in v2",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.MISSING_EDGE_TARGET}),
            v1_src="""
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

class State(TypedDict):
    ok: bool

def triage(state: State) -> Command[Literal["__end__"]]:
    return Command(goto="__end__")

g = StateGraph(State)
g.add_node("triage", triage)
g.add_edge(START, "triage")
""",
            v2_src="""
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

class State(TypedDict):
    ok: bool

def triage(state: State) -> Command[Literal["escalate", "__end__"]]:
    if not state["ok"]:
        return Command(goto="escalate")
    return Command(goto="__end__")

g = StateGraph(State)
g.add_node("triage", triage)
g.add_edge(START, "triage")
""",
        ),
        _BenchCase(
            case_id="POS-13-missing-send-target",
            category="topology",
            description="Send('worker_v2', ...) targets unregistered node",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.MISSING_EDGE_TARGET}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

class State(TypedDict):
    items: list[str]

def fanout(state: State) -> list:
    return [Send("worker", {"item": x}) for x in state["items"]]

def worker(state: State) -> dict:
    return {}

g = StateGraph(State)
g.add_node("fanout", fanout)
g.add_node("worker", worker)
g.add_edge(START, "fanout")
g.add_edge("worker", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

class State(TypedDict):
    items: list[str]

def fanout(state: State) -> list:
    return [Send("worker_v2", {"item": x}) for x in state["items"]]

def worker(state: State) -> dict:
    return {}

g = StateGraph(State)
g.add_node("fanout", fanout)
g.add_node("worker", worker)
g.add_edge(START, "fanout")
g.add_edge("worker", END)
""",
        ),
        _BenchCase(
            case_id="POS-14-removed-state-channel",
            category="schema_drift",
            description="Removing persisted channel `decisions` from State TypedDict",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.SCHEMA_DRIFT}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]

def noop(state: State) -> dict:
    return {}

g = StateGraph(State)
g.add_node("noop", noop)
g.add_edge(START, "noop")
g.add_edge("noop", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    refunds: list[dict]

def noop(state: State) -> dict:
    return {}

g = StateGraph(State)
g.add_node("noop", noop)
g.add_edge(START, "noop")
g.add_edge("noop", END)
""",
        ),
        _BenchCase(
            case_id="POS-15-new-required-field-without-default",
            category="schema_drift",
            description="Adding required field `currency` read by v2 node breaks old checkpoints",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.SCHEMA_DRIFT}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    amount: int

def pay(state: State) -> dict:
    return {"amount": state["amount"]}

g = StateGraph(State)
g.add_node("pay", pay)
g.add_edge(START, "pay")
g.add_edge("pay", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    amount: int
    currency: str

def pay(state: State) -> dict:
    cur = state["currency"]
    return {"amount": state["amount"], "currency": cur}

g = StateGraph(State)
g.add_node("pay", pay)
g.add_edge(START, "pay")
g.add_edge("pay", END)
""",
        ),
        _BenchCase(
            case_id="POS-16-misplaced-annotated-reducer-10302",
            category="reducer",
            description="LangGraph #10302: placing operator.add before trailing string doc silently drops reducer",
            expected_verdict=EpistemicVerdict.UNSAFE,
            expected_kinds=frozenset({FindingKind.REDUCER_DROPPED}),
            v1_src="""
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    events: Annotated[list[str], operator.add]

def log_event(state: State) -> dict:
    return {"events": ["ok"]}

g = StateGraph(State)
g.add_node("log_event", log_event)
g.add_edge(START, "log_event")
g.add_edge("log_event", END)
""",
            v2_src="""
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    events: Annotated[list[str], operator.add, "audit trail"]

def log_event(state: State) -> dict:
    return {"events": ["ok"]}

g = StateGraph(State)
g.add_node("log_event", log_event)
g.add_edge(START, "log_event")
g.add_edge("log_event", END)
""",
        ),
        # ---- 9 CLEAN NEGATIVE CONTROLS (SAFE, 0% FPR) ----
        _BenchCase(
            case_id="NEG-01-identical-workflow",
            category="clean_control",
            description="Identical v1 and v2 workflow -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src=_BASE_REFUND_V1,
            v2_src=_BASE_REFUND_V1,
        ),
        _BenchCase(
            case_id="NEG-02-post-interrupt-output-sort",
            category="clean_control",
            description="Sorting output decisions AFTER all interrupts preserves positional replay -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src=_BASE_REFUND_V1,
            v2_src=_BASE_REFUND_V1.replace(
                'return {"decisions": decisions}',
                'return {"decisions": sorted(decisions, key=lambda d: -d["amount"])}',
            ),
        ),
        _BenchCase(
            case_id="NEG-03-local-var-rename-and-comments",
            category="clean_control",
            description="Renaming local loop variables and adding comments -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src=_BASE_REFUND_V1,
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]

def review_refunds(state: State) -> dict:
    # Review every refund in arrival order
    results = []
    for item in state["refunds"]:
        decision = interrupt({"refund_id": item["id"], "amount": item["amount"]})
        results.append({"id": item["id"], "amount": item["amount"], "approved": decision})
    return {"decisions": results}

g = StateGraph(State)
g.add_node("review_refunds", review_refunds)
g.add_edge(START, "review_refunds")
g.add_edge("review_refunds", END)
""",
        ),
        _BenchCase(
            case_id="NEG-04-add-optional-field-with-default",
            category="clean_control",
            description="Adding an Optional/NotRequired state field read via state.get() -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src=_BASE_REFUND_V1,
            v2_src="""
from typing import Optional, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]
    reviewer_note: Optional[str]

def review_refunds(state: State) -> dict:
    note = state.get("reviewer_note", "")
    decisions = []
    for r in state["refunds"]:
        approved = interrupt({"refund_id": r["id"], "amount": r["amount"]})
        decisions.append({"id": r["id"], "amount": r["amount"], "approved": approved, "note": note})
    return {"decisions": decisions}

g = StateGraph(State)
g.add_node("review_refunds", review_refunds)
g.add_edge(START, "review_refunds")
g.add_edge("review_refunds", END)
""",
        ),
        _BenchCase(
            case_id="NEG-05-add-new-downstream-node",
            category="clean_control",
            description="Appending a new downstream audit node while keeping existing node unchanged -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src=_BASE_REFUND_V1,
            v2_src=_BASE_REFUND_V1.replace(
                'g.add_edge("review_refunds", END)',
                'def audit(state: State) -> dict:\n    return {}\ng.add_node("audit", audit)\ng.add_edge("review_refunds", "audit")\ng.add_edge("audit", END)',
            ),
        ),
        _BenchCase(
            case_id="NEG-06-pure-node-without-interrupts",
            category="clean_control",
            description="Refactoring a pure non-interrupting computation node -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    nums: list[int]
    total: int

def summarize(state: State) -> dict:
    return {"total": sum(state["nums"])}

g = StateGraph(State)
g.add_node("summarize", summarize)
g.add_edge(START, "summarize")
g.add_edge("summarize", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    nums: list[int]
    total: int

def summarize(state: State) -> dict:
    ordered = sorted(state["nums"])
    return {"total": sum(ordered)}

g = StateGraph(State)
g.add_node("summarize", summarize)
g.add_edge(START, "summarize")
g.add_edge("summarize", END)
""",
        ),
        _BenchCase(
            case_id="NEG-07-post-interrupt-summary-string",
            category="clean_control",
            description="Adding post-interrupt summary computation leaves all resume bindings identical -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src=_BASE_REFUND_V1,
            v2_src=_BASE_REFUND_V1.replace(
                'return {"decisions": decisions}',
                'approved_cnt = len([d for d in decisions if d["approved"]])\n    return {"decisions": decisions, "summary": f"{approved_cnt}"}',
            ),
        ),
        _BenchCase(
            case_id="NEG-08-identical-task-and-interrupt-order",
            category="clean_control",
            description="Keeping @task + interrupt call order identical while changing post-resume return -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.func import task

class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]

@task
def fetch_risk(refund_id: str) -> str:
    return refund_id

def review(state: State) -> dict:
    decisions = []
    for r in state["refunds"]:
        risk = fetch_risk(r["id"]).result()
        ok = interrupt({"id": r["id"], "risk": risk})
        decisions.append({"id": r["id"], "ok": ok})
    return {"decisions": decisions}

g = StateGraph(State)
g.add_node("review", review)
g.add_edge(START, "review")
g.add_edge("review", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.func import task

class State(TypedDict):
    refunds: list[dict]
    decisions: list[dict]

@task
def fetch_risk(refund_id: str) -> str:
    return refund_id

def review(state: State) -> dict:
    decisions = []
    for r in state["refunds"]:
        risk = fetch_risk(r["id"]).result()
        ok = interrupt({"id": r["id"], "risk": risk})
        decisions.append({"id": r["id"], "ok": bool(ok)})
    return {"decisions": list(reversed(decisions))}

g = StateGraph(State)
g.add_node("review", review)
g.add_edge(START, "review")
g.add_edge("review", END)
""",
        ),
        _BenchCase(
            case_id="NEG-09-safe-idempotent-add-messages-reducer",
            category="clean_control",
            description="Using idempotent add_messages reducer in final Annotated position -> SAFE",
            expected_verdict=EpistemicVerdict.SAFE,
            expected_kinds=frozenset(),
            v1_src="""
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]

def respond(state: State) -> dict:
    return {"messages": []}

g = StateGraph(State)
g.add_node("respond", respond)
g.add_edge(START, "respond")
g.add_edge("respond", END)
""",
            v2_src="""
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, "conversation history", add_messages]

def respond(state: State) -> dict:
    return {"messages": []}

g = StateGraph(State)
g.add_node("respond", respond)
g.add_edge(START, "respond")
g.add_edge("respond", END)
""",
        ),
        # ---- 3 HONEST-UNKNOWN EPISTEMIC SOUNDNESS CASES ----
        _BenchCase(
            case_id="UNK-01-opaque-helper-before-interrupt",
            category="honest_unknown",
            description="Opaque external helper call upstream of interrupt() MUST yield UNKNOWN (never SAFE)",
            expected_verdict=EpistemicVerdict.UNKNOWN,
            expected_kinds=frozenset({FindingKind.OPAQUE_PRE_INTERRUPT}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    refunds: list[dict]

def review(state: State) -> dict:
    ordered = external_ranker(state["refunds"])
    for r in ordered:
        _ = interrupt({"id": r["id"]})
    return {}

g = StateGraph(State)
g.add_node("review", review)
g.add_edge(START, "review")
g.add_edge("review", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    refunds: list[dict]

def review(state: State) -> dict:
    ordered = external_ranker_v2(state["refunds"])
    for r in ordered:
        _ = interrupt({"id": r["id"]})
    return {}

g = StateGraph(State)
g.add_node("review", review)
g.add_edge(START, "review")
g.add_edge("review", END)
""",
        ),
        _BenchCase(
            case_id="UNK-02-dynamic-eval-before-interrupt",
            category="honest_unknown",
            description="Dynamic eval/getattr upstream of interrupt() MUST yield UNKNOWN",
            expected_verdict=EpistemicVerdict.UNKNOWN,
            expected_kinds=frozenset({FindingKind.OPAQUE_PRE_INTERRUPT}),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    expr: str

def dynamic_node(state: State) -> dict:
    val = eval(state["expr"])
    _ = interrupt({"val": val})
    return {}

g = StateGraph(State)
g.add_node("dynamic_node", dynamic_node)
g.add_edge(START, "dynamic_node")
g.add_edge("dynamic_node", END)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class State(TypedDict):
    expr: str

def dynamic_node(state: State) -> dict:
    val = eval(state["expr"])
    _ = interrupt({"val": val})
    return {}

g = StateGraph(State)
g.add_node("dynamic_node", dynamic_node)
g.add_edge(START, "dynamic_node")
g.add_edge("dynamic_node", END)
""",
        ),
        _BenchCase(
            case_id="UNK-03-dynamic-add-node-topology",
            category="honest_unknown",
            description="Dynamic add_node(name_var, fn) prevents proving topology SAFE -> UNKNOWN",
            expected_verdict=EpistemicVerdict.UNKNOWN,
            expected_kinds=frozenset(),
            v1_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    x: int

def worker(state: State) -> dict:
    return {}

g = StateGraph(State)
for name in NODE_NAMES:
    g.add_node(name, worker)
""",
            v2_src="""
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    x: int

def worker(state: State) -> dict:
    return {}

g = StateGraph(State)
for name in NODE_NAMES:
    g.add_node(name, worker)
""",
        ),
    ]


def run_benchmark() -> BenchSummary:
    """Run the 28-case PauseDiffBench verification suite (0 LLMs, 0 GPUs)."""
    cases = _build_cases()
    results: list[BenchCaseResult] = []
    t_all = time.perf_counter()

    passed = 0
    pos_cases = 0
    tp_cases = 0
    finding_total = 0
    finding_hits = 0
    neg_total = 0
    fp = 0
    unk_total = 0
    unk_ok = 0

    for c in cases:
        t0 = time.perf_counter()
        rep = diff_workflow_sources(
            c.v1_src,
            c.v2_src,
            v1_path=f"{c.case_id}_v1.py",
            v2_path=f"{c.case_id}_v2.py",
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        actual_kinds = rep.finding_kinds
        ok = (rep.verdict == c.expected_verdict) and (actual_kinds == c.expected_kinds)
        if ok:
            passed += 1

        if c.expected_verdict == EpistemicVerdict.UNSAFE:
            # P2-03: Count positive cases once per case (pos + neg + unk == total), track finding recall separately!
            pos_cases += 1
            if ok:
                tp_cases += 1
            finding_total += len(c.expected_kinds)
            finding_hits += len(c.expected_kinds & actual_kinds)
        elif c.expected_verdict == EpistemicVerdict.SAFE:
            neg_total += 1
            if rep.verdict != EpistemicVerdict.SAFE or actual_kinds:
                fp += 1
        else:
            unk_total += 1
            if ok:
                unk_ok += 1

        results.append(
            BenchCaseResult(
                case_id=c.case_id,
                category=c.category,
                description=c.description,
                expected_verdict=c.expected_verdict,
                actual_verdict=rep.verdict,
                expected_kinds=sorted(k.value for k in c.expected_kinds),
                actual_kinds=sorted(k.value for k in actual_kinds),
                passed=ok,
                duration_ms=dt_ms,
            )
        )

    total_ms = (time.perf_counter() - t_all) * 1000.0
    n = len(cases)
    return BenchSummary(
        total_cases=n,
        passed_cases=passed,
        positive_cases=pos_cases,
        true_positives=tp_cases,
        finding_total=finding_total,
        finding_hits=finding_hits,
        negative_cases=neg_total,
        false_positives=fp,
        unknown_cases=unk_total,
        unknown_accurate=unk_ok,
        recall=(tp_cases / pos_cases) if pos_cases else 1.0,
        false_positive_rate=(fp / neg_total) if neg_total else 0.0,
        exact_set_accuracy=(passed / n) if n else 1.0,
        total_duration_ms=total_ms,
        results=results,
    )
