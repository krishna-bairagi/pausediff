"""Engine 2: Differential checkpoint automata & topology/schema/reducer compatibility verifier.

Combines structural graph diffing (missing/renamed nodes, edge endpoint validation, edge
changes, deleted Command/Send targets, schema & type drift, reducer replacement/fingerprints,
misplaced Annotated reducers #10302, non-idempotent retry reducers) with Engine 3's
suspension-driven bounded symbolic replay evaluator under a strict 3-valued epistemic contract:
  - `UNSAFE`: at least one concrete compatibility violation proven (exit 1)
  - `UNKNOWN`: zero concrete violations, but dynamic topology, opaque pre-interrupt calls,
    parse/input errors, or truncated search prevent proving `SAFE` (exit 3 in strict mode)
  - `SAFE`: topology, schema, reducers, and bounded positional replay all verified clean (exit 0)
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from pausediff.diff.replay_oracle import verify_node_replay_compatibility
from pausediff.ir.workflow_compiler import compile_workflow_file, compile_workflow_source
from pausediff.models import (
    DiffFinding,
    DiffReport,
    EpistemicVerdict,
    FindingKind,
    Severity,
    WorkflowIR,
)

_NON_IDEMPOTENT_REDUCER_LEAVES: frozenset[str] = frozenset({"add", "operator.add"})
_SPECIAL_NODES: frozenset[str] = frozenset({"__start__", "__end__", "START", "END"})


def _normalize_annotation(ann: str) -> str:
    return re.sub(r"\s+", "", ann)


def _extract_value_type(ann: str) -> str:
    """Extract the underlying value type from `Annotated[T, ...]` (ignoring doc metadata)."""
    try:
        expr = ast.parse(ann, mode="eval").body
    except SyntaxError:
        return _normalize_annotation(ann)
    while isinstance(expr, ast.Subscript):
        base = ast.unparse(expr.value).split(".")[-1]
        if base == "Annotated" and isinstance(expr.slice, ast.Tuple) and expr.slice.elts:
            expr = expr.slice.elts[0]
            continue
        break
    return _normalize_annotation(ast.unparse(expr))


def _is_non_idempotent_reducer(reducer_name: str | None) -> bool:
    if not reducer_name:
        return False
    leaf = reducer_name.split(".")[-1]
    return reducer_name in _NON_IDEMPOTENT_REDUCER_LEAVES or leaf == "add"


def diff_workflows(
    v1: WorkflowIR,
    v2: WorkflowIR,
    *,
    bound_items: int = 3,
) -> DiffReport:
    """Verify backward-compatibility of deploying workflow `v2` over suspended `v1` checkpoints."""
    findings: list[DiffFinding] = []
    unknown_reasons: list[str] = []
    input_errors: list[str] = [*v1.parse_errors, *v2.parse_errors]

    # P1-04: Never fabricate MISSING_NODE findings when either input failed to parse!
    if input_errors:
        for err in input_errors:
            unknown_reasons.append(f"Parse error: {err}")
        return DiffReport(
            v1_path=v1.source_path,
            v2_path=v2.source_path,
            verdict=EpistemicVerdict.UNKNOWN,
            replay_bound_items=bound_items,
            replay_cases_evaluated=0,
            exploration_truncated=False,
            input_errors=input_errors,
            findings=[],
            unknown_reasons=unknown_reasons,
            schema_unchanged=False,
            node_names_unchanged=False,
            interrupt_counts_unchanged=False,
        )

    for warn in v1.dynamic_graph_warnings + v2.dynamic_graph_warnings:
        unknown_reasons.append(f"Dynamic graph topology: {warn}")

    # 1. Node topology diff: missing / renamed nodes
    v1_nodes = set(v1.nodes.keys())
    v2_nodes = set(v2.nodes.keys())
    removed_nodes = sorted(v1_nodes - v2_nodes)
    node_names_unchanged = v1_nodes == v2_nodes

    for rnode in removed_nodes:
        nir = v1.nodes[rnode]
        findings.append(
            DiffFinding(
                kind=FindingKind.MISSING_NODE,
                severity=Severity.CRITICAL,
                node_name=rnode,
                line_v1=nir.line,
                message=(
                    f"Node `{rnode}` existed in v1 (line {nir.line}) but was removed or renamed "
                    "in v2. Any suspended thread with pending writes or frontier at this node "
                    "will silently drop pending work or fail on resume."
                ),
                recommendation=(
                    f"Keep `{rnode}` as a compatibility alias forwarding to the new node until "
                    "all in-flight v1 threads drain."
                ),
            )
        )

    # 1b. Validate Command(goto=...) and Send(...) targets + surface dynamic routes (P1-03, Claude P1-1)
    for nname, nir2 in sorted(v2.nodes.items()):
        for tgt in sorted(set(nir2.command_goto_targets) | set(nir2.send_targets)):
            if tgt not in v2_nodes and tgt not in _SPECIAL_NODES:
                findings.append(
                    DiffFinding(
                        kind=FindingKind.MISSING_EDGE_TARGET,
                        severity=Severity.HIGH,
                        node_name=nname,
                        line_v2=nir2.line,
                        message=(
                            f"Node `{nname}` routes via Command/Send to `{tgt}`, which is not "
                            "registered in v2's graph topology."
                        ),
                        recommendation=f"Register node `{tgt}` via `add_node` or fix the route target.",
                    )
                )
        for dyn in nir2.dynamic_routes:
            unknown_reasons.append(f"Node `{nname}` has dynamic route target: {dyn}")

    for nname, nir1 in sorted(v1.nodes.items()):
        for dyn in nir1.dynamic_routes:
            if nname in v2_nodes:
                unknown_reasons.append(f"Node `{nname}` (v1) has dynamic route target: {dyn}")

    # 1c. Validate ALL v2 edges (P0-06) and diff outgoing edges on common nodes (Claude P1-2)
    valid_v2_sources = v2_nodes | {"__start__", "START"}
    valid_v2_targets = v2_nodes | {"__end__", "END"}
    seen_missing_edge_keys: set[tuple[str, str]] = set()
    for edge in v2.edges:
        if edge.source not in valid_v2_sources and edge.source not in _SPECIAL_NODES:
            key = (edge.source, edge.target)
            if key not in seen_missing_edge_keys:
                seen_missing_edge_keys.add(key)
                findings.append(
                    DiffFinding(
                        kind=FindingKind.MISSING_EDGE_TARGET,
                        severity=Severity.HIGH,
                        node_name=edge.source,
                        message=(
                            f"Edge source `{edge.source}` (to `{edge.target}`) is not registered "
                            "in v2's graph topology."
                        ),
                        recommendation=f"Register node `{edge.source}` via `add_node` or remove the edge.",
                    )
                )
        if edge.target not in valid_v2_targets:
            key = (edge.source, edge.target)
            if key not in seen_missing_edge_keys:
                seen_missing_edge_keys.add(key)
                src_node = v2.nodes.get(edge.source)
                findings.append(
                    DiffFinding(
                        kind=FindingKind.MISSING_EDGE_TARGET,
                        severity=Severity.HIGH,
                        node_name=edge.source if edge.source in v2_nodes else None,
                        line_v2=src_node.line if src_node else None,
                        message=(
                            f"Edge `{edge.source}` -> `{edge.target}` points to an unregistered "
                            "node in v2's graph topology."
                        ),
                        recommendation=f"Register node `{edge.target}` via `add_node` or fix the edge target.",
                    )
                )

    # Diff outgoing edges from common nodes (excluding edges solely involving brand-new nodes if v1 had no edge)
    common_nodes = sorted(v1_nodes & v2_nodes)
    v1_out_edges: dict[str, set[tuple[str, bool]]] = {n: set() for n in common_nodes}
    v2_out_edges: dict[str, set[tuple[str, bool]]] = {n: set() for n in common_nodes}
    for e in v1.edges:
        if e.source in v1_out_edges:
            v1_out_edges[e.source].add((e.target, e.conditional))
    for e in v2.edges:
        if e.source in v2_out_edges:
            v2_out_edges[e.source].add((e.target, e.conditional))

    for nname in common_nodes:
        removed_edges = v1_out_edges[nname] - v2_out_edges[nname]
        # Ignore benign case where v1 routed directly to END and v2 appended a new downstream node
        # ONLY if v2's new node doesn't break suspended v1 nodes — wait: wait! In NEG-05:
        # v1 had review -> END; v2 added audit_node and changed review -> audit_node -> END!
        # Let's check: in NEG-05, `review` has an interrupt and previously routed to END, and v2
        # added `audit` after `review`! Let's check whether NEG-05 changes `review -> END` to `review -> audit`!
        for tgt, cond in sorted(removed_edges):
            if tgt in removed_nodes:
                continue  # Already reported as MISSING_NODE
            # If v2 kept a valid path or replaced an edge to another EXISTING v1 node -> EDGE_CHANGED!
            # Wait: what about v1 `add_edge("ask", "apply")` -> v2 `add_edge("ask", "audit")` where
            # `apply` still exists? Definitely EDGE_CHANGED!
            # What about v1 `add_edge("review", END)` -> v2 `add_edge("review", "audit")`?
            # If `tgt` was a real v1 node (not END), changing the route away from an existing v1 node
            # or removing a conditional branch is ALWAYS an edge change.
            if tgt not in ("__end__", "END"):
                findings.append(
                    DiffFinding(
                        kind=FindingKind.EDGE_CHANGED,
                        severity=Severity.HIGH,
                        node_name=nname,
                        line_v1=v1.nodes[nname].line,
                        line_v2=v2.nodes[nname].line,
                        message=(
                            f"Outgoing {'conditional ' if cond else ''}edge `{nname}` -> `{tgt}` "
                            "was removed or rerouted in v2."
                        ),
                        recommendation=(
                            "Preserve existing outgoing routes for in-flight threads or gate the "
                            "new route behind a state version field."
                        ),
                    )
                )

    # 2. State schema & Annotated reducer diff (P0-07, P0-08, Claude P1-3, P1-4)
    schema_unchanged = True
    for fname, f1 in sorted(v1.state_fields.items()):
        f2 = v2.state_fields.get(fname)
        if f2 is None:
            schema_unchanged = False
            findings.append(
                DiffFinding(
                    kind=FindingKind.SCHEMA_DRIFT,
                    severity=Severity.HIGH,
                    field_name=fname,
                    line_v1=f1.line,
                    message=(
                        f"State field `{fname}` removed in v2. Suspended v1 checkpoints persist "
                        "values in this channel that v2 nodes no longer declare."
                    ),
                    recommendation=(
                        f"Retain `{fname}` as optional during rollout or migrate checkpoints before removing."
                    ),
                )
            )
            continue

        ann1 = _extract_value_type(f1.annotation)
        ann2 = _extract_value_type(f2.annotation)
        if ann1 != ann2:
            schema_unchanged = False

        # LangGraph #10302: reducer silently dropped because it is no longer last in Annotated[...]
        if f2.misplaced_reducer:
            schema_unchanged = False
            findings.append(
                DiffFinding(
                    kind=FindingKind.REDUCER_DROPPED,
                    severity=Severity.CRITICAL,
                    field_name=fname,
                    line_v1=f1.line,
                    line_v2=f2.line,
                    message=(
                        f"State field `{fname}` has misplaced reducer `{f2.misplaced_reducer_name}` "
                        "not in the final `Annotated[...]` metadata position (LangGraph #10302). "
                        "LangGraph silently ignores it and reverts to Last-Write-Wins overwrite."
                    ),
                    recommendation=(
                        f"Move `{f2.misplaced_reducer_name}` to the final metadata position: "
                        f"`Annotated[..., {f2.misplaced_reducer_name}]`."
                    ),
                )
            )
        elif f1.reducer_name and not f2.reducer_name:
            schema_unchanged = False
            findings.append(
                DiffFinding(
                    kind=FindingKind.REDUCER_DROPPED,
                    severity=Severity.HIGH,
                    field_name=fname,
                    line_v1=f1.line,
                    line_v2=f2.line,
                    message=(
                        f"State field `{fname}` dropped reducer `{f1.reducer_name}` in v2, "
                        "changing channel semantics from merge/append to overwrite."
                    ),
                    recommendation=f"Restore reducer `{f1.reducer_name}` or version the state channel.",
                )
            )
        elif (f1.reducer_name or f2.reducer_name) and (
            f1.reducer_name != f2.reducer_name or f1.reducer_fingerprint != f2.reducer_fingerprint
        ):
            # P0-08: Reducer replaced (including lambda body change or add_messages -> operator.add)
            schema_unchanged = False
            findings.append(
                DiffFinding(
                    kind=FindingKind.SCHEMA_DRIFT,
                    severity=Severity.HIGH,
                    field_name=fname,
                    line_v1=f1.line,
                    line_v2=f2.line,
                    message=(
                        f"State field `{fname}` changed reducer from `{f1.reducer_name}` to "
                        f"`{f2.reducer_name}` (fingerprint changed), altering channel merge "
                        "semantics for resumed checkpoints."
                    ),
                    recommendation="Keep reducer semantics stable during rollout or version the channel.",
                )
            )
        elif ann1 != ann2:
            # P0-07: Field type annotation changed (e.g., `int` -> `str`, `list[str]` -> `list[dict]`)
            findings.append(
                DiffFinding(
                    kind=FindingKind.SCHEMA_DRIFT,
                    severity=Severity.HIGH,
                    field_name=fname,
                    line_v1=f1.line,
                    line_v2=f2.line,
                    message=(
                        f"State field `{fname}` changed type annotation from `{f1.annotation}` "
                        f"to `{f2.annotation}`. Persisted v1 checkpoint values may fail validation "
                        "or raise runtime TypeError/AttributeError on resume."
                    ),
                    recommendation=(
                        f"Widen `{fname}` to a backward-compatible union or migrate checkpoints first."
                    ),
                )
            )

    # New fields in v2 (P0-07, P1-02, Claude P1-4)
    for fname, f2 in sorted(v2.state_fields.items()):
        if fname not in v1.state_fields:
            schema_unchanged = False
            if f2.required and not f2.has_default:
                if v2.is_pydantic_state:
                    # Pydantic BaseModel validates ALL required fields on load regardless of readers!
                    findings.append(
                        DiffFinding(
                            kind=FindingKind.SCHEMA_DRIFT,
                            severity=Severity.HIGH,
                            field_name=fname,
                            line_v2=f2.line,
                            message=(
                                f"v2 Pydantic state added required field `{fname}` without a default. "
                                "Suspended v1 checkpoints lack this field and fail model validation on resume."
                            ),
                            recommendation=f"Provide a default value for `{fname}` on the Pydantic model.",
                        )
                    )
                else:
                    # TypedDict: ONLY flag unguarded hard reads (`state["f"]` / `state.f`), NEVER `.get()`!
                    hard_readers = sorted(
                        n for n, nir in v2.nodes.items() if fname in nir.hard_reads_channels
                    )
                    if hard_readers:
                        findings.append(
                            DiffFinding(
                                kind=FindingKind.SCHEMA_DRIFT,
                                severity=Severity.HIGH,
                                field_name=fname,
                                line_v2=f2.line,
                                message=(
                                    f"v2 added required state field `{fname}` (without default) read "
                                    f"unguarded by node(s) {', '.join(hard_readers)}. Suspended v1 "
                                    f"checkpoints lack `{fname}` and will raise KeyError on resume."
                                ),
                                recommendation=(
                                    f"Make `{fname}` NotRequired and read via `state.get({fname!r}, default)`."
                                ),
                            )
                        )
            if f2.misplaced_reducer:
                findings.append(
                    DiffFinding(
                        kind=FindingKind.REDUCER_DROPPED,
                        severity=Severity.CRITICAL,
                        field_name=fname,
                        line_v2=f2.line,
                        message=(
                            f"New state field `{fname}` has misplaced reducer `{f2.misplaced_reducer_name}` "
                            "not in the final `Annotated[...]` position (LangGraph #10302)."
                        ),
                        recommendation=(
                            f"Place `{f2.misplaced_reducer_name}` as the last `Annotated` metadata item."
                        ),
                    )
                )

    # Check non-idempotent `operator.add` reducer introduced or written by retryable/interruptible nodes
    for fname, f2 in sorted(v2.state_fields.items()):
        if _is_non_idempotent_reducer(f2.reducer_name):
            prev_f1 = v1.state_fields.get(fname)
            newly_non_idemp = prev_f1 is None or not _is_non_idempotent_reducer(
                prev_f1.reducer_name
            )
            writers = sorted(
                n
                for n, nir in v2.nodes.items()
                if fname in nir.writes_channels and (nir.has_retry_policy or bool(nir.interrupts))
            )
            if newly_non_idemp and writers:
                findings.append(
                    DiffFinding(
                        kind=FindingKind.REDUCER_NON_IDEMPOTENT,
                        severity=Severity.HIGH,
                        field_name=fname,
                        line_v2=f2.line,
                        message=(
                            f"Channel `{fname}` uses non-idempotent reducer `{f2.reducer_name}` "
                            f"written by retryable/interruptible node(s) {', '.join(writers)}. "
                            "Replays or retries append duplicate entries."
                        ),
                        recommendation="Use an ID-deduplicating reducer (e.g. `add_messages` or keyed merge).",
                    )
                )

    # 3. Per-node suspension-driven bounded symbolic replay verification
    interrupt_counts_unchanged = True
    total_replay_cases = 0
    exploration_truncated = False
    task_names_v1 = set(v1.task_functions)
    task_names_v2 = set(v2.task_functions)

    for nname in common_nodes:
        nir1 = v1.nodes[nname]
        nir2 = v2.nodes[nname]
        if len(nir1.interrupts) != len(nir2.interrupts):
            interrupt_counts_unchanged = False

        outcome = verify_node_replay_compatibility(
            nir1,
            nir2,
            task_names_v1=task_names_v1,
            task_names_v2=task_names_v2,
            tasks_v1=v1.tasks,
            tasks_v2=v2.tasks,
            bound_items=bound_items,
        )
        total_replay_cases += outcome.cases_evaluated
        exploration_truncated = exploration_truncated or outcome.truncated

        if outcome.answer_rebound_witness is not None:
            w = outcome.answer_rebound_witness
            findings.append(
                DiffFinding(
                    kind=FindingKind.ANSWER_REBOUND,
                    severity=Severity.CRITICAL,
                    node_name=nname,
                    line_v1=nir1.line,
                    line_v2=nir2.line,
                    message=(
                        f"Positional interrupt answer rebinding in node `{nname}`: {w.explanation}"
                    ),
                    recommendation=(
                        "Preserve exact pre-interrupt iteration & branching order for in-flight "
                        "threads, or version the node name / drain suspended checkpoints before deploy."
                    ),
                    witness=w,
                )
            )
        if outcome.stale_task_witness is not None:
            tw = outcome.stale_task_witness
            findings.append(
                DiffFinding(
                    kind=FindingKind.STALE_TASK_RESULT,
                    severity=Severity.CRITICAL,
                    node_name=nname,
                    line_v1=nir1.line,
                    line_v2=nir2.line,
                    message=(
                        f"Stale positional `@task` cache misbinding in node `{nname}`: {tw.explanation}"
                    ),
                    recommendation=(
                        "Do not reorder, insert, or remove calls to the same `@task` ahead of an "
                        "active `interrupt()` without draining existing threads."
                    ),
                    witness=tw,
                )
            )
        # Emit INTERRUPT_COUNT_SHIFT if v1 had interrupts and static count changed without ANSWER_REBOUND
        if (
            len(nir1.interrupts) > 0
            and len(nir1.interrupts) != len(nir2.interrupts)
            and outcome.answer_rebound_witness is None
            and outcome.verdict != EpistemicVerdict.UNKNOWN
        ):
            findings.append(
                DiffFinding(
                    kind=FindingKind.INTERRUPT_COUNT_SHIFT,
                    severity=Severity.HIGH,
                    node_name=nname,
                    line_v1=nir1.line,
                    line_v2=nir2.line,
                    message=(
                        f"Node `{nname}` static interrupt() site count changed from "
                        f"{len(nir1.interrupts)} to {len(nir2.interrupts)}."
                    ),
                    recommendation="Verify branch reachability or drain in-flight checkpoints.",
                )
            )
        # Claude P0-7: NEVER drop UNKNOWN even if unknown_reason is empty!
        if outcome.verdict == EpistemicVerdict.UNKNOWN:
            reason = outcome.unknown_reason or f"Replay oracle returned UNKNOWN for node `{nname}`"
            unknown_reasons.append(reason)
            if nir1.opaque_pre_interrupt or nir2.opaque_pre_interrupt:
                # P1-19: Attribute line_v1 and line_v2 accurately to the version(s) that own it!
                line_v1 = nir1.opaque_pre_interrupt[0].line if nir1.opaque_pre_interrupt else None
                line_v2 = nir2.opaque_pre_interrupt[0].line if nir2.opaque_pre_interrupt else None
                findings.append(
                    DiffFinding(
                        kind=FindingKind.OPAQUE_PRE_INTERRUPT,
                        severity=Severity.MEDIUM,
                        node_name=nname,
                        line_v1=line_v1,
                        line_v2=line_v2,
                        message=reason,
                        recommendation=(
                            "Wrap external calls ahead of `interrupt()` in deterministic `@task` "
                            "wrappers or drain threads before modifying this node."
                        ),
                    )
                )

    # Claude P0-7: Empty graphs with zero findings cannot be certified SAFE!
    if (not v1.nodes or not v2.nodes) and not findings:
        unknown_reasons.append(
            "No workflow nodes extracted from one or both workflow sources; cannot certify SAFE."
        )

    # 4. Compute strict 3-valued epistemic verdict
    concrete_unsafe_kinds = {
        FindingKind.ANSWER_REBOUND,
        FindingKind.STALE_TASK_RESULT,
        FindingKind.MISSING_NODE,
        FindingKind.MISSING_EDGE_TARGET,
        FindingKind.EDGE_CHANGED,
        FindingKind.SCHEMA_DRIFT,
        FindingKind.REDUCER_DROPPED,
        FindingKind.REDUCER_NON_IDEMPOTENT,
        FindingKind.INTERRUPT_COUNT_SHIFT,
    }
    has_unsafe = any(f.kind in concrete_unsafe_kinds for f in findings)
    if has_unsafe:
        verdict = EpistemicVerdict.UNSAFE
    elif unknown_reasons or exploration_truncated:
        verdict = EpistemicVerdict.UNKNOWN
    else:
        verdict = EpistemicVerdict.SAFE

    return DiffReport(
        v1_path=v1.source_path,
        v2_path=v2.source_path,
        verdict=verdict,
        replay_bound_items=bound_items,
        replay_cases_evaluated=total_replay_cases,
        exploration_truncated=exploration_truncated,
        input_errors=input_errors,
        findings=findings,
        unknown_reasons=unknown_reasons,
        schema_unchanged=schema_unchanged,
        node_names_unchanged=node_names_unchanged,
        interrupt_counts_unchanged=interrupt_counts_unchanged,
    )


def diff_workflow_sources(
    v1_source: str | bytes,
    v2_source: str | bytes,
    *,
    v1_path: str = "<v1>",
    v2_path: str = "<v2>",
    bound_items: int = 3,
) -> DiffReport:
    """Compile and verify backward-compatibility of two Python workflow source strings."""
    ir1 = compile_workflow_source(v1_source, source_path=v1_path)
    ir2 = compile_workflow_source(v2_source, source_path=v2_path)
    return diff_workflows(ir1, ir2, bound_items=bound_items)


def diff_workflow_files(
    v1_file: Path,
    v2_file: Path,
    *,
    bound_items: int = 3,
) -> DiffReport:
    """Compile and verify backward-compatibility of two Python workflow files (non-executing)."""
    ir1 = compile_workflow_file(v1_file)
    ir2 = compile_workflow_file(v2_file)
    return diff_workflows(ir1, ir2, bound_items=bound_items)
