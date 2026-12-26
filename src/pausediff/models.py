"""Strictly typed Pydantic models and 3-valued epistemic soundness contracts for PauseDiff."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base model forbidding extra fields and non-finite floats."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class EpistemicVerdict(StrEnum):
    """Three-valued soundness lattice: never emit SAFE when unmodeled dynamics exist."""

    SAFE = "SAFE"
    UNSAFE = "UNSAFE"
    UNKNOWN = "UNKNOWN"


class FindingKind(StrEnum):
    """Exact taxonomy of durable-agent deployment compatibility pathologies."""

    ANSWER_REBOUND = "ANSWER_REBOUND"
    STALE_TASK_RESULT = "STALE_TASK_RESULT"
    MISSING_NODE = "MISSING_NODE"
    MISSING_EDGE_TARGET = "MISSING_EDGE_TARGET"
    EDGE_CHANGED = "EDGE_CHANGED"
    SCHEMA_DRIFT = "SCHEMA_DRIFT"
    REDUCER_DROPPED = "REDUCER_DROPPED"
    REDUCER_NON_IDEMPOTENT = "REDUCER_NON_IDEMPOTENT"
    INTERRUPT_COUNT_SHIFT = "INTERRUPT_COUNT_SHIFT"
    OPAQUE_PRE_INTERRUPT = "OPAQUE_PRE_INTERRUPT"


class ThreadImpactKind(StrEnum):
    """Per-thread impact classification for offline production checkpoint scanning."""

    COMPATIBLE = "COMPATIBLE"
    COMPLETED = "COMPLETED"
    ANSWER_REBOUND = "ANSWER_REBOUND"
    STALE_TASK_RESULT = "STALE_TASK_RESULT"
    MISSING_NODE = "MISSING_NODE"
    MISSING_EDGE_TARGET = "MISSING_EDGE_TARGET"
    SCHEMA_DRIFT = "SCHEMA_DRIFT"
    REDUCER_DROPPED = "REDUCER_DROPPED"
    REDUCER_NON_IDEMPOTENT = "REDUCER_NON_IDEMPOTENT"
    UNKNOWN = "UNKNOWN"


class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class LintRuleId(StrEnum):
    PD001_NONDETERMINISTIC_PRE_INTERRUPT = "PD001"
    PD002_UNGUARDED_SIDE_EFFECT = "PD002"
    PD003_MISPLACED_ANNOTATED_REDUCER = "PD003"
    PD004_NON_IDEMPOTENT_REDUCER = "PD004"
    PD005_OPAQUE_DYNAMIC_PRE_INTERRUPT = "PD005"


class StateFieldIR(StrictModel):
    """Extracted state schema field with reducer metadata and AST fingerprint."""

    name: str
    annotation: str
    required: bool = True
    has_default: bool = False
    reducer_name: str | None = None
    reducer_fingerprint: str | None = None
    misplaced_reducer: bool = False
    misplaced_reducer_name: str | None = None
    line: int = Field(default=1, ge=1)


class InterruptSiteIR(StrictModel):
    """Static AST representation of an `interrupt(...)` call site."""

    site_index: int = Field(ge=0)
    line: int = Field(ge=1)
    column: int = Field(ge=0)
    payload_expr: str
    response_schema_expr: str | None = None
    target_var: str | None = None
    in_loop: bool = False
    in_conditional: bool = False
    loop_iter_expr: str | None = None
    condition_expr: str | None = None


class TaskCallSiteIR(StrictModel):
    """Static AST representation of a `@task` invocation site."""

    site_index: int = Field(ge=0)
    line: int = Field(ge=1)
    column: int = Field(ge=0)
    task_name: str
    args_expr: str
    target_var: str | None = None
    in_loop: bool = False
    in_conditional: bool = False
    loop_iter_expr: str | None = None


class TaskIR(StrictModel):
    """Compiled static metadata for a `@task` function definition."""

    name: str
    line: int = Field(default=1, ge=1)
    contains_interrupt: bool = False
    source_code: str = ""


class OpaqueConstructIR(StrictModel):
    """Any dynamic/unmodeled construct upstream of or co-looping with an interrupt or task call."""

    line: int = Field(ge=1)
    column: int = Field(ge=0)
    kind: str
    detail: str


class NodeIR(StrictModel):
    """Compiled static representation of a workflow node function."""

    node_name: str
    function_name: str
    line: int = Field(default=1, ge=1)
    state_param: str = "state"
    interrupts: list[InterruptSiteIR] = Field(default_factory=list)
    task_calls: list[TaskCallSiteIR] = Field(default_factory=list)
    opaque_pre_interrupt: list[OpaqueConstructIR] = Field(default_factory=list)
    unresolved_calls: list[OpaqueConstructIR] = Field(default_factory=list)
    command_goto_targets: list[str] = Field(default_factory=list)
    send_targets: list[str] = Field(default_factory=list)
    dynamic_routes: list[str] = Field(default_factory=list)
    writes_channels: list[str] = Field(default_factory=list)
    reads_channels: list[str] = Field(default_factory=list)
    hard_reads_channels: list[str] = Field(default_factory=list)
    soft_reads_channels: list[str] = Field(default_factory=list)
    interrupt_aliases: list[str] = Field(default_factory=list)
    source_code: str = ""
    has_retry_policy: bool = False


class EdgeIR(StrictModel):
    """Directed graph edge between workflow nodes."""

    source: str
    target: str
    conditional: bool = False


class WorkflowIR(StrictModel):
    """Complete compiled static IR of a LangGraph / durable Python agent workflow."""

    source_path: str
    state_class_name: str | None = None
    is_pydantic_state: bool = False
    state_fields: dict[str, StateFieldIR] = Field(default_factory=dict)
    task_functions: list[str] = Field(default_factory=list)
    tasks: dict[str, TaskIR] = Field(default_factory=dict)
    nodes: dict[str, NodeIR] = Field(default_factory=dict)
    edges: list[EdgeIR] = Field(default_factory=list)
    parse_errors: list[str] = Field(default_factory=list)
    dynamic_graph_warnings: list[str] = Field(default_factory=list)


class ReplayBinding(StrictModel):
    """Single positional interrupt or @task binding observed during replay."""

    index: int = Field(ge=0)
    kind: str  # "interrupt" or "task"
    name: str
    payload: Any
    response_schema: str | None = None
    answer_or_result: Any = None


class ReplayWitness(StrictModel):
    """Concrete minimal counterexample proving semantic divergence between v1 and v2."""

    node_name: str
    initial_state: dict[str, Any]
    persisted_answers: list[Any] = Field(default_factory=list)
    persisted_task_results: list[Any] = Field(default_factory=list)
    next_resume_answer: Any = None
    v1_bindings: list[ReplayBinding] = Field(default_factory=list)
    v2_bindings: list[ReplayBinding] = Field(default_factory=list)
    v1_output: dict[str, Any] = Field(default_factory=dict)
    v2_output: dict[str, Any] = Field(default_factory=dict)
    divergence_index: int = Field(default=0, ge=0)
    explanation: str


class DiffFinding(StrictModel):
    """Single backward-compatibility finding between workflow v1 and v2."""

    kind: FindingKind
    severity: Severity
    node_name: str | None = None
    field_name: str | None = None
    line_v1: int | None = None
    line_v2: int | None = None
    message: str
    recommendation: str
    witness: ReplayWitness | None = None


class DiffReport(StrictModel):
    """Complete differential backward-compatibility verification report."""

    v1_path: str
    v2_path: str
    verdict: EpistemicVerdict
    replay_bound_items: int = Field(default=3, ge=1)
    replay_cases_evaluated: int = Field(default=0, ge=0)
    exploration_truncated: bool = False
    input_errors: list[str] = Field(default_factory=list)
    findings: list[DiffFinding] = Field(default_factory=list)
    unknown_reasons: list[str] = Field(default_factory=list)
    schema_unchanged: bool = True
    node_names_unchanged: bool = True
    interrupt_counts_unchanged: bool = True

    @property
    def finding_kinds(self) -> set[FindingKind]:
        return {f.kind for f in self.findings}


class PendingTaskRecord(StrictModel):
    """Task-scoped checkpoint replay state preserving per-task isolation (P0-19)."""

    task_id: str
    task_path: str = ""
    node_name: str | None = None
    input_state: dict[str, Any] | None = None
    resume_values: list[Any] = Field(default_factory=list)
    interrupts: list[dict[str, Any]] = Field(default_factory=list)
    cached_results: dict[int, Any] = Field(default_factory=dict)
    completed: bool = False
    decode_warnings: list[str] = Field(default_factory=list)


class CheckpointThreadRecord(StrictModel):
    """Decoded read-only snapshot of a LangGraph thread checkpoint."""

    thread_id: str
    checkpoint_ns: str = ""
    checkpoint_id: str
    parent_checkpoint_id: str | None = None
    pending_nodes: list[str] = Field(default_factory=list)
    channel_values: dict[str, Any] = Field(default_factory=dict)
    pending_interrupts: list[dict[str, Any]] = Field(default_factory=list)
    persisted_resume_values: list[Any] = Field(default_factory=list)
    persisted_task_returns: list[tuple[int, Any]] = Field(default_factory=list)
    pending_tasks: list[PendingTaskRecord] = Field(default_factory=list)
    is_completed: bool = False
    serde_format: str = "msgpack"
    decode_warnings: list[str] = Field(default_factory=list)


class ThreadImpactResult(StrictModel):
    """Impact assessment of deploying v2 over one live suspended production thread."""

    thread_id: str
    checkpoint_ns: str = ""
    checkpoint_id: str
    pending_nodes: list[str] = Field(default_factory=list)
    impact: ThreadImpactKind
    reason: str
    witness: ReplayWitness | None = None


class ScanReport(StrictModel):
    """Offline production checkpoint blast-radius scan report."""

    checkpoint_source: str
    v1_path: str
    v2_path: str
    verdict: EpistemicVerdict
    total_threads: int = Field(ge=0)
    completed_threads_skipped: int = Field(default=0, ge=0)
    impact_counts: dict[ThreadImpactKind, int] = Field(default_factory=dict)
    threads: list[ThreadImpactResult] = Field(default_factory=list)
    input_errors: list[str] = Field(default_factory=list)
    decode_errors: list[str] = Field(default_factory=list)


class LintFinding(StrictModel):
    """Static AST replay-determinism or reducer-safety finding."""

    rule_id: LintRuleId
    severity: Severity
    file_path: str
    line: int = Field(ge=1)
    column: int = Field(ge=0)
    symbol: str
    message: str
    suggestion: str


class LintReport(StrictModel):
    """Aggregated static AST replay-determinism lint report."""

    files_scanned: int = Field(ge=0)
    parse_errors: list[str] = Field(default_factory=list)
    findings: list[LintFinding] = Field(default_factory=list)


class BenchCaseResult(StrictModel):
    """Result of one PauseDiffBench verification case."""

    case_id: str
    category: str
    description: str
    expected_verdict: EpistemicVerdict
    actual_verdict: EpistemicVerdict
    expected_kinds: list[str]
    actual_kinds: list[str]
    passed: bool
    duration_ms: float = Field(ge=0.0)


class BenchSummary(StrictModel):
    """Summary of the PauseDiffBench verification suite."""

    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    positive_cases: int = Field(ge=0)
    true_positives: int = Field(ge=0)
    finding_total: int = Field(default=0, ge=0)
    finding_hits: int = Field(default=0, ge=0)
    negative_cases: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    unknown_cases: int = Field(ge=0)
    unknown_accurate: int = Field(ge=0)
    recall: float = Field(ge=0.0, le=1.0)
    false_positive_rate: float = Field(ge=0.0, le=1.0)
    exact_set_accuracy: float = Field(ge=0.0, le=1.0)
    total_duration_ms: float = Field(ge=0.0)
    results: list[BenchCaseResult] = Field(default_factory=list)
