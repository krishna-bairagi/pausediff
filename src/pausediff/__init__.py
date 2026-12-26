"""PauseDiff: Zero-LLM backward-compatibility & semantic-replay verifier for durable AI agents."""

from pausediff.bench.suite import run_benchmark
from pausediff.checkpoint.sqlite_scanner import (
    load_json_checkpoints,
    load_sqlite_checkpoints,
    scan_checkpoints,
)
from pausediff.diff.automata import diff_workflow_files, diff_workflow_sources, diff_workflows
from pausediff.diff.replay_oracle import (
    NodeReplayOutcome,
    evaluate_node_on_checkpoint,
    generate_reproducer_script,
    verify_node_replay_compatibility,
)
from pausediff.ir.workflow_compiler import compile_workflow_file, compile_workflow_source
from pausediff.lint.replay_linter import iter_python_files, lint_paths, lint_source
from pausediff.models import (
    BenchCaseResult,
    BenchSummary,
    CheckpointThreadRecord,
    DiffFinding,
    DiffReport,
    EdgeIR,
    EpistemicVerdict,
    FindingKind,
    InterruptSiteIR,
    LintFinding,
    LintReport,
    LintRuleId,
    NodeIR,
    OpaqueConstructIR,
    ReplayBinding,
    ReplayWitness,
    ScanReport,
    Severity,
    StateFieldIR,
    TaskCallSiteIR,
    ThreadImpactKind,
    ThreadImpactResult,
    WorkflowIR,
)

__version__ = "0.1.0"

__all__ = [
    "BenchCaseResult",
    "BenchSummary",
    "CheckpointThreadRecord",
    "DiffFinding",
    "DiffReport",
    "EdgeIR",
    "EpistemicVerdict",
    "FindingKind",
    "InterruptSiteIR",
    "LintFinding",
    "LintReport",
    "LintRuleId",
    "NodeIR",
    "NodeReplayOutcome",
    "OpaqueConstructIR",
    "ReplayBinding",
    "ReplayWitness",
    "ScanReport",
    "Severity",
    "StateFieldIR",
    "TaskCallSiteIR",
    "ThreadImpactKind",
    "ThreadImpactResult",
    "WorkflowIR",
    "__version__",
    "compile_workflow_file",
    "compile_workflow_source",
    "diff_workflow_files",
    "diff_workflow_sources",
    "diff_workflows",
    "evaluate_node_on_checkpoint",
    "generate_reproducer_script",
    "iter_python_files",
    "lint_paths",
    "lint_source",
    "load_json_checkpoints",
    "load_sqlite_checkpoints",
    "run_benchmark",
    "scan_checkpoints",
    "verify_node_replay_compatibility",
]
