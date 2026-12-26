"""Engines 2 & 3: Differential checkpoint automata, bounded symbolic replay, and witness synthesis."""

from pausediff.diff.automata import diff_workflow_files, diff_workflow_sources, diff_workflows
from pausediff.diff.replay_oracle import (
    NodeReplayOutcome,
    evaluate_node_on_checkpoint,
    generate_reproducer_script,
    verify_node_replay_compatibility,
)

__all__ = [
    "NodeReplayOutcome",
    "diff_workflow_files",
    "diff_workflow_sources",
    "diff_workflows",
    "evaluate_node_on_checkpoint",
    "generate_reproducer_script",
    "verify_node_replay_compatibility",
]
