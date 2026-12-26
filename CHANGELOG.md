# Changelog

All notable changes to `pausediff` will be documented in this file.

## [0.1.0] - 2026-12-26

### Added
- **Engine 1 (`pausediff.ir`)**: Non-executing Python AST workflow & LangGraph `StateGraph` compiler extracting nodes, edges, `Command[Literal[...]]`, `Send(...)`, `TypedDict`/`BaseModel` state schemas, `Annotated` reducers (catching misplaced reducers, LangGraph #10302), `@task` definitions, `interrupt()` sites, and upstream opaque constructs.
- **Engine 2 (`pausediff.diff.automata`)**: Differential checkpoint automata & topology/schema/reducer compatibility verifier with strict 3-valued epistemic soundness (`SAFE` / `UNSAFE` / `UNKNOWN`).
- **Engine 3 (`pausediff.diff.replay_oracle`)**: Pure-Python non-executing AST bounded symbolic replay evaluator with 1-D threshold cell decomposition, minimal counterexample witness synthesis, and standalone zero-`pausediff` Python reproducer generation (`--repro-out`).
- **Engine 4 (`pausediff.checkpoint.sqlite_scanner`)**: Strictly read-only (`mode=ro`) real `langgraph-checkpoint-sqlite` (`checkpoints` + `writes` tables) and JSON/JSONL checkpoint thread blast-radius scanner with safe zero-`pickle` `msgpack` decoding.
- **Static Replay-Determinism Linter (`pausediff.lint`)**: Non-executing AST linter (`PD001`–`PD005`) with SARIF 2.1.0 (`columnKind: unicodeCodePoints`).
- **Verification**: Real `langgraph 1.3.6` + `SqliteSaver` runtime-oracle test suite reproducing the `$25 / $2,500` approval swap and `@task` positional cache swap, plus 28-case `PauseDiffBench` (100% recall, 0% FPR, 3/3 honest UNKNOWN).
