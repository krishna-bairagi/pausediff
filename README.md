# PauseDiff

**Zero-LLM backward-compatibility & semantic-replay verifier for durable AI agents and LangGraph checkpoints.**

[![CI](https://github.com/krishna-bairagi/pausediff/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/pausediff/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **The $25 / $2,500 Silent Approval Swap:**
> In LangGraph, `interrupt()` resume values are matched **by 0-based positional index** when a paused node replays from line 1, and `@task` cached results are matched by `(checkpoint_ns, push_slot, callable_name)`.
>
> Deploying a 1-line refactor over live paused threads — without changing the state schema, node names, or interrupt count — silently corrupts in-flight human approvals with **exit code 0 and zero errors**:

```diff
 def review_refunds(state: State) -> dict:
     decisions = []
-    for r in state["refunds"]:
+    for r in sorted(state["refunds"], key=lambda r: -r["amount"]):
         approved = interrupt({"refund_id": r["id"], "amount": r["amount"]})
         decisions.append({"id": r["id"], "amount": r["amount"], "approved": approved})
     return {"decisions": decisions}
```

A thread paused after a human approved Refund A (`$25 -> YES`) and waiting on Refund B (`$2,500`) replays under `v2`, sorts Refund B first, and **silently binds the persisted `YES` to `$2,500` and the incoming `NO` to `$25`**.

```text
╭───────────── pausediff — Durable Agent Deployment Compatibility ─────────────╮
│ ✓ State schema unchanged (True)  ✓ Node names unchanged (True)  ✓ Interrupt  │
│ count unchanged (True)                                                       │
│ ✗ VERDICT: UNSAFE — ANSWER_REBOUND                                           │
╰──────────────────────────────────────────────────────────────────────────────╯
 Minimal Replay Witness (2 items, 1 persisted human approval)
┏━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┓
┃ Refund   ┃ Amount ┃ Before Deploy (v1) ┃ After Deploy (v2) ┃
┡━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━┩
│ Refund A │    $25 │        YES         │   NO (FLIPPED!)   │
│ Refund B │ $2,500 │         NO         │ YES (CORRUPTED!)  │
└──────────┴────────┴────────────────────┴───────────────────┘
```

**PauseDiff** catches these regressions statically in CI and scans live `SqliteSaver` production checkpoints read-only before deploy — with **zero LLMs, zero GPUs, zero code execution (`exec`/`eval`/`pickle`)**, and a strict 3-valued epistemic soundness contract (`SAFE` / `UNSAFE` / `UNKNOWN`).

---

## Why PauseDiff?

| Failure Mode | Caught by unit tests? | Caught by schema diff? | Caught by PauseDiff |
|---|---|---|---|
| Pre-interrupt loop sort / `reversed()` / guard reorder (`ANSWER_REBOUND`) | No (fresh runs pass) | No (schema identical) | **Yes** (minimal witness + reproducer) |
| Identical prompts routing answers to swapped destinations | No | No | **Yes** (causal answer perturbation) |
| Same-`@task` positional cache misbinding (`STALE_TASK_RESULT`) | No | No | **Yes** (exact `(slot, name)` LangGraph 1.3.x key) |
| `interrupt(..., response_schema=...)` incompatible narrowing | No | No | **Yes** (static + concrete checkpoint check) |
| Misplaced `Annotated` reducer not in final metadata slot (LangGraph #10302) | Rarely | No | **Yes** (`REDUCER_DROPPED` + `PD003`) |
| Lambda / custom reducer replacement or `TypedDict`/`BaseModel` drift | Rarely | Partial | **Yes** (AST reducer fingerprint + `hard_reads` vs `.get()`) |
| Removed/renamed paused nodes, broken `add_edge` / `Command` / `Send` targets | Partial | Partial | **Yes** (`MISSING_NODE`, `MISSING_EDGE_TARGET`, `EDGE_CHANGED`) |
| Live production blast-radius across paused `SqliteSaver` threads | Never | Never | **Yes** (strictly read-only `mode=ro` snapshot scan) |
| Non-deterministic entropy / side effects before `interrupt()` or across loop back-edges | Never | Never | **Yes** (`PD001`–`PD005` AST linter + SARIF 2.1.0) |

---

## Quick Start

```bash
pip install pausediff
# or from source with uv:
uv sync
```

Run the interactive zero-LLM showcase (<20 ms):

```bash
pausediff demo
```

### 1. Gate a PR deployment (`pausediff diff`)

```bash
pausediff diff workflows/agent_v1.py workflows/agent_v2.py \
  --strict-unknown \
  --sarif-out pausediff.sarif \
  --html-out pausediff.html \
  --repro-out repro_divergence.py
```

Exit codes:
- `0` — `SAFE`: topology, schema, reducers, and bounded positional replay verified clean
- `1` — `UNSAFE`: concrete backward-compatibility violation proven with minimal counterexample
- `2` — Input, syntax/parse, or I/O error (strict precedence over `SAFE`/`UNKNOWN`)
- `3` — `UNKNOWN` (with `--strict-unknown`): dynamic graph construction, opaque pre-interrupt calls, or truncated exploration prevent certifying `SAFE`

### 2. Scan live production `SqliteSaver` checkpoints read-only (`pausediff scan`)

Opens SQLite strictly read-only (`file:<uri>?mode=ro` inside a single consistent `BEGIN` snapshot) and decodes LangGraph `JsonPlusSerializer` MsgPack `ExtType` tags (`0`, `1`, `2`, `4`, `5`) **without ever calling `pickle.loads`**:

```bash
pausediff scan prod_checkpoints.sqlite \
  --v1 workflows/agent_v1.py \
  --v2 workflows/agent_v2.py \
  --strict-unknown \
  --json-out blast_radius.json \
  --html-out blast_radius.html
```

Supports:
- Per-task isolation (`PendingTaskRecord` keyed by `task_id`) for parallel branches with independent `__resume__` histories
- `Send(...)` workers decoded from `__pregel_tasks` (`ExtType(1)`)
- `StateGraph(dict)` root-state extraction (`__root__`)
- Native `set` / `frozenset` / `tuple` (`ExtType(0)`) and Pydantic models (`ExtType(4)`/`ExtType(5)`) with fail-closed `UNKNOWN` on unrecognized extensions
- Actual v1 suspension verification against recorded `pending_interrupts` before certifying `COMPATIBLE`

### 3. Lint replay-determinism & reducer traps (`pausediff lint` / `pausediff check`)

```bash
pausediff check src/agents/ --max-findings 0 --sarif-out lint.sarif
```

Rules:
- `PD001`: Non-deterministic entropy (`uuid.uuid4`, `datetime.now`, `time.time`, `random.*`, `os.urandom`, `secrets.*`, including aliases and chained calls) reachable before `interrupt()`
- `PD002`: Unguarded external side effects (`requests.post`, `httpx.*`, `stripe.*.create`, `smtplib`, `sendgrid`, `boto3`, `send_email`, etc.) before `interrupt()`, across loop back-edges, or inside interruptible `@task` bodies
- `PD003`: Misplaced `Annotated` reducer not in the final metadata position (LangGraph #10302)
- `PD004`: Non-idempotent `operator.add` reducer on channels written by interruptible/retryable nodes
- `PD005`: Dynamic `eval`/`exec`/`getattr`/`__import__` upstream of `interrupt()`

---

## Verified Benchmark Results (`PauseDiffBench`)

Run anytime with `pausediff bench` (measured on Apple Silicon CPU, Python 3.13, **0 LLMs, 0 GPUs**):

| Metric | Measured Result |
|---|---|
| **Exact-Set Accuracy** | **28 / 28 (100.0%)** |
| **Positive Case Recall** | **16 / 16 cases (100.0%)**, **17 / 17 findings (100.0%)** |
| **Clean Control False-Positive Rate (FPR)** | **0 / 9 (0.0%)** |
| **Honest-`UNKNOWN` Epistemic Soundness** | **3 / 3 (100.0%)** |
| **Total 28-Case Runtime** | **~85 ms** |
| **Test Suite** (incl. real `langgraph==1.3.6` + `SqliteSaver` oracle & 36 adversarial regressions) | **51 / 51 passing (1.13 s)** |

---

## Architecture

PauseDiff is composed of four pure-Python, non-executing engines (detailed in [docs/DESIGN.md](docs/DESIGN.md)):

1. **Workflow IR Compiler (`src/pausediff/ir/workflow_compiler.py`)** — Scope-safe AST extractor with import-alias resolution (`build_import_map`/`resolve_symbol`), transitive helper call-graph `may_sync` fixed-point, per-graph `StateGraph` + fluent chain + keyword argument binding, `TypedDict`/`BaseModel`/`MessagesState` inheritance & AST reducer fingerprinting, and receiver-aware purity tracking.
2. **Differential Checkpoint Automata (`src/pausediff/diff/automata.py`)** — Compares node topologies, validates `EdgeIR`/`Command`/`Send` endpoints, diffs outgoing edges, checks schema & reducer compatibility, and enforces the 3-valued epistemic lattice (`SAFE` / `UNSAFE` / `UNKNOWN`).
3. **Suspension-Driven Bounded Replay Oracle (`src/pausediff/diff/replay_oracle.py`)** — Safe non-executing Python AST interpreter (zero `exec`/`eval`, DoS bounds on `Pow`/`Mult`/`range`, faithful dict key-before-value order, in-place `+=`, lazy iterators, `await` unwrapping, type-sensitive equality) driven by a suspension-prefix worklist exploring `{True, False}` answer branches and symbolic `@task` branch outcomes.
4. **Read-Only Checkpoint Scanner & Replay Linter (`src/pausediff/checkpoint/sqlite_scanner.py`, `src/pausediff/lint/replay_linter.py`)** — Transactional read-only `SqliteSaver` / JSONL blast-radius analyzer and control-flow-aware AST linter emitting Rich tables, zero-CDN HTML, and SARIF 2.1.0.

---

## Development

```bash
uv sync --extra dev
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy --strict src
uv run pytest -v
uv run pausediff bench
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
