# PauseDiff Architecture & Soundness Design

## 1. The Core Verification Problem

Durable agent runtimes (such as LangGraph) achieve crash recovery and human-in-the-loop pauses by persisting checkpoints and **re-executing the active node function from line 1** upon resume:

1. **`interrupt(payload, response_schema=...)`** resolves its return value by indexing into the task-local `__resume__` list using a **0-based counter** incremented on each `interrupt()` call reached during replay.
2. **`@task`** cached results (`~__pregel_push`) resolve hits by hashing `(checkpoint_ns, task_path, callable_name)` (`langgraph/pregel/_algo.py`).

Consequently, two workflow versions `(v1, v2)` can have identical state schemas, identical node names, and identical static interrupt counts while silently corrupting every in-flight thread on resume whenever a refactor changes pre-interrupt control flow, iteration order, or same-task invocation order.

---

## 2. Three-Valued Epistemic Soundness Contract

PauseDiff enforces a strict three-valued verdict lattice so that **absence of a counterexample in an incomplete analysis is never promoted to `SAFE`**:

| Verdict | Meaning | CLI Exit Code |
|---|---|---|
| `UNSAFE` | At least one concrete structural, schema, reducer, or positional replay violation proven | `1` |
| `UNKNOWN` | Zero concrete violations proven, but unmodeled dynamics, dynamic topology, opaque pre-interrupt calls, or search truncation prevent proving `SAFE` | `0` (default) / `3` (`--strict-unknown`) |
| `SAFE` | Topology, edges, schema, reducers, and exhaustive bounded replay all verified clean | `0` |
| *Input/Parse Error* | Syntax error, unreadable file, or corrupted DB | `2` (strict precedence) |

---

## 3. Engine Breakdown

### Engine 1: Non-Executing Workflow IR Compiler (`src/pausediff/ir/workflow_compiler.py`)
- **Import & Alias Resolution:** Resolves `import X as Y` and `from M import S as A` across graph builders, `interrupt`, `@task`, and reducers.
- **Scope-Safe Function Binding:** Tracks lexical scopes so nested helper/factory definitions never overwrite top-level nodes.
- **Transitive Helper `may_sync` Fixed-Point:** Propagates suspension and `@task` behavior through local helper calls; any unresolved call in a node prevents taking the zero-site `SAFE` fast path.
- **Per-Graph `StateGraph` Extraction:** Separates multiple `StateGraph` instances per file, unwraps fluent chains (`g.add_node(...).add_edge(...)`), supports keyword arguments (`node=`, `action=`), and extracts `add_edge` / `add_conditional_edges` / `Command(goto=...)` / `Send(...)`.
- **Schema & Reducer Fingerprinting:** Resolves `TypedDict`, `BaseModel`, and `MessagesState` inheritance transitively; unwraps `Required`/`NotRequired`/`Optional`/`ReadOnly`; computes normalized AST fingerprints for reducers (catching `lambda` body changes and custom reducer removal); distinguishes `hard_reads_channels` (`state["k"]` / `state.k`) from `soft_reads_channels` (`state.get("k")`).

### Engine 2: Differential Checkpoint Automata (`src/pausediff/diff/automata.py`)
- Short-circuits cleanly on `parse_errors` -> `input_errors` without fabricating `MISSING_NODE` findings.
- Validates every `v2` edge endpoint (`EdgeIR`, `Command`, `Send`) and diffs outgoing edges on common nodes (`EDGE_CHANGED`).
- Diffs field removal, type changes, `Annotated` reducer placement (LangGraph #10302), reducer replacement/fingerprints, Pydantic required fields (without reader gate), and TypedDict required fields (gated on `hard_reads_channels`).
- Attributes findings accurately to `line_v1` / `line_v2` for SARIF primary and `relatedLocations`.

### Engine 3: Suspension-Driven Bounded Replay Oracle (`src/pausediff/diff/replay_oracle.py`)
- **Zero Code Execution:** Pure-Python AST interpreter with hard DoS bounds (`Pow` exponent `<= 64`, sequence repetition `<= 10_000`, `range <= 10_000`, step cap `500`), catching all unexpected exceptions into `_OpaqueReplayError` -> `UNKNOWN`.
- **Faithful Python Semantics:** Dict & dict-comprehension key-before-value evaluation order, in-place `list +=` aliasing, `**kwargs` expansion, `await` future unwrapping, single-pass `map`/`filter`/`zip`, lexical builtin shadowing detection, unordered `set` iteration rejection, and type-sensitive equality (`1 != True`).
- **Suspension-Prefix Worklist:** For each synthesized candidate state (honoring `--bound-items` strictly over lengths `0..bound_items`, float/int 1-D threshold midpoints, string `"__other__"` sentinels, and explicit truncation tracking), executes `v1` with the exact persisted prefix to reach each real suspension point `k`, replays `v2` from that exact snapshot, branches on both `True` and `False` answers and symbolic `@task` branch outcomes, and checks causal answer-to-destination swaps when prompts are identical.

### Engine 4: Read-Only Checkpoint Scanner & Replay Linter
- **`sqlite_scanner.py`:** Opens SQLite with `file:<uri>?mode=ro` and `BEGIN` / `ROLLBACK` for a single consistent snapshot. Decodes LangGraph `JsonPlusSerializer` MsgPack ExtTypes `0` (`set`/`frozenset`/`tuple`), `1` (`Send`), `2` (`Interrupt`), and `4`/`5` (Pydantic) fail-closed with zero `pickle`. Preserves per-task isolation (`PendingTaskRecord`), skips completed threads, marks subgraphs `UNKNOWN`, projects structural/reducer findings, and verifies `v1` reproduces the recorded `pending_interrupts` before certifying `COMPATIBLE`.
- **`replay_linter.py`:** Control-flow reachability analysis over AST blocks handling loop back-edges, interruptible `@task` bodies, chained receiver calls, import aliases, and mutually exclusive `if`/`else` branches.
