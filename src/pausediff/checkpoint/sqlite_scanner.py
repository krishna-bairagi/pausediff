"""Engine 4: Read-only LangGraph SqliteSaver & JSON/JSONL checkpoint thread impact scanner.

Security & safety invariants:
  - Opens SQLite databases strictly READ-ONLY (`file:<uri>?mode=ro`, `uri=True`) inside a
    single consistent `BEGIN` read transaction (P1-12) so scanning a live staging/prod DB
    never mutates it and never mixes checkpoints with later writes.
  - Pure-Python fail-closed `msgpack` decoder with strict `ext_hook` for LangGraph's
    `JsonPlusSerializer` ExtType tags (codes 0, 2, 4, 5) — ZERO `pickle.loads`! Any unknown
    or malformed ExtType raises -> `decode_warnings` -> `UNKNOWN` (never placeholder dicts
    that coerce to truthy in replay! P0-21).
  - Preserves task-scoped replay isolation via `PendingTaskRecord` keyed by `task_id`
    (P0-19), decodes `__pregel_tasks` `Send` workers (P0-20), extracts `__root__` state for
    `StateGraph(dict)` (P0-22), verifies actual v1 suspension before certifying `COMPATIBLE`
    (P0-25), skips completed threads (P1-09), and treats subgraphs as `UNKNOWN` (P1-10).
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

import msgpack  # type: ignore[import-untyped]
from pydantic import ValidationError

from pausediff.diff.automata import diff_workflows
from pausediff.diff.replay_oracle import evaluate_node_on_checkpoint
from pausediff.models import (
    CheckpointThreadRecord,
    EpistemicVerdict,
    FindingKind,
    PendingTaskRecord,
    ScanReport,
    ThreadImpactKind,
    ThreadImpactResult,
    WorkflowIR,
)

_FRAMEWORK_CHANNELS: frozenset[str] = frozenset(
    {
        "__start__",
        "__end__",
        "__pregel_tasks",
        "__interrupt__",
        "__resume__",
        "__return__",
        "__error__",
        "__no_writes__",
        "__root__",
    }
)


def _safe_msgpack_ext_hook(code: int, data: bytes) -> Any:
    """Fail-closed decoder for LangGraph JsonPlusSerializer MsgPack ExtType (ZERO code exec)."""
    inner = msgpack.unpackb(data, raw=False, strict_map_key=False, ext_hook=_safe_msgpack_ext_hook)

    # Code 0: built-in collections / simple constructors `[module, name, args]`
    if code == 0 and isinstance(inner, list) and len(inner) >= 3:
        mod_name, cls_name, args = inner[0], inner[1], inner[2]
        if mod_name == "builtins":
            if cls_name == "set" and isinstance(args, list):
                return (
                    set(args[0])
                    if len(args) == 1 and isinstance(args[0], (list, tuple))
                    else set(args)
                )
            if cls_name == "frozenset" and isinstance(args, list):
                return (
                    frozenset(args[0])
                    if len(args) == 1 and isinstance(args[0], (list, tuple))
                    else frozenset(args)
                )
            if cls_name == "tuple" and isinstance(args, list):
                return (
                    tuple(args[0])
                    if len(args) == 1 and isinstance(args[0], (list, tuple))
                    else tuple(args)
                )
        if mod_name == "langgraph.types" and cls_name == "Send":
            if isinstance(args, list) and len(args) >= 2:
                return {"__type__": "langgraph.types.Send", "node": args[0], "arg": args[1]}
            if isinstance(args, dict):
                return {"__type__": "langgraph.types.Send", **args}
        raise ValueError(f"Unsupported MsgPack ExtType(0) object: {mod_name}.{cls_name}")

    # Code 1: LangGraph positional-arg objects e.g. `ExtType(1, ['langgraph.types', 'Send', [node, arg]])`
    if code == 1 and isinstance(inner, list) and len(inner) >= 3:
        mod_name, cls_name, args = inner[0], inner[1], inner[2]
        if mod_name == "langgraph.types" and cls_name == "Send":
            if isinstance(args, list) and len(args) >= 2:
                return {"__type__": "langgraph.types.Send", "node": args[0], "arg": args[1]}
            if isinstance(args, dict):
                return {"__type__": "langgraph.types.Send", **args}
        raise ValueError(f"Unsupported MsgPack ExtType(1) object: {mod_name}.{cls_name}")

    # Code 2: LangGraph dataclass/class instances `[module, class_name, kwargs_or_args]`
    if code == 2 and isinstance(inner, list) and len(inner) >= 3:
        mod_name, cls_name, payload = inner[0], inner[1], inner[2]
        if mod_name == "langgraph.types" and cls_name == "Interrupt":
            if isinstance(payload, dict):
                return {"__type__": "langgraph.types.Interrupt", **payload}
            if isinstance(payload, list) and payload:
                return {"__type__": "langgraph.types.Interrupt", "value": payload[0]}
            return {"__type__": "langgraph.types.Interrupt", "value": payload}
        if mod_name == "langgraph.types" and cls_name == "Send":
            if isinstance(payload, dict):
                return {"__type__": "langgraph.types.Send", **payload}
            if isinstance(payload, list) and len(payload) >= 2:
                return {"__type__": "langgraph.types.Send", "node": payload[0], "arg": payload[1]}
        if isinstance(payload, dict):
            return {"__type__": f"{mod_name}.{cls_name}", **payload}
        raise ValueError(f"Unsupported MsgPack ExtType(2) payload for {mod_name}.{cls_name}")

    # Code 4 / 5: Pydantic v1 / v2 models `[module, class_name, data, method?]`
    if code in (4, 5) and isinstance(inner, list) and len(inner) >= 3:
        mod_name, cls_name, payload = inner[0], inner[1], inner[2]
        if isinstance(payload, dict):
            return {"__type__": f"{mod_name}.{cls_name}", **payload}
        if isinstance(payload, (str, bytes)):
            text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return {"__type__": f"{mod_name}.{cls_name}", **parsed}
        raise ValueError(
            f"Unsupported MsgPack ExtType({code}) Pydantic payload for {mod_name}.{cls_name}"
        )

    raise ValueError(f"Unsupported MsgPack ExtType({code}) (fail-closed -> UNKNOWN)")


def _decode_blob(serde_type: str | None, blob: bytes | str | None) -> tuple[Any, str | None]:
    """Decode a LangGraph checkpoint/write blob safely (ZERO pickle execution!)."""
    if serde_type in ("null", "empty"):
        return None, None
    if serde_type is None:
        if blob is None:
            return None, "Missing serde type (NULL) in checkpoint row (fail-closed -> UNKNOWN)"
        return None, "NULL serde type with non-empty blob (fail-closed -> UNKNOWN)"
    if blob is None:
        return None, None
    fmt = serde_type.lower()
    if fmt == "pickle":
        return None, "Refused unsafe pickle blob (fail-closed -> UNKNOWN)"
    if fmt == "msgpack":
        if not isinstance(blob, (bytes, bytearray)):
            return None, f"Expected bytes for msgpack blob, got {type(blob).__name__}"
        try:
            return (
                msgpack.unpackb(
                    bytes(blob),
                    raw=False,
                    strict_map_key=False,
                    ext_hook=_safe_msgpack_ext_hook,
                ),
                None,
            )
        except Exception as exc:
            return None, f"Failed to decode msgpack blob: {exc}"
    if fmt == "json":
        try:
            text = blob.decode("utf-8") if isinstance(blob, (bytes, bytearray)) else str(blob)
            return json.loads(text), None
        except Exception as exc:
            return None, f"Malformed json blob: {exc}"
    return None, f"Unrecognized LangGraph serde format {serde_type!r} (fail-closed -> UNKNOWN)"


def _parse_pull_node(task_path: str) -> str | None:
    """Extract pull node name from LangGraph `task_path`, preserving commas in node names (P1-11)."""
    stripped = task_path.strip()
    if not stripped:
        return None
    if stripped.startswith("~__pregel_pull, "):
        node = stripped[len("~__pregel_pull, ") :]
        if node and node not in ("__start__", "__end__"):
            return node
        return None
    if stripped.startswith("~__pregel_push,"):
        # Check for nested `~__pregel_pull, <node>, <slot>`
        marker = "~__pregel_pull, "
        idx = stripped.find(marker)
        if idx >= 0:
            rest = stripped[idx + len(marker) :]
            # Strip trailing numeric slot components from the right
            parts = [p.strip() for p in rest.split(",")]
            while parts and (parts[-1].isdigit() or parts[-1] == "False" or parts[-1] == "True"):
                parts.pop()
            node = ", ".join(parts).strip()
            if node and node not in ("__start__", "__end__"):
                return node
    return None


def _parse_push_task_slot(task_path: str) -> tuple[str | None, int | None, bool]:
    """Parse `~__pregel_push` task paths.

    Returns `(pull_parent_node, slot_idx, is_root_send)`:
      - `~__pregel_push, ~__pregel_pull, review, 0000000000` -> `("review", 0, False)`
      - `~__pregel_push, 0000000000, 0000000000` -> `(None, 0, True)` (Send worker!)
    """
    stripped = task_path.strip()
    if not stripped.startswith("~__pregel_push"):
        return None, None, False
    marker = "~__pregel_pull, "
    idx = stripped.find(marker)
    if idx >= 0:
        rest = stripped[idx + len(marker) :]
        parts = [p.strip() for p in rest.split(",")]
        # Find the start of the trailing numeric slot/step suffix (preserves commas in node names!)
        first_digit_idx = len(parts)
        while first_digit_idx > 1 and parts[first_digit_idx - 1].isdigit():
            first_digit_idx -= 1
        if first_digit_idx < len(parts) and parts[first_digit_idx].isdigit():
            node = ", ".join(parts[:first_digit_idx]).strip()
            return (node or None), int(parts[first_digit_idx]), False
        return None, None, False
    # Root Send worker path: `~__pregel_push, 0000000000` or `~__pregel_push, 0000000000, ...`
    parts = [p.strip() for p in stripped.split(",")]
    if len(parts) >= 2 and parts[1].isdigit():
        return None, int(parts[1]), True
    return None, None, True


def _extract_send_packets(
    channel_values: dict[str, Any],
) -> list[tuple[str, dict[str, Any] | None]]:
    """Decode `__pregel_tasks` Send packets into `(node_name, arg_dict)` pairs (P0-20)."""
    raw_tasks = channel_values.get("__pregel_tasks")
    if not isinstance(raw_tasks, list):
        return []
    packets: list[tuple[str, dict[str, Any] | None]] = []
    for item in raw_tasks:
        if isinstance(item, dict) and isinstance(item.get("node"), str):
            arg = item.get("arg")
            packets.append((item["node"], arg if isinstance(arg, dict) else None))
    return packets


def _open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.resolve()
    encoded = quote(str(resolved), safe="/:")
    uri = f"file:{encoded}?mode=ro"
    # isolation_level=None lets us issue explicit BEGIN / ROLLBACK for a single consistent snapshot!
    return sqlite3.connect(uri, uri=True, isolation_level=None)


def load_sqlite_checkpoints(db_path: Path) -> tuple[list[CheckpointThreadRecord], list[str]]:
    """Read latest checkpoint per `(thread_id, checkpoint_ns)` inside one read transaction."""
    if not db_path.is_file():
        return [], [f"SQLite checkpoint file not found: {db_path}"]

    errors: list[str] = []
    records: list[CheckpointThreadRecord] = []

    try:
        conn = _open_sqlite_readonly(db_path)
    except sqlite3.Error as exc:
        return [], [f"Failed to open SQLite checkpoint DB read-only ({db_path}): {exc}"]

    in_tx = False
    try:
        cur = conn.cursor()
        # P1-12: Single consistent read snapshot across checkpoints + writes!
        cur.execute("BEGIN")
        in_tx = True

        tables = {
            row[0]
            for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "checkpoints" not in tables:
            return [], [f"SQLite DB {db_path} missing required `checkpoints` table."]

        rows = cur.execute(
            """
            SELECT c.thread_id, c.checkpoint_ns, c.checkpoint_id, c.parent_checkpoint_id,
                   c.type, c.checkpoint
            FROM checkpoints c
            INNER JOIN (
                SELECT thread_id, checkpoint_ns, MAX(checkpoint_id) AS max_id
                FROM checkpoints
                GROUP BY thread_id, checkpoint_ns
            ) latest
              ON c.thread_id = latest.thread_id
             AND c.checkpoint_ns = latest.checkpoint_ns
             AND c.checkpoint_id = latest.max_id
            ORDER BY c.thread_id ASC, c.checkpoint_ns ASC
            """
        ).fetchall()

        has_writes = "writes" in tables
        writes_has_task_path = False
        if has_writes:
            w_cols = {row[1] for row in cur.execute("PRAGMA table_info(writes)").fetchall()}
            writes_has_task_path = "task_path" in w_cols

        for thread_id, ns, ckpt_id, parent_id, serde_type, ckpt_blob in rows:
            warnings: list[str] = []
            decoded, err = _decode_blob(serde_type, ckpt_blob)
            if err:
                warnings.append(err)
            if err is None and (
                not isinstance(decoded, dict) or not isinstance(decoded.get("channel_values"), dict)
            ):
                warnings.append(
                    "Checkpoint blob is not a dict with `channel_values` (fail-closed -> UNKNOWN)"
                )
            ckpt_dict = decoded if isinstance(decoded, dict) else {}
            raw_channels = (
                ckpt_dict.get("channel_values", {})
                if isinstance(ckpt_dict.get("channel_values"), dict)
                else {}
            )

            # P0-20: Extract Send packets BEFORE filtering internal channels
            send_packets = _extract_send_packets(raw_channels)

            # P0-22: Extract `__root__` application state for StateGraph(dict) BEFORE filtering!
            app_state: dict[str, Any] = {}
            if "__root__" in raw_channels:
                root_val = raw_channels["__root__"]
                if isinstance(root_val, dict):
                    app_state.update(root_val)
                else:
                    warnings.append(
                        f"Root channel `__root__` is non-dict ({type(root_val).__name__}); "
                        "cannot map onto state dict"
                    )
            for k, v in raw_channels.items():
                ks = str(k)
                if ks.startswith("branch:to:") or ks in _FRAMEWORK_CHANNELS:
                    continue
                if ks.startswith("__"):
                    continue
                app_state[ks] = v

            branch_targets: list[str] = []
            for ch_name in raw_channels:
                if isinstance(ch_name, str) and ch_name.startswith("branch:to:"):
                    target = ch_name[len("branch:to:") :]
                    if target and target not in ("__start__", "__end__"):
                        branch_targets.append(target)

            # P0-19 & P1-09: Reconstruct task-scoped records keyed by task_id!
            task_map: dict[str, PendingTaskRecord] = {}
            task_output_written: dict[str, bool] = {}
            task_has_interrupt: dict[str, bool] = {}
            # Child @task cached returns grouped by parent pull node
            node_cached_tasks: dict[str, dict[int, Any]] = {}
            top_level_resumes: list[Any] = []
            all_interrupts: list[dict[str, Any]] = []
            has_any_writes = False

            if has_writes:
                if writes_has_task_path:
                    w_rows = cur.execute(
                        """
                        SELECT task_id, task_path, idx, channel, type, value
                        FROM writes
                        WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                        ORDER BY idx ASC, task_path ASC
                        """,
                        (thread_id, ns, ckpt_id),
                    ).fetchall()
                else:
                    w_rows = cur.execute(
                        """
                        SELECT task_id, '' AS task_path, idx, channel, type, value
                        FROM writes
                        WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                        ORDER BY idx ASC
                        """,
                        (thread_id, ns, ckpt_id),
                    ).fetchall()

                for tid_raw, tpath, _idx, channel, wtype, wblob in w_rows:
                    has_any_writes = True
                    tid = str(tid_raw)
                    tpath_str = str(tpath or "")
                    wval, werr = _decode_blob(wtype, wblob)

                    push_parent, push_slot, is_root_send = _parse_push_task_slot(tpath_str)
                    pull_node = _parse_pull_node(tpath_str)

                    # Child @task return write (`~__pregel_push, ~__pregel_pull, <node>, <slot>`)
                    if (
                        channel == "__return__"
                        and push_parent is not None
                        and push_slot is not None
                    ):
                        if werr:
                            warnings.append(werr)
                        else:
                            node_cached_tasks.setdefault(push_parent, {})[push_slot] = wval
                        continue

                    # Top-level resume write (no task_path)
                    if channel == "__resume__" and not tpath_str:
                        if werr:
                            warnings.append(werr)
                        else:
                            top_level_resumes.append(wval)
                        continue

                    # Determine task's node_name and input_state (handling Send workers!)
                    node_name: str | None = pull_node
                    task_input: dict[str, Any] | None = None
                    if is_root_send:
                        if push_slot is not None and 0 <= push_slot < len(send_packets):
                            node_name, task_input = send_packets[push_slot]
                        else:
                            warnings.append(
                                f"Unresolved Send push task_path `{tpath_str}` (slot={push_slot})"
                            )

                    trec = task_map.get(tid)
                    if trec is None:
                        trec = PendingTaskRecord(
                            task_id=tid,
                            task_path=tpath_str,
                            node_name=node_name,
                            input_state=task_input,
                        )
                        task_map[tid] = trec
                    else:
                        if trec.node_name is None and node_name is not None:
                            trec.node_name = node_name
                        if trec.input_state is None and task_input is not None:
                            trec.input_state = task_input

                    if werr:
                        trec.decode_warnings.append(werr)
                        warnings.append(werr)
                        continue

                    if channel == "__interrupt__":
                        task_has_interrupt[tid] = True
                        items = wval if isinstance(wval, list) else [wval]
                        for item in items:
                            entry = item if isinstance(item, dict) else {"value": item}
                            trec.interrupts.append(entry)
                            all_interrupts.append(entry)
                    elif channel == "__resume__":
                        if isinstance(wval, list):
                            trec.resume_values = list(wval)
                        else:
                            trec.resume_values.append(wval)
                    elif channel in ("__error__",):
                        trec.decode_warnings.append("Task recorded __error__ write")
                    else:
                        # Regular output channel write OR __no_writes__ marks task as completed!
                        task_output_written[tid] = True

            # Mark completed tasks vs active interrupted/pending tasks (P1-09!)
            completed_nodes: set[str] = set()
            active_tasks: list[PendingTaskRecord] = []
            for tid, trec in task_map.items():
                if trec.node_name and trec.node_name in node_cached_tasks:
                    trec.cached_results = dict(node_cached_tasks[trec.node_name])
                if task_output_written.get(tid, False) and not task_has_interrupt.get(tid, False):
                    trec.completed = True
                    if trec.node_name:
                        completed_nodes.add(trec.node_name)
                else:
                    active_tasks.append(trec)

            # Add any branch:to:<node> or Send packets not yet represented in task_map or completed
            active_task_nodes = {t.node_name for t in active_tasks if t.node_name}
            for bnode in branch_targets:
                if bnode not in completed_nodes and bnode not in active_task_nodes:
                    active_tasks.append(
                        PendingTaskRecord(
                            task_id=f"branch:{bnode}",
                            task_path=f"~__pregel_pull, {bnode}",
                            node_name=bnode,
                            resume_values=list(top_level_resumes),
                            cached_results=dict(node_cached_tasks.get(bnode, {})),
                        )
                    )
                    active_task_nodes.add(bnode)

            for idx_s, (snode, sarg) in enumerate(send_packets):
                if snode not in completed_nodes and snode not in active_task_nodes:
                    active_tasks.append(
                        PendingTaskRecord(
                            task_id=f"send:{idx_s}:{snode}",
                            task_path=f"~__pregel_push, {idx_s:010d}",
                            node_name=snode,
                            input_state=sarg,
                            resume_values=list(top_level_resumes),
                            cached_results=dict(node_cached_tasks.get(snode, {})),
                        )
                    )
                    active_task_nodes.add(snode)

            pending_nodes = sorted({t.node_name for t in active_tasks if t.node_name})

            # P1-09: Identify completed root checkpoints (no active tasks, no pending interrupts, no warnings)
            is_completed = (
                not active_tasks
                and not all_interrupts
                and not warnings
                and (not branch_targets or set(branch_targets) <= completed_nodes)
                and (not send_packets or {s[0] for s in send_packets} <= completed_nodes)
                and (not has_any_writes or bool(completed_nodes))
            )

            # Legacy summary fields populated from first active task for JSON compatibility
            first_resume = (
                active_tasks[0].resume_values
                if active_tasks and active_tasks[0].resume_values
                else top_level_resumes
            )
            flat_task_returns: list[tuple[int, Any]] = []
            for t in active_tasks:
                for slot_idx, val in sorted(t.cached_results.items()):
                    flat_task_returns.append((slot_idx, val))
            flat_task_returns.sort(key=lambda p: p[0])

            records.append(
                CheckpointThreadRecord(
                    thread_id=str(thread_id),
                    checkpoint_ns=str(ns or ""),
                    checkpoint_id=str(ckpt_id),
                    parent_checkpoint_id=str(parent_id) if parent_id is not None else None,
                    pending_nodes=pending_nodes,
                    channel_values=app_state,
                    pending_interrupts=all_interrupts,
                    persisted_resume_values=first_resume,
                    persisted_task_returns=flat_task_returns,
                    pending_tasks=active_tasks,
                    is_completed=is_completed,
                    serde_format=str(serde_type or "unknown"),
                    decode_warnings=warnings,
                )
            )
    except sqlite3.Error as exc:
        errors.append(f"SQLite query error while reading {db_path}: {exc}")
    finally:
        if in_tx:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
        conn.close()

    return records, errors


def load_json_checkpoints(json_path: Path) -> tuple[list[CheckpointThreadRecord], list[str]]:
    """Load portable JSON or JSONL checkpoint snapshot exports (PII-safe ValidationErrors)."""
    if not json_path.is_file():
        return [], [f"Checkpoint JSON file not found: {json_path}"]
    try:
        raw = json_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return [], [f"Failed to read {json_path}: {exc}"]

    records: list[CheckpointThreadRecord] = []
    errors: list[str] = []

    stripped = raw.strip()
    if not stripped:
        return [], [f"Checkpoint file is empty: {json_path}"]

    items: list[Any] = []
    if json_path.suffix.lower() == ".jsonl" or not stripped.startswith(("[", "{")):
        for lineno, line in enumerate(stripped.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"{json_path}:{lineno}: JSONDecodeError at pos {exc.pos}")
    else:
        try:
            parsed = json.loads(stripped)
            items = parsed if isinstance(parsed, list) else parsed.get("threads", [parsed])
        except json.JSONDecodeError as exc:
            return [], [f"{json_path}: JSONDecodeError at pos {exc.pos}"]

    for idx, obj in enumerate(items):
        try:
            records.append(CheckpointThreadRecord.model_validate(obj))
        except ValidationError as exc:
            # Claude P1-9: NEVER leak raw input_value / PII in ValidationError messages!
            summary = "; ".join(
                f"{'.'.join(map(str, e['loc']))}:{e['type']}"
                for e in exc.errors(include_input=False, include_url=False)
            )
            errors.append(f"{json_path}[{idx}]: ValidationError ({summary})")
        except Exception as exc:
            errors.append(f"{json_path}[{idx}]: {type(exc).__name__}")
    return records, errors


def _build_tasks_for_record(rec: CheckpointThreadRecord) -> list[PendingTaskRecord]:
    """Ensure JSON-loaded CheckpointThreadRecord without explicit `pending_tasks` has task entries."""
    if rec.pending_tasks:
        return rec.pending_tasks
    slots = {idx: val for idx, val in rec.persisted_task_returns}
    return [
        PendingTaskRecord(
            task_id=f"json:{pnode}",
            node_name=pnode,
            resume_values=list(rec.persisted_resume_values),
            interrupts=list(rec.pending_interrupts),
            cached_results=slots,
        )
        for pnode in rec.pending_nodes
    ]


def scan_checkpoints(
    checkpoint_path: Path,
    v1: WorkflowIR,
    v2: WorkflowIR,
) -> ScanReport:
    """Classify every suspended thread in a SQLite or JSON/JSONL checkpoint store under v1 -> v2."""
    # P0-23: Fail BEFORE classification when either workflow failed to parse!
    input_errors: list[str] = [*v1.parse_errors, *v2.parse_errors]
    if input_errors:
        return ScanReport(
            checkpoint_source=str(checkpoint_path),
            v1_path=v1.source_path,
            v2_path=v2.source_path,
            verdict=EpistemicVerdict.UNKNOWN,
            total_threads=0,
            completed_threads_skipped=0,
            impact_counts={},
            threads=[],
            input_errors=input_errors,
            decode_errors=[],
        )

    suffix = checkpoint_path.suffix.lower()
    if suffix in (".json", ".jsonl"):
        records, decode_errors = load_json_checkpoints(checkpoint_path)
    else:
        records, decode_errors = load_sqlite_checkpoints(checkpoint_path)

    static_diff = diff_workflows(v1, v2)
    removed_nodes = set(v1.nodes.keys()) - set(v2.nodes.keys())
    required_new_fields = {
        fname
        for fname, f2 in v2.state_fields.items()
        if fname not in v1.state_fields and f2.required and not f2.has_default
    }
    dropped_reducer_fields = {
        f.field_name
        for f in static_diff.findings
        if f.kind == FindingKind.REDUCER_DROPPED and f.field_name
    }
    schema_drift_fields = {
        f.field_name
        for f in static_diff.findings
        if f.kind == FindingKind.SCHEMA_DRIFT and f.field_name
    }
    missing_edge_source_nodes = {
        f.node_name
        for f in static_diff.findings
        if f.kind == FindingKind.MISSING_EDGE_TARGET and f.node_name
    }
    non_idemp_fields = {
        f.field_name
        for f in static_diff.findings
        if f.kind == FindingKind.REDUCER_NON_IDEMPOTENT and f.field_name
    }

    task_names_v1 = set(v1.task_functions)
    task_names_v2 = set(v2.task_functions)

    results: list[ThreadImpactResult] = []
    counts: dict[ThreadImpactKind, int] = {k: 0 for k in ThreadImpactKind}
    completed_skipped = 0

    for rec in records:
        # P1-09: Completed root checkpoints are not suspended threads; skip from suspended totals
        if rec.is_completed:
            completed_skipped += 1
            continue

        # P1-10 & Claude P1-7: Subgraph checkpoints cannot be validated against top-level parent IR
        if rec.checkpoint_ns:
            impact = ThreadImpactKind.UNKNOWN
            results.append(
                ThreadImpactResult(
                    thread_id=rec.thread_id,
                    checkpoint_ns=rec.checkpoint_ns,
                    checkpoint_id=rec.checkpoint_id,
                    pending_nodes=rec.pending_nodes,
                    impact=impact,
                    reason=(
                        f"Subgraph checkpoint (namespace `{rec.checkpoint_ns}`) cannot be verified "
                        "against top-level graph IR alone."
                    ),
                )
            )
            counts[impact] += 1
            continue

        if rec.decode_warnings:
            impact = ThreadImpactKind.UNKNOWN
            results.append(
                ThreadImpactResult(
                    thread_id=rec.thread_id,
                    checkpoint_ns=rec.checkpoint_ns,
                    checkpoint_id=rec.checkpoint_id,
                    pending_nodes=rec.pending_nodes,
                    impact=impact,
                    reason="; ".join(rec.decode_warnings),
                )
            )
            counts[impact] += 1
            continue

        tasks = _build_tasks_for_record(rec)
        # Active pending interrupts with zero resolved pending nodes -> UNKNOWN (P0-20, Claude P1-4)
        if rec.pending_interrupts and not tasks:
            impact = ThreadImpactKind.UNKNOWN
            results.append(
                ThreadImpactResult(
                    thread_id=rec.thread_id,
                    checkpoint_ns=rec.checkpoint_ns,
                    checkpoint_id=rec.checkpoint_id,
                    pending_nodes=rec.pending_nodes,
                    impact=impact,
                    reason="Checkpoint has active pending interrupt(s) but no resolvable pending node.",
                )
            )
            counts[impact] += 1
            continue

        if not tasks:
            completed_skipped += 1
            continue

        # 1. Missing/renamed pending node
        missing = [
            t.node_name
            for t in tasks
            if t.node_name and (t.node_name in removed_nodes or t.node_name not in v2.nodes)
        ]
        if missing:
            impact = ThreadImpactKind.MISSING_NODE
            results.append(
                ThreadImpactResult(
                    thread_id=rec.thread_id,
                    checkpoint_ns=rec.checkpoint_ns,
                    checkpoint_id=rec.checkpoint_id,
                    pending_nodes=rec.pending_nodes,
                    impact=impact,
                    reason=f"Pending node(s) {', '.join(sorted(set(missing)))} no longer exist in v2.",
                )
            )
            counts[impact] += 1
            continue

        # 2. Project static REDUCER_DROPPED onto persisted channels written by pending nodes (P0-24)
        affected_dropped_reducers: list[str] = []
        for fname in sorted(dropped_reducer_fields):
            if fname in rec.channel_values or any(
                t.node_name in v2.nodes and fname in v2.nodes[t.node_name].writes_channels
                for t in tasks
                if t.node_name
            ):
                affected_dropped_reducers.append(fname)
        if affected_dropped_reducers:
            impact = ThreadImpactKind.REDUCER_DROPPED
            results.append(
                ThreadImpactResult(
                    thread_id=rec.thread_id,
                    checkpoint_ns=rec.checkpoint_ns,
                    checkpoint_id=rec.checkpoint_id,
                    pending_nodes=rec.pending_nodes,
                    impact=impact,
                    reason=(
                        f"Channel(s) {', '.join(affected_dropped_reducers)} dropped or misplaced "
                        "their Annotated reducer in v2; resumed writes will overwrite history."
                    ),
                )
            )
            counts[impact] += 1
            continue

        # 3. Project missing required v2 fields & schema type changes onto checkpoint (P0-24)
        missing_fields = [f for f in sorted(required_new_fields) if f not in rec.channel_values]
        schema_hit_fields: list[str] = []
        if missing_fields:
            if v2.is_pydantic_state:
                schema_hit_fields.extend(missing_fields)
            else:
                for f in missing_fields:
                    if any(
                        t.node_name in v2.nodes and f in v2.nodes[t.node_name].hard_reads_channels
                        for t in tasks
                        if t.node_name
                    ):
                        schema_hit_fields.append(f)
        for f in sorted(schema_drift_fields):
            if f in rec.channel_values and f not in schema_hit_fields:
                schema_hit_fields.append(f)
        if schema_hit_fields:
            impact = ThreadImpactKind.SCHEMA_DRIFT
            results.append(
                ThreadImpactResult(
                    thread_id=rec.thread_id,
                    checkpoint_ns=rec.checkpoint_ns,
                    checkpoint_id=rec.checkpoint_id,
                    pending_nodes=rec.pending_nodes,
                    impact=impact,
                    reason=f"Checkpoint incompatible with v2 schema field(s): {', '.join(schema_hit_fields)}.",
                )
            )
            counts[impact] += 1
            continue

        # 4. Project missing edge target on pending nodes (P0-24)
        bad_route_nodes = [
            t.node_name for t in tasks if t.node_name and t.node_name in missing_edge_source_nodes
        ]
        if bad_route_nodes:
            impact = ThreadImpactKind.MISSING_EDGE_TARGET
            results.append(
                ThreadImpactResult(
                    thread_id=rec.thread_id,
                    checkpoint_ns=rec.checkpoint_ns,
                    checkpoint_id=rec.checkpoint_id,
                    pending_nodes=rec.pending_nodes,
                    impact=impact,
                    reason=(
                        f"Pending node(s) {', '.join(sorted(set(bad_route_nodes)))} route to an "
                        "unregistered edge/Command/Send target in v2."
                    ),
                )
            )
            counts[impact] += 1
            continue

        # 5. Evaluate concrete checkpoint replay INDEPENDENTLY for each active task (P0-19, P0-20, P0-25)!
        thread_impact = ThreadImpactKind.COMPATIBLE
        thread_reason = "All active pending tasks replay identically under v2."
        thread_witness = None

        for task in tasks:
            if task.decode_warnings:
                thread_impact = ThreadImpactKind.UNKNOWN
                thread_reason = "; ".join(task.decode_warnings)
                continue
            pnode = task.node_name
            if not pnode:
                thread_impact = ThreadImpactKind.UNKNOWN
                thread_reason = f"Active task `{task.task_id}` has unresolved node name."
                continue
            # P0-23 & Claude P1-7: Pending node absent from v1 -> UNKNOWN (NEVER skip silently!)
            if pnode not in v1.nodes:
                thread_impact = ThreadImpactKind.UNKNOWN
                thread_reason = (
                    f"Pending node `{pnode}` not present in v1 workflow IR (wrong v1 source?)."
                )
                continue

            task_state = task.input_state if task.input_state is not None else rec.channel_values
            ev, fkind, witness, ureason = evaluate_node_on_checkpoint(
                v1.nodes[pnode],
                v2.nodes[pnode],
                task_names_v1=task_names_v1,
                task_names_v2=task_names_v2,
                tasks_v1=v1.tasks,
                tasks_v2=v2.tasks,
                initial_state=task_state,
                persisted_resume_values=task.resume_values,
                persisted_task_slots=task.cached_results,
                expected_pending_interrupts=task.interrupts or None,
            )
            if ev == EpistemicVerdict.UNSAFE:
                thread_impact = (
                    ThreadImpactKind.STALE_TASK_RESULT
                    if fkind == FindingKind.STALE_TASK_RESULT
                    else ThreadImpactKind.ANSWER_REBOUND
                )
                thread_reason = (
                    witness.explanation
                    if witness is not None
                    else f"Replay divergence in pending node `{pnode}`."
                )
                thread_witness = witness
                break
            if ev == EpistemicVerdict.UNKNOWN:
                thread_impact = ThreadImpactKind.UNKNOWN
                thread_reason = ureason or f"Opaque construct in pending node `{pnode}`."

        if thread_impact == ThreadImpactKind.COMPATIBLE and non_idemp_fields:
            for t in tasks:
                pnode = t.node_name
                if (
                    pnode
                    and pnode in v2.nodes
                    and (set(v2.nodes[pnode].writes_channels) & non_idemp_fields)
                ):
                    thread_impact = ThreadImpactKind.REDUCER_NON_IDEMPOTENT
                    thread_reason = (
                        f"Pending node `{pnode}` writes non-idempotent reducer channel(s)."
                    )
                    break

        results.append(
            ThreadImpactResult(
                thread_id=rec.thread_id,
                checkpoint_ns=rec.checkpoint_ns,
                checkpoint_id=rec.checkpoint_id,
                pending_nodes=rec.pending_nodes,
                impact=thread_impact,
                reason=thread_reason,
                witness=thread_witness,
            )
        )
        counts[thread_impact] += 1

    unsafe_kinds = {
        ThreadImpactKind.ANSWER_REBOUND,
        ThreadImpactKind.STALE_TASK_RESULT,
        ThreadImpactKind.MISSING_NODE,
        ThreadImpactKind.MISSING_EDGE_TARGET,
        ThreadImpactKind.SCHEMA_DRIFT,
        ThreadImpactKind.REDUCER_DROPPED,
        ThreadImpactKind.REDUCER_NON_IDEMPOTENT,
    }
    if any(counts[k] > 0 for k in unsafe_kinds):
        verdict = EpistemicVerdict.UNSAFE
    elif (
        decode_errors
        or counts[ThreadImpactKind.UNKNOWN] > 0
        or (len(results) == 0 and completed_skipped == 0)
    ):
        verdict = EpistemicVerdict.UNKNOWN
    else:
        verdict = EpistemicVerdict.SAFE

    return ScanReport(
        checkpoint_source=str(checkpoint_path),
        v1_path=v1.source_path,
        v2_path=v2.source_path,
        verdict=verdict,
        total_threads=len(results),
        completed_threads_skipped=completed_skipped,
        impact_counts={k: v for k, v in counts.items() if v > 0},
        threads=results,
        input_errors=[],
        decode_errors=decode_errors,
    )
