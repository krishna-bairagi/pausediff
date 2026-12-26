"""Non-executing Python AST linter for durable-agent replay & reducer traps (PD001-PD005).

Rules:
  - PD001: Non-deterministic entropy (`uuid.uuid4`, `datetime.now`, `time.time`,
           `random.*`, `os.urandom`, `secrets.*`, including aliased imports) executed on a
           path that can reach an `interrupt()` (including loop back-edges!).
  - PD002: Unguarded side-effect call (HTTP/DB/email/payment calls like `requests.post`,
           `httpx.post`, `stripe.*.create`, `smtplib`, `sendgrid`, `boto3`, `send_email`)
           on a path that can reach an `interrupt()` (including loop back-edges and inside
           interruptible `@task` bodies!).
  - PD003: Misplaced `Annotated` reducer not in the final metadata slot (LangGraph #10302).
  - PD004: Non-idempotent `operator.add` reducer on a state channel written by an
           interruptible or retryable node.
  - PD005: Dynamic `eval`/`exec`/`getattr`/`__import__` on a path that can reach an
           `interrupt()` (prevents static replay proof).
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

from pausediff.ir.workflow_compiler import (
    build_import_map,
    compile_workflow_source,
    resolve_symbol,
)
from pausediff.models import LintFinding, LintReport, LintRuleId, Severity

_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {".venv", "venv", "__pycache__", ".git", "node_modules", "build", "dist"}
)

_NONDET_CANONICAL: frozenset[str] = frozenset(
    {
        "uuid.uuid4",
        "uuid.uuid1",
        "uuid.uuid3",
        "uuid.uuid5",
        "uuid4",
        "uuid1",
        "time.time",
        "time.time_ns",
        "time.monotonic",
        "time.monotonic_ns",
        "time.perf_counter",
        "time.perf_counter_ns",
        "datetime.now",
        "datetime.utcnow",
        "datetime.today",
        "datetime.datetime.now",
        "datetime.datetime.utcnow",
        "datetime.datetime.today",
        "datetime.date.today",
        "date.today",
        "random.random",
        "random.randint",
        "random.randrange",
        "random.choice",
        "random.choices",
        "random.sample",
        "random.shuffle",
        "random.uniform",
        "random.gauss",
        "secrets.token_hex",
        "secrets.token_urlsafe",
        "secrets.token_bytes",
        "secrets.choice",
        "os.urandom",
    }
)

_HTTP_MUTATING_METHODS: frozenset[str] = frozenset({"post", "put", "delete", "patch"})

_SIDE_EFFECT_CALLS: frozenset[str] = frozenset(
    {
        "requests.post",
        "requests.put",
        "requests.delete",
        "requests.patch",
        "httpx.post",
        "httpx.put",
        "httpx.delete",
        "httpx.patch",
    }
)

_SIDE_EFFECT_ROOTS: frozenset[str] = frozenset({"stripe", "smtplib", "sendgrid", "boto3"})

_SIDE_EFFECT_EXACT_OR_PREFIX_VERBS: tuple[str, ...] = (
    "send_email",
    "send_sms",
    "send_notification",
    "send_webhook",
    "send_message",
    "send_alert",
    "charge_",
    "refund_",
    "debit_",
    "transfer_",
    "publish_event",
    "dispatch_",
)


def _attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _byte_col_to_char_col(lines: list[str], lineno: int, byte_col: int) -> int:
    if 1 <= lineno <= len(lines):
        raw = lines[lineno - 1].encode("utf-8")
        return len(raw[: max(0, byte_col)].decode("utf-8", errors="replace"))
    return max(0, byte_col)


def _is_langgraph_task_decorator(
    func: ast.FunctionDef | ast.AsyncFunctionDef, import_map: dict[str, str]
) -> bool:
    for dec in func.decorator_list:
        expr = dec.func if isinstance(dec, ast.Call) else dec
        resolved = resolve_symbol(expr, import_map)
        if resolved in ("langgraph.func.task", "langgraph.task", "task"):
            return True
    return False


def _is_interrupt_call(call: ast.Call, import_map: dict[str, str], local_aliases: set[str]) -> bool:
    chain = _attr_chain(call.func)
    if not chain:
        return False
    resolved = resolve_symbol(call.func, import_map)
    if resolved == "langgraph.types.interrupt" or chain[-1] == "interrupt":
        return True
    return bool(len(chain) == 1 and chain[0] in local_aliases)


def _collect_expr_calls_in_order(expr: ast.AST) -> list[ast.Call]:
    """Collect Call nodes in true Python evaluation order: func BEFORE args/keywords, skip Lambdas."""
    calls: list[ast.Call] = []

    class _ExprCollector(ast.NodeVisitor):
        def visit_Lambda(self, node: ast.Lambda) -> None:
            # Deferred execution — never fires inline! (Claude P0-1, P1-15)
            return

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            return

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            return

        def visit_Call(self, node: ast.Call) -> None:
            # Visit func FIRST (catches chained `datetime.now().isoformat()`, `requests.post().raise_for_status()`, `getattr(s,"h")()`)
            self.visit(node.func)
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw.value)
            calls.append(node)

    _ExprCollector().visit(expr)
    return calls


def _collect_http_client_vars(
    func: ast.FunctionDef | ast.AsyncFunctionDef, import_map: dict[str, str]
) -> set[str]:
    """Track local variables bound to requests/httpx clients or sessions (Claude P0-2)."""
    http_vars: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            resolved = resolve_symbol(node.value.func, import_map)
            if resolved.startswith(("requests.", "httpx.")):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        http_vars.add(tgt.id)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if isinstance(item.context_expr, ast.Call) and isinstance(
                    item.optional_vars, ast.Name
                ):
                    resolved = resolve_symbol(item.context_expr.func, import_map)
                    if resolved.startswith(("requests.", "httpx.")):
                        http_vars.add(item.optional_vars.id)
    return http_vars


def _stmt_contains_interrupt(
    stmt: ast.stmt, import_map: dict[str, str], local_aliases: set[str]
) -> bool:
    for node in ast.walk(stmt):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call) and _is_interrupt_call(node, import_map, local_aliases):
            return True
    return False


def _block_contains_interrupt(
    stmts: list[ast.stmt], import_map: dict[str, str], local_aliases: set[str]
) -> bool:
    return any(_stmt_contains_interrupt(s, import_map, local_aliases) for s in stmts)


def _collect_calls_reaching_interrupt(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    import_map: dict[str, str],
    local_aliases: set[str],
) -> list[ast.Call]:
    """Return every Call on a control-flow path that can reach a subsequent `interrupt()`.

    Handles:
      - Sequential order within expressions & blocks
      - Loop back-edges (P0-26): a call AFTER `interrupt()` inside a loop reaches the NEXT
        iteration's `interrupt()` on replay!
      - Mutually exclusive `if/else` branches (P1-15): a call in `if` does NOT reach an
        `interrupt()` that lives ONLY in `else`!
    """
    hazard_calls: list[ast.Call] = []

    def _visit_expr_calls(expr: ast.AST, *, interrupt_follows: bool) -> bool:
        """Process calls inside one expression; returns True if expr itself contains interrupt."""
        calls = _collect_expr_calls_in_order(expr)
        last_int = -1
        for i, c in enumerate(calls):
            if _is_interrupt_call(c, import_map, local_aliases):
                last_int = i
        if interrupt_follows:
            hazard_calls.extend(calls)
        elif last_int >= 0:
            hazard_calls.extend(calls[:last_int])
        return last_int >= 0

    def _walk_block(stmts: list[ast.stmt], *, interrupt_after: bool) -> None:
        # Compute suffix reachability: whether any statement after index i can reach an interrupt
        n = len(stmts)
        suffix_has_int = [False] * (n + 1)
        suffix_has_int[n] = interrupt_after
        for i in range(n - 1, -1, -1):
            stmt = stmts[i]
            if isinstance(stmt, (ast.Return, ast.Raise)):
                # Statements after return/raise are unreachable from this statement
                suffix_has_int[i] = _stmt_contains_interrupt(stmt, import_map, local_aliases)
            else:
                suffix_has_int[i] = suffix_has_int[i + 1] or _stmt_contains_interrupt(
                    stmt, import_map, local_aliases
                )

        for i, stmt in enumerate(stmts):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            after_this = (
                False if isinstance(stmt, (ast.Return, ast.Raise)) else suffix_has_int[i + 1]
            )

            if isinstance(stmt, ast.If):
                # Test expression can reach interrupt in either branch OR after the if
                test_reaches = (
                    after_this
                    or _block_contains_interrupt(stmt.body, import_map, local_aliases)
                    or _block_contains_interrupt(stmt.orelse, import_map, local_aliases)
                )
                _visit_expr_calls(stmt.test, interrupt_follows=test_reaches)
                # Mutually exclusive branches: each branch ONLY sees `after_this`, NOT the sibling branch!
                _walk_block(stmt.body, interrupt_after=after_this)
                _walk_block(stmt.orelse, interrupt_after=after_this)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                loop_has_int = _block_contains_interrupt(stmt.body, import_map, local_aliases)
                iter_reaches = (
                    after_this
                    or loop_has_int
                    or _block_contains_interrupt(stmt.orelse, import_map, local_aliases)
                )
                _visit_expr_calls(stmt.iter, interrupt_follows=iter_reaches)
                # P0-26: Loop back-edge! Any statement in loop body can reach the NEXT iteration's interrupt!
                _walk_block(stmt.body, interrupt_after=after_this or loop_has_int)
                _walk_block(stmt.orelse, interrupt_after=after_this)
            elif isinstance(stmt, ast.While):
                loop_has_int = _block_contains_interrupt(
                    stmt.body, import_map, local_aliases
                ) or any(
                    _is_interrupt_call(c, import_map, local_aliases)
                    for c in _collect_expr_calls_in_order(stmt.test)
                )
                _visit_expr_calls(stmt.test, interrupt_follows=after_this or loop_has_int)
                _walk_block(stmt.body, interrupt_after=after_this or loop_has_int)
                _walk_block(stmt.orelse, interrupt_after=after_this)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                body_has_int = _block_contains_interrupt(stmt.body, import_map, local_aliases)
                for item in stmt.items:
                    _visit_expr_calls(
                        item.context_expr, interrupt_follows=after_this or body_has_int
                    )
                _walk_block(stmt.body, interrupt_after=after_this)
            elif isinstance(stmt, ast.Try):
                handler_has_int = any(
                    _block_contains_interrupt(h.body, import_map, local_aliases)
                    for h in stmt.handlers
                )
                final_has_int = _block_contains_interrupt(stmt.finalbody, import_map, local_aliases)
                else_has_int = _block_contains_interrupt(stmt.orelse, import_map, local_aliases)
                _walk_block(
                    stmt.body,
                    interrupt_after=after_this or handler_has_int or final_has_int or else_has_int,
                )
                for h in stmt.handlers:
                    _walk_block(h.body, interrupt_after=after_this or final_has_int)
                _walk_block(stmt.orelse, interrupt_after=after_this or final_has_int)
                _walk_block(stmt.finalbody, interrupt_after=after_this)
            else:
                # Simple statement: inspect all expressions inside it
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.expr):
                        _visit_expr_calls(child, interrupt_follows=after_this)

    _walk_block(func.body, interrupt_after=False)
    return hazard_calls


def lint_source(source: str | bytes, *, file_path: str = "<memory>") -> LintReport:
    """Lint Python source text/bytes for durable-agent replay & reducer traps (non-executing)."""
    try:
        text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else source
        lines = text.splitlines()
        tree = ast.parse(source, filename=file_path)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return LintReport(
            files_scanned=1,
            parse_errors=[f"{file_path}: {type(exc).__name__}: {exc}"],
            findings=[],
        )

    import_map = build_import_map(tree)
    ir = compile_workflow_source(source, source_path=file_path)
    findings: list[LintFinding] = []
    seen: set[tuple[LintRuleId, int, int]] = set()

    def _emit(
        rule: LintRuleId,
        sev: Severity,
        line: int,
        raw_col: int,
        symbol: str,
        msg: str,
        sug: str,
    ) -> None:
        col = _byte_col_to_char_col(lines, line, raw_col)
        key = (rule, line, col)
        if key in seen:
            return
        seen.add(key)
        findings.append(
            LintFinding(
                rule_id=rule,
                severity=sev,
                file_path=file_path,
                line=line,
                column=col,
                symbol=symbol,
                message=msg,
                suggestion=sug,
            )
        )

    # PD003 & PD004 from compiled WorkflowIR state schema
    for fname, field in sorted(ir.state_fields.items()):
        if field.misplaced_reducer:
            _emit(
                LintRuleId.PD003_MISPLACED_ANNOTATED_REDUCER,
                Severity.CRITICAL,
                field.line,
                0,
                fname,
                (
                    f"State field `{fname}` places reducer `{field.misplaced_reducer_name}` "
                    "before trailing `Annotated` metadata (LangGraph #10302); LangGraph "
                    "silently ignores it and overwrites parallel writes."
                ),
                f"Move `{field.misplaced_reducer_name}` to the final position in `Annotated[...]`.",
            )
        if field.reducer_name and (
            field.reducer_name in ("add", "operator.add")
            or field.reducer_name.split(".")[-1] == "add"
        ):
            writers = sorted(
                n
                for n, nir in ir.nodes.items()
                if fname in nir.writes_channels and (nir.has_retry_policy or bool(nir.interrupts))
            )
            if writers:
                _emit(
                    LintRuleId.PD004_NON_IDEMPOTENT_REDUCER,
                    Severity.MEDIUM,
                    field.line,
                    0,
                    fname,
                    (
                        f"Channel `{fname}` uses non-idempotent `{field.reducer_name}` reducer "
                        f"written by interruptible/retryable node(s) {', '.join(writers)}."
                    ),
                    "Use an ID-deduplicating reducer (e.g., `add_messages` or keyed dict merge).",
                )

    # Collect module-level local interrupt aliases (`ask = interrupt`)
    module_int_aliases: set[str] = {"interrupt"}
    for alias, target in import_map.items():
        if target == "langgraph.types.interrupt":
            module_int_aliases.add(alias)
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Name)
            and stmt.value.id in module_int_aliases
        ):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    module_int_aliases.add(tgt.id)

    # PD001, PD002, PD005: inspect every function (INCLUDING @task bodies that contain interrupt()! P0-27)
    task_names = set(ir.task_functions)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        is_lg_task = _is_langgraph_task_decorator(node, import_map)
        local_aliases = set(module_int_aliases)
        for sub in node.body:
            if (
                isinstance(sub, ast.Assign)
                and isinstance(sub.value, ast.Name)
                and sub.value.id in local_aliases
            ):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        local_aliases.add(tgt.id)

        # If this is a LangGraph @task that does NOT contain interrupt(), its body is cached as a whole
        if is_lg_task and not _block_contains_interrupt(node.body, import_map, local_aliases):
            continue

        http_vars = _collect_http_client_vars(node, import_map)
        hazard_calls = _collect_calls_reaching_interrupt(node, import_map, local_aliases)

        for c in hazard_calls:
            if _is_interrupt_call(c, import_map, local_aliases):
                continue
            chain = _attr_chain(c.func)
            full = ".".join(chain)
            resolved = resolve_symbol(c.func, import_map)
            last = chain[-1] if chain else ""
            resolved_root = resolved.split(".")[0] if resolved else ""

            # Skip calls to @task wrappers (their return values are cached by LangGraph)
            if last in task_names and len(chain) == 1:
                continue

            # PD001: Non-deterministic entropy
            if resolved in _NONDET_CANONICAL or full in _NONDET_CANONICAL:
                _emit(
                    LintRuleId.PD001_NONDETERMINISTIC_PRE_INTERRUPT,
                    Severity.HIGH,
                    c.lineno,
                    c.col_offset,
                    full or resolved,
                    (
                        f"Non-deterministic call `{full or resolved}()` can reach `interrupt()` "
                        f"in `{node.name}` outside a cached `@task`. On checkpoint resume, "
                        "LangGraph re-executes it and produces a different value."
                    ),
                    f"Wrap `{full or resolved}()` in a `@task` so its result is persisted across replays.",
                )
                continue

            # PD002: Confirmed external side-effecting APIs (Claude P0-2, P1-14, P1-15)
            is_http_client_mut = (
                len(chain) >= 2 and chain[0] in http_vars and last in _HTTP_MUTATING_METHODS
            )
            is_known_side_effect_root = resolved_root in _SIDE_EFFECT_ROOTS
            is_side_effect_verb = any(
                last == p or (p.endswith("_") and last.startswith(p))
                for p in _SIDE_EFFECT_EXACT_OR_PREFIX_VERBS
            )
            if (
                resolved in _SIDE_EFFECT_CALLS
                or full in _SIDE_EFFECT_CALLS
                or is_http_client_mut
                or is_known_side_effect_root
                or is_side_effect_verb
            ):
                _emit(
                    LintRuleId.PD002_UNGUARDED_SIDE_EFFECT,
                    Severity.CRITICAL,
                    c.lineno,
                    c.col_offset,
                    full or last,
                    (
                        f"Side-effecting call `{full or last}()` can execute before an `interrupt()` "
                        f"in `{node.name}` (including across loop replays). Every resume re-executes it!"
                    ),
                    f"Wrap `{full or last}()` in an idempotent `@task` or move it strictly AFTER all interrupts.",
                )
                continue

            # PD005: Dynamic dispatch upstream of interrupt
            if last in ("eval", "exec", "getattr", "__import__") or resolved in (
                "builtins.eval",
                "builtins.exec",
                "builtins.getattr",
                "builtins.__import__",
            ):
                _emit(
                    LintRuleId.PD005_OPAQUE_DYNAMIC_PRE_INTERRUPT,
                    Severity.MEDIUM,
                    c.lineno,
                    c.col_offset,
                    last or resolved,
                    (
                        f"Dynamic `{last or resolved}()` call can reach `interrupt()` in `{node.name}`, "
                        "preventing static replay compatibility verification (forces UNKNOWN verdict)."
                    ),
                    "Replace dynamic dispatch with explicit static branching or isolate behind `@task`.",
                )

    findings.sort(key=lambda f: (f.file_path, f.line, f.column, f.rule_id.value))
    return LintReport(files_scanned=1, parse_errors=[], findings=findings)


def iter_python_files(paths: Iterable[Path]) -> list[Path]:
    """Collect unique `.py` files, excluding build/venv dirs ONLY relative to each scan root."""
    files: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if p.is_file() and p.suffix == ".py":
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*.py")):
                rel_parts = child.relative_to(p).parts[:-1]
                if any(part in _EXCLUDED_DIR_NAMES for part in rel_parts):
                    continue
                rp = child.resolve()
                if rp not in seen:
                    seen.add(rp)
                    files.append(child)
    return files


def lint_paths(paths: Iterable[Path]) -> LintReport:
    """Recursively lint Python files/directories without executing any target file."""
    py_files = iter_python_files(paths)
    all_findings: list[LintFinding] = []
    parse_errors: list[str] = []

    for fpath in py_files:
        try:
            raw = fpath.read_bytes()
            rep = lint_source(raw, file_path=str(fpath))
        except Exception as exc:
            parse_errors.append(f"{fpath}: {type(exc).__name__}: {exc}")
            continue
        parse_errors.extend(rep.parse_errors)
        all_findings.extend(rep.findings)

    all_findings.sort(key=lambda f: (f.file_path, f.line, f.column, f.rule_id.value))
    return LintReport(
        files_scanned=len(py_files),
        parse_errors=parse_errors,
        findings=all_findings,
    )
