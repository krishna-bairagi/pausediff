"""Engine 1: Non-executing Python AST compiler for LangGraph & durable Python agent workflows.

Hardened by multi-model gstack /review (Codex gpt-6.3-astra + Claude claude-sonnet-5-5):
  - Import & lexical alias resolver (`from langgraph.types import interrupt as ask`,
    `from langgraph.func import task as lg_task`, `from operator import add as plus`,
    local `ask = interrupt`).
  - Lexical scope-safe function resolution (nested/class definitions never overwrite
    top-level node functions; `_NodeBodyAnalyzer` does not descend into nested defs/lambdas).
  - Transitive helper call-graph analysis (`may_sync` / `is_opaque` fixed-point propagation).
  - Per-graph `StateGraph` tracking, fluent chained builders (`.add_node().add_edge()`),
    and keyword-argument registration (`add_node(node="...", action=...)`).
  - Comprehension evaluation order (`generators` before `elt`), loop-enclosing opaque
    detection, receiver-aware pure methods (never treats `requests.get()` or `db.get()` as
    pure), and `set`/`frozenset` excluded from deterministic pure builtins.
  - Transitive state class inheritance, `MessagesState`, unwrapped `NotRequired`/`Required`/
    `Optional` around `Annotated[...]`, AST reducer fingerprinting (catches lambda/custom
    reducer replacements!), and separated `hard_reads_channels` vs `soft_reads_channels`.
  - Extracts `response_schema` from `interrupt(..., response_schema=...)` and full `TaskIR`
    bodies (catching `@task` functions that call `interrupt()`!).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

from pausediff.models import (
    EdgeIR,
    InterruptSiteIR,
    NodeIR,
    OpaqueConstructIR,
    StateFieldIR,
    TaskCallSiteIR,
    TaskIR,
    WorkflowIR,
)

# Deterministic pure Python builtins (note: `set` / `frozenset` excluded due to hash-seed order!)
SAFE_PURE_BUILTINS: frozenset[str] = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "map",
        "max",
        "min",
        "range",
        "reversed",
        "round",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    }
)

SAFE_PURE_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "copy",
        "count",
        "endswith",
        "extend",
        "format",
        "get",
        "index",
        "items",
        "join",
        "keys",
        "lower",
        "lstrip",
        "pop",
        "replace",
        "result",
        "rstrip",
        "setdefault",
        "sort",
        "split",
        "startswith",
        "strip",
        "title",
        "update",
        "upper",
        "values",
    }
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


def _unparse_safe(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


def build_import_map(tree: ast.Module) -> dict[str, str]:
    """Map local imported names to their canonical dotted module.symbol paths."""
    mapping: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local = alias.asname or alias.name
                mapping[local] = alias.name
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                mapping[local] = f"{mod}.{alias.name}" if mod else alias.name
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            rhs_chain = _attr_chain(stmt.value)
            if rhs_chain:
                resolved_root = mapping.get(rhs_chain[0], rhs_chain[0])
                full = ".".join([resolved_root, *rhs_chain[1:]])
                mapping[stmt.targets[0].id] = full
    return mapping


def resolve_symbol(expr: ast.AST, import_map: dict[str, str]) -> str:
    """Resolve an AST call target or name through `import_map`."""
    chain = _attr_chain(expr)
    if not chain:
        return ""
    head = import_map.get(chain[0], chain[0])
    if len(chain) == 1:
        return head
    return f"{head}.{'.'.join(chain[1:])}"


def _is_interrupt_symbol(resolved: str, raw_last: str) -> bool:
    return (
        resolved in ("langgraph.types.interrupt", "interrupt")
        or (resolved.endswith(".interrupt") and "langgraph" in resolved)
        or (not resolved and raw_last == "interrupt")
    )


def _is_task_decorator(dec: ast.AST, import_map: dict[str, str]) -> bool:
    expr = dec.func if isinstance(dec, ast.Call) else dec
    resolved = resolve_symbol(expr, import_map)
    return resolved in ("langgraph.func.task", "task") or (
        resolved.endswith(".task") and "langgraph" in resolved
    )


def _unwrap_annotated(
    ann: ast.AST, type_aliases: dict[str, ast.AST]
) -> tuple[ast.Subscript | None, bool]:
    """Unwrap Required/NotRequired/Optional around Annotated[...], tracking NotRequired presence."""
    cur = ann
    saw_not_required = False
    seen_ids: set[int] = set()
    while id(cur) not in seen_ids:
        seen_ids.add(id(cur))
        if isinstance(cur, ast.Name) and cur.id in type_aliases:
            cur = type_aliases[cur.id]
            continue
        if isinstance(cur, ast.Subscript):
            chain = _attr_chain(cur.value)
            head = chain[-1] if chain else ""
            if head == "Annotated":
                return cur, saw_not_required
            if head == "NotRequired":
                saw_not_required = True
                cur = cur.slice
                continue
            if head in ("Required", "ReadOnly", "Optional"):
                cur = cur.slice
                continue
        break
    return None, saw_not_required


def _looks_like_callable_reducer(node: ast.AST) -> bool:
    """Return True if an Annotated metadata element is callable (not a string/number/None doc)."""
    if isinstance(node, ast.Constant):
        return False
    return bool(isinstance(node, (ast.Lambda, ast.Name, ast.Attribute)))


def _extract_state_classes(
    tree: ast.Module, import_map: dict[str, str]
) -> tuple[dict[str, dict[str, StateFieldIR]], dict[str, bool]]:
    """Extract TypedDict & Pydantic BaseModel state classes with inheritance & MessagesState."""
    type_aliases: dict[str, ast.AST] = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            type_aliases[stmt.targets[0].id] = stmt.value

    raw_defs: dict[str, ast.ClassDef] = {
        stmt.name: stmt for stmt in tree.body if isinstance(stmt, ast.ClassDef)
    }

    # Built-in LangGraph MessagesState seed
    classes: dict[str, dict[str, StateFieldIR]] = {
        "MessagesState": {
            "messages": StateFieldIR(
                name="messages",
                annotation="Annotated[list, add_messages]",
                required=True,
                has_default=False,
                reducer_name="add_messages",
                reducer_fingerprint="langgraph.graph.message.add_messages",
                line=1,
            )
        }
    }
    is_pydantic: dict[str, bool] = {"MessagesState": False}

    def _classify_class(cname: str, visiting: set[str]) -> tuple[bool, bool]:
        """Return (is_state_class, is_pydantic_model) transitively across local bases."""
        if cname in classes:
            return True, is_pydantic[cname]
        if cname in visiting or cname not in raw_defs:
            return False, False
        visiting.add(cname)
        cdef = raw_defs[cname]
        inherited_fields: dict[str, StateFieldIR] = {}
        state_like = False
        pyd = False

        for base in cdef.bases:
            bres = resolve_symbol(base, import_map)
            blast = bres.split(".")[-1]
            if blast == "TypedDict":
                state_like = True
            elif blast == "BaseModel":
                state_like = True
                pyd = True
            elif blast == "MessagesState":
                state_like = True
                inherited_fields.update(classes["MessagesState"])
            elif blast in raw_defs:
                b_ok, b_pyd = _classify_class(blast, visiting)
                if b_ok:
                    state_like = True
                    pyd = pyd or b_pyd
                    inherited_fields.update(classes[blast])

        if not state_like:
            visiting.discard(cname)
            return False, False

        is_total_false = any(
            kw.arg == "total" and isinstance(kw.value, ast.Constant) and kw.value.value is False
            for kw in cdef.keywords
        )

        fields = dict(inherited_fields)
        for item in cdef.body:
            if not isinstance(item, ast.AnnAssign) or not isinstance(item.target, ast.Name):
                continue
            fname = item.target.id
            ann = item.annotation
            ann_str = _unparse_safe(ann)

            # Check Field(...) ellipsis in Pydantic (Field(...) has NO default!)
            has_default = False
            if item.value is not None:
                if (
                    isinstance(item.value, ast.Call)
                    and _attr_chain(item.value.func)[-1:] == ["Field"]
                    and item.value.args
                    and isinstance(item.value.args[0], ast.Constant)
                    and item.value.args[0].value is Ellipsis
                ):
                    has_default = False
                else:
                    has_default = True

            annotated_node, saw_not_required = _unwrap_annotated(ann, type_aliases)
            # P0-07 / Claude P1-4: Optional[str] is nullable, NOT an optional TypedDict key!
            # Only NotRequired[...] or total=False makes a TypedDict key optional;
            # only an actual default makes a Pydantic BaseModel field optional.
            if pyd:
                required = not has_default
            else:
                required = not (is_total_false or saw_not_required or has_default)

            reducer_name: str | None = None
            reducer_fp: str | None = None
            misplaced = False
            misplaced_name: str | None = None

            if annotated_node is not None:
                sl = annotated_node.slice
                elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
                meta = elts[1:]
                if meta:
                    last_meta = meta[-1]
                    if _looks_like_callable_reducer(last_meta):
                        if isinstance(last_meta, ast.Lambda):
                            reducer_name = "<lambda>"
                            reducer_fp = ast.dump(last_meta, include_attributes=False)
                        else:
                            resolved_red = resolve_symbol(last_meta, import_map)
                            reducer_name = resolved_red.split(".")[-1]
                            reducer_fp = resolved_red
                    else:
                        # Check if a callable reducer was placed before trailing non-callable metadata (#10302!)
                        for earlier in meta[:-1]:
                            if _looks_like_callable_reducer(earlier):
                                misplaced = True
                                misplaced_name = (
                                    "<lambda>"
                                    if isinstance(earlier, ast.Lambda)
                                    else _unparse_safe(earlier)
                                )
                                break

            fields[fname] = StateFieldIR(
                name=fname,
                annotation=ann_str,
                required=required,
                has_default=has_default,
                reducer_name=reducer_name,
                reducer_fingerprint=reducer_fp,
                misplaced_reducer=misplaced,
                misplaced_reducer_name=misplaced_name,
                line=getattr(item, "lineno", 1),
            )

        classes[cname] = fields
        is_pydantic[cname] = pyd
        visiting.discard(cname)
        return True, pyd

    for cname in raw_defs:
        _classify_class(cname, set())

    return classes, is_pydantic


def _extract_command_literal_strings(
    ret_ann: ast.AST | None, import_map: dict[str, str]
) -> list[str]:
    """Extract string targets ONLY from `Command[Literal['a', 'b']]` annotations (P1-03)."""
    if ret_ann is None:
        return []
    targets: list[str] = []
    for sub in ast.walk(ret_ann):
        if isinstance(sub, ast.Subscript):
            res = resolve_symbol(sub.value, import_map)
            if res.split(".")[-1] == "Command":
                for inner in ast.walk(sub.slice):
                    if isinstance(inner, ast.Subscript):
                        ires = resolve_symbol(inner.value, import_map)
                        if ires.split(".")[-1] == "Literal":
                            elts = (
                                inner.slice.elts
                                if isinstance(inner.slice, ast.Tuple)
                                else [inner.slice]
                            )
                            for el in elts:
                                if isinstance(el, ast.Constant) and isinstance(el.value, str):
                                    targets.append(el.value)
    return sorted(set(targets))


def _extract_router_literal_strings(
    ret_ann: ast.AST | None, import_map: dict[str, str]
) -> list[str]:
    """Extract string targets from conditional-edge router `Literal[...]` return annotations."""
    if ret_ann is None:
        return []
    targets: list[str] = []
    for sub in ast.walk(ret_ann):
        if isinstance(sub, ast.Subscript):
            res = resolve_symbol(sub.value, import_map)
            if res.split(".")[-1] == "Literal":
                elts = sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]
                for el in elts:
                    if isinstance(el, ast.Constant) and isinstance(el.value, str):
                        targets.append(el.value)
    return sorted(set(targets))


def _root_var_name(node: ast.AST) -> str | None:
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id
    return None


class _NodeBodyAnalyzer(ast.NodeVisitor):
    """Extract ordered interrupt/@task sites, reads/writes, Command/Send, and opaque calls."""

    def __init__(
        self,
        func: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        import_map: dict[str, str],
        task_names: set[str],
        task_map: dict[str, TaskIR],
        local_helpers: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        shadowed_builtins: set[str],
    ) -> None:
        self.func = func
        self.import_map = import_map
        self.task_names = task_names
        self.task_map = task_map
        self.local_helpers = local_helpers
        self.shadowed_builtins = shadowed_builtins
        self.state_param = func.args.args[0].arg if func.args.args else "state"

        self.interrupts: list[InterruptSiteIR] = []
        self.task_calls: list[TaskCallSiteIR] = []
        # Each opaque entry stores (order, loop_frame_ids, OpaqueConstructIR)
        self.all_opaque: list[tuple[int, frozenset[int], OpaqueConstructIR]] = []
        self.called_helpers: set[str] = set()
        self.command_gotos: set[str] = set(
            _extract_command_literal_strings(func.returns, import_map)
        )
        self.send_targets: set[str] = set()
        self.dynamic_routes: list[str] = []
        self.hard_reads: set[str] = set()
        self.soft_reads: set[str] = set()
        self.writes_channels: set[str] = set()
        self.interrupt_aliases: set[str] = set()

        # Pure locals (state_param, loop vars, vars assigned from pure/literal expressions)
        self._pure_locals: set[str] = {self.state_param}
        self._dict_var_keys: dict[str, set[str]] = {}
        self._local_aliases: dict[str, str] = {}

        self._loop_stack: list[tuple[int, str]] = []
        self._next_loop_id = 0
        self._cond_stack: list[str] = []
        self._assign_target_stack: list[str | None] = []
        self._order_counter = 0
        self._sync_events: list[tuple[int, frozenset[int]]] = []

    def _next_order(self) -> int:
        val = self._order_counter
        self._order_counter += 1
        return val

    def _active_loops(self) -> frozenset[int]:
        return frozenset(lid for lid, _ in self._loop_stack)

    def _resolve_call_name(self, func_expr: ast.AST) -> tuple[str, str]:
        chain = _attr_chain(func_expr)
        raw_last = chain[-1] if chain else ""
        if chain and chain[0] in self._local_aliases:
            head = self._local_aliases[chain[0]]
            resolved = f"{head}.{'.'.join(chain[1:])}" if len(chain) > 1 else head
        else:
            resolved = resolve_symbol(func_expr, self.import_map)
        return resolved, raw_last

    # P0-02 / P0-03: Do NOT descend into nested function/class/lambda definitions!
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node is self.func:
            for stmt in node.body:
                self.visit(stmt)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if node is self.func:
            for stmt in node.body:
                self.visit(stmt)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def _visit_comp(self, generators: list[ast.comprehension], exprs: list[ast.AST]) -> None:
        # Claude P0-1: Visit generators BEFORE elt, inside a loop frame!
        pushed = 0
        for gen in generators:
            self.visit(gen.iter)
            lid = self._next_loop_id
            self._next_loop_id += 1
            self._loop_stack.append((lid, _unparse_safe(gen.iter)))
            pushed += 1
            if isinstance(gen.target, ast.Name):
                self._pure_locals.add(gen.target.id)
            for cond in gen.ifs:
                self.visit(cond)
        try:
            for e in exprs:
                self.visit(e)
        finally:
            for _ in range(pushed):
                self._loop_stack.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node.generators, [node.key, node.value])

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        if isinstance(node.target, ast.Name):
            self._pure_locals.add(node.target.id)
        lid = self._next_loop_id
        self._next_loop_id += 1
        self._loop_stack.append((lid, _unparse_safe(node.iter)))
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._loop_stack.pop()
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit(node.iter)
        if isinstance(node.target, ast.Name):
            self._pure_locals.add(node.target.id)
        lid = self._next_loop_id
        self._next_loop_id += 1
        self._loop_stack.append((lid, _unparse_safe(node.iter)))
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._loop_stack.pop()
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        order = self._next_order()
        lid = self._next_loop_id
        self._next_loop_id += 1
        self._loop_stack.append((lid, f"while:{_unparse_safe(node.test)}"))
        self.all_opaque.append(
            (
                order,
                self._active_loops(),
                OpaqueConstructIR(
                    line=node.lineno,
                    column=node.col_offset,
                    kind="unbounded_while",
                    detail=f"while {_unparse_safe(node.test)}",
                ),
            )
        )
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._loop_stack.pop()
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        cond = _unparse_safe(node.test)
        self._cond_stack.append(cond)
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._cond_stack.pop()
        if node.orelse:
            self._cond_stack.append(f"not ({cond})")
            try:
                for stmt in node.orelse:
                    self.visit(stmt)
            finally:
                self._cond_stack.pop()

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        cond = _unparse_safe(node.test)
        self._cond_stack.append(cond)
        try:
            self.visit(node.body)
        finally:
            self._cond_stack.pop()
        self._cond_stack.append(f"not ({cond})")
        try:
            self.visit(node.orelse)
        finally:
            self._cond_stack.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        tgt = (
            node.targets[0].id
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            else None
        )
        self._assign_target_stack.append(tgt)
        try:
            self.visit(node.value)
        finally:
            self._assign_target_stack.pop()

        if tgt is not None:
            self._pure_locals.add(tgt)
            # Track local function aliasing (`ask = interrupt`)
            rhs_resolved, _ = self._resolve_call_name(node.value)
            if rhs_resolved and isinstance(node.value, (ast.Name, ast.Attribute)):
                self._local_aliases[tgt] = rhs_resolved
            # Track dict literal keys for local return dataflow (Claude P1-6)
            if isinstance(node.value, ast.Dict):
                keys = {
                    k.value
                    for k in node.value.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)
                }
                self._dict_var_keys[tgt] = keys
            else:
                self._dict_var_keys.pop(tgt, None)

        for t in node.targets:
            self.visit(t)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        tgt = node.target.id if isinstance(node.target, ast.Name) else None
        if node.value is not None:
            self._assign_target_stack.append(tgt)
            try:
                self.visit(node.value)
            finally:
                self._assign_target_stack.pop()
            if tgt is not None:
                self._pure_locals.add(tgt)
                if isinstance(node.value, ast.Dict):
                    self._dict_var_keys[tgt] = {
                        k.value
                        for k in node.value.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)
                    }

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == self.state_param
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            self.hard_reads.add(node.slice.value)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Track Pydantic BaseModel attribute reads (`state.currency`) as hard reads (Claude P1-4)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == self.state_param
            and node.attr not in SAFE_PURE_METHODS
        ):
            self.hard_reads.add(node.attr)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if isinstance(node.value, ast.Dict):
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    self.writes_channels.add(k.value)
        elif isinstance(node.value, ast.Name) and node.value.id in self._dict_var_keys:
            self.writes_channels.update(self._dict_var_keys[node.value.id])
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        resolved, raw_last = self._resolve_call_name(node.func)
        chain = _attr_chain(node.func)

        # state.get("field") -> soft read (defaulted, does NOT raise KeyError!)
        if (
            len(chain) == 2
            and chain[0] == self.state_param
            and chain[1] == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            self.soft_reads.add(node.args[0].value)

        # Evaluate receiver/func and arguments FIRST (Python left-to-right evaluation order, P1-04!)
        if isinstance(node.func, ast.Attribute):
            self.visit(node.func.value)
        elif not isinstance(node.func, ast.Name):
            self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for kw in node.keywords:
            self.visit(kw.value)

        # Command(goto=..., update={...})
        if resolved.split(".")[-1] == "Command":
            for kw in node.keywords:
                if kw.arg == "goto":
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        self.command_gotos.add(kw.value.value)
                    elif isinstance(kw.value, ast.Name) and kw.value.id in ("START", "END"):
                        self.command_gotos.add(f"__{kw.value.id.lower()}__")
                    elif isinstance(kw.value, (ast.List, ast.Tuple)):
                        for el in kw.value.elts:
                            if isinstance(el, ast.Constant) and isinstance(el.value, str):
                                self.command_gotos.add(el.value)
                            elif isinstance(el, ast.Name) and el.id in ("START", "END"):
                                self.command_gotos.add(f"__{el.id.lower()}__")
                            else:
                                self.dynamic_routes.append(
                                    f"Line {node.lineno}: dynamic Command(goto={_unparse_safe(el)})"
                                )
                    else:
                        self.dynamic_routes.append(
                            f"Line {node.lineno}: dynamic Command(goto={_unparse_safe(kw.value)})"
                        )
                elif kw.arg == "update":
                    if isinstance(kw.value, ast.Dict):
                        for k in kw.value.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                self.writes_channels.add(k.value)
                    elif isinstance(kw.value, ast.Name) and kw.value.id in self._dict_var_keys:
                        self.writes_channels.update(self._dict_var_keys[kw.value.id])
            return

        # Send("target_node", payload)
        if resolved.split(".")[-1] == "Send" and node.args:
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                self.send_targets.add(node.args[0].value)
            else:
                self.dynamic_routes.append(
                    f"Line {node.lineno}: dynamic Send({_unparse_safe(node.args[0])}, ...)"
                )
            return

        # interrupt(payload, response_schema=...) — supports import & local aliases (P0-01)!
        if _is_interrupt_symbol(resolved, raw_last):
            if raw_last and raw_last != "interrupt":
                self.interrupt_aliases.add(raw_last)
            order = self._next_order()
            self._sync_events.append((order, self._active_loops()))
            payload_str = (
                _unparse_safe(node.args[0])
                if node.args
                else (
                    _unparse_safe(
                        next(
                            (kw.value for kw in node.keywords if kw.arg == "value"),
                            node.keywords[0].value,
                        )
                    )
                    if node.keywords
                    else "None"
                )
            )
            resp_schema: str | None = None
            for kw in node.keywords:
                if kw.arg == "response_schema":
                    resp_schema = _unparse_safe(kw.value)
            tgt = self._assign_target_stack[-1] if self._assign_target_stack else None
            self.interrupts.append(
                InterruptSiteIR(
                    site_index=len(self.interrupts),
                    line=node.lineno,
                    column=node.col_offset,
                    payload_expr=payload_str,
                    response_schema_expr=resp_schema,
                    target_var=tgt,
                    in_loop=bool(self._loop_stack),
                    in_conditional=bool(self._cond_stack),
                    loop_iter_expr=self._loop_stack[-1][1] if self._loop_stack else None,
                    condition_expr=self._cond_stack[-1] if self._cond_stack else None,
                )
            )
            return

        # @task invocation
        if raw_last in self.task_names:
            order = self._next_order()
            self._sync_events.append((order, self._active_loops()))
            args_parts = [_unparse_safe(a) for a in node.args] + [
                f"{kw.arg}={_unparse_safe(kw.value)}" if kw.arg else f"**{_unparse_safe(kw.value)}"
                for kw in node.keywords
            ]
            tgt = self._assign_target_stack[-1] if self._assign_target_stack else None
            self.task_calls.append(
                TaskCallSiteIR(
                    site_index=len(self.task_calls),
                    line=node.lineno,
                    column=node.col_offset,
                    task_name=raw_last,
                    args_expr=", ".join(args_parts),
                    target_var=tgt,
                    in_loop=bool(self._loop_stack),
                    in_conditional=bool(self._cond_stack),
                    loop_iter_expr=self._loop_stack[-1][1] if self._loop_stack else None,
                )
            )
            # P0-16: If the @task body itself contains interrupt(), record opaque warning!
            tir = self.task_map.get(raw_last)
            if tir is not None and tir.contains_interrupt:
                self.all_opaque.append(
                    (
                        order,
                        self._active_loops(),
                        OpaqueConstructIR(
                            line=node.lineno,
                            column=node.col_offset,
                            kind="task_contains_interrupt",
                            detail=f"@task `{raw_last}` contains nested interrupt()",
                        ),
                    )
                )
            return

        # Track local helper calls for transitive call-graph propagation (P0-02)
        if not isinstance(node.func, ast.Attribute) and raw_last in self.local_helpers:
            self.called_helpers.add(raw_last)

        # Receiver-aware purity check (Claude P0-3)
        is_method = isinstance(node.func, ast.Attribute)
        is_safe = False
        if (
            not is_method
            and raw_last in SAFE_PURE_BUILTINS
            and raw_last not in self.shadowed_builtins
        ):
            is_safe = True
        elif isinstance(node.func, ast.Attribute) and raw_last in SAFE_PURE_METHODS:
            recv = node.func.value
            if isinstance(
                recv, (ast.Constant, ast.List, ast.Dict, ast.Tuple, ast.ListComp, ast.DictComp)
            ):
                is_safe = True
            elif isinstance(recv, ast.Call):
                # Chained pure call or task().result()
                _r_res, r_last = self._resolve_call_name(recv.func)
                if (
                    (raw_last == "result" and r_last in self.task_names)
                    or r_last in SAFE_PURE_BUILTINS
                    or r_last in SAFE_PURE_METHODS
                ):
                    is_safe = True
            else:
                root_var = _root_var_name(recv)
                if root_var is not None and root_var in self._pure_locals:
                    is_safe = True

        if not is_safe:
            order = self._next_order()
            kind = (
                "dynamic_eval"
                if raw_last in ("eval", "exec", "getattr", "__import__")
                else "opaque_call"
            )
            self.all_opaque.append(
                (
                    order,
                    self._active_loops(),
                    OpaqueConstructIR(
                        line=node.lineno,
                        column=node.col_offset,
                        kind=kind,
                        detail=resolved or raw_last or _unparse_safe(node.func),
                    ),
                )
            )

    def opaque_affecting_sync(self) -> list[OpaqueConstructIR]:
        """Return opaque constructs upstream of OR co-looping with any interrupt/@task site (P1-5)."""
        if not self._sync_events:
            return []
        max_sync_order = max(order for order, _ in self._sync_events)
        sync_loops = frozenset().union(*(loops for _, loops in self._sync_events))
        result: list[OpaqueConstructIR] = []
        for order, o_loops, oc in self.all_opaque:
            if order <= max_sync_order or (o_loops & sync_loops):
                result.append(oc)
        return result


@dataclass
class _GraphBuilderRec:
    var_name: str
    state_class_name: str | None = None
    nodes: dict[str, tuple[str, bool, int]] = None  # type: ignore[assignment]
    edges: list[EdgeIR] = None  # type: ignore[assignment]
    dynamic_warnings: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.nodes is None:
            self.nodes = {}
        if self.edges is None:
            self.edges = []
        if self.dynamic_warnings is None:
            self.dynamic_warnings = []


def _unwrap_builder_root(expr: ast.AST) -> tuple[str | None, ast.Call | None]:
    """Unwrap fluent chains like `StateGraph(State).add_node(...).add_edge(...)` (Claude P0-4)."""
    cur = expr
    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
        cur = cur.func.value
    if isinstance(cur, ast.Name):
        return cur.id, None
    if isinstance(cur, ast.Call):
        return None, cur
    return None, None


def _extract_graph_topology(
    tree: ast.Module,
    top_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    scoped_funcs: dict[str, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]],
    state_classes: dict[str, dict[str, StateFieldIR]],
    import_map: dict[str, str],
) -> tuple[
    str | None,
    dict[str, tuple[str, bool, ast.FunctionDef | ast.AsyncFunctionDef | None]],
    list[EdgeIR],
    list[str],
]:
    """Extract StateGraph topology with per-graph tracking, fluent chains, and keyword args."""
    graphs: dict[str, _GraphBuilderRec] = {}
    anon_counter = 0
    dynamic_warnings: list[str] = []

    def _const_node_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in ("START", "END"):
            return f"__{node.id.lower()}__"
        return None

    def _ensure_graph(gkey: str) -> _GraphBuilderRec:
        if gkey not in graphs:
            graphs[gkey] = _GraphBuilderRec(var_name=gkey)
        return graphs[gkey]

    def _state_from_ctor(call: ast.Call) -> str | None:
        arg = (
            call.args[0]
            if call.args
            else next((kw.value for kw in call.keywords if kw.arg == "state_schema"), None)
        )
        if arg is None:
            return None
        if isinstance(arg, ast.Name):
            if arg.id in state_classes:
                return arg.id
            if arg.id not in ("dict", "Any", "object"):
                dynamic_warnings.append(
                    f"Line {call.lineno}: StateGraph schema `{arg.id}` could not be resolved"
                )
        return None

    # Track which enclosing function scope each AST statement belongs to (P0-03!)
    def _walk_scope(stmts: list[ast.stmt], scope_key: str) -> None:
        nonlocal anon_counter
        for stmt in stmts:
            # Handle builder = StateGraph(State) or builder = StateGraph(State).add_node(...)
            if isinstance(stmt, ast.Assign):
                _root_var, root_call = _unwrap_builder_root(stmt.value)
                if root_call is not None:
                    res = resolve_symbol(root_call.func, import_map)
                    if res.split(".")[-1] == "StateGraph":
                        gname = (
                            stmt.targets[0].id
                            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                            else f"<anon_graph_{anon_counter}>"
                        )
                        anon_counter += 1
                        grec = _ensure_graph(gname)
                        sc = _state_from_ctor(root_call)
                        if sc is not None:
                            grec.state_class_name = sc
                        _process_chain(stmt.value, grec, scope_key)
                        continue

            # Walk nested calls in this statement (without descending into nested defs!)
            _visit_calls_in_stmt(stmt, scope_key)

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _walk_scope(stmt.body, stmt.name)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                _walk_scope(stmt.body, scope_key)
                _walk_scope(stmt.orelse, scope_key)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _walk_scope(stmt.body, scope_key)
            elif isinstance(stmt, ast.Try):
                _walk_scope(stmt.body, scope_key)
                for h in stmt.handlers:
                    _walk_scope(h.body, scope_key)
                _walk_scope(stmt.orelse, scope_key)
                _walk_scope(stmt.finalbody, scope_key)

    def _process_chain(expr: ast.AST, grec: _GraphBuilderRec, scope_key: str) -> None:
        # Collect fluent chain calls inner-to-outer
        calls: list[ast.Call] = []
        cur = expr
        while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
            calls.append(cur)
            cur = cur.func.value
        for c in reversed(calls):
            _handle_graph_method(c, grec, scope_key)

    def _visit_calls_in_stmt(stmt: ast.stmt, scope_key: str) -> None:
        # Collect direct calls in expression statements / assignments without descending into nested defs
        stack: list[ast.AST] = []
        if isinstance(stmt, (ast.Expr, ast.Assign, ast.Return)) and stmt.value is not None:
            stack.append(stmt.value)

        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
                method = cur.func.attr
                if method in ("add_node", "add_edge", "add_conditional_edges"):
                    root_var, root_call = _unwrap_builder_root(cur.func.value)
                    grec: _GraphBuilderRec | None = None
                    if root_var is not None:
                        grec = _ensure_graph(root_var)
                    elif (
                        root_call is not None
                        and resolve_symbol(root_call.func, import_map).split(".")[-1]
                        == "StateGraph"
                    ):
                        grec = _ensure_graph(f"<chain_{cur.lineno}>")
                        sc = _state_from_ctor(root_call)
                        if sc is not None:
                            grec.state_class_name = sc
                    if grec is not None:
                        _process_chain(cur, grec, scope_key)
                        continue
            for child in ast.iter_child_nodes(cur):
                stack.append(child)

    def _handle_graph_method(node: ast.Call, grec: _GraphBuilderRec, scope_key: str) -> None:
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}

        if method == "add_node":
            has_retry = ("retry" in kw_map) or ("retry_policy" in kw_map)
            # LangGraph signatures:
            #   add_node(action)
            #   add_node(node, action)
            #   add_node(node="...", action=fn)
            if len(node.args) == 0 and ("node" in kw_map or "action" in kw_map):
                n_arg = kw_map.get("node")
                a_arg = kw_map.get("action")
                if n_arg is None and isinstance(a_arg, ast.Name):
                    grec.nodes[a_arg.id] = (a_arg.id, has_retry, node.lineno)
                elif n_arg is not None and a_arg is not None:
                    nname = _const_node_name(n_arg)
                    if nname is not None and isinstance(a_arg, ast.Name):
                        grec.nodes[nname] = (a_arg.id, has_retry, node.lineno)
                    else:
                        grec.dynamic_warnings.append(
                            f"Line {node.lineno}: dynamic keyword add_node(...)"
                        )
                else:
                    grec.dynamic_warnings.append(f"Line {node.lineno}: unresolved add_node(...)")
            elif len(node.args) == 1 and "action" in kw_map:
                nname = _const_node_name(node.args[0])
                a_arg = kw_map["action"]
                if nname is not None and isinstance(a_arg, ast.Name):
                    grec.nodes[nname] = (a_arg.id, has_retry, node.lineno)
                else:
                    grec.dynamic_warnings.append(f"Line {node.lineno}: dynamic add_node(...)")
            elif len(node.args) == 1:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Name):
                    grec.nodes[arg0.id] = (arg0.id, has_retry, node.lineno)
                else:
                    grec.dynamic_warnings.append(
                        f"Line {node.lineno}: dynamic add_node({_unparse_safe(arg0)})"
                    )
            elif len(node.args) >= 2:
                nname = _const_node_name(node.args[0])
                fn_arg = node.args[1]
                if nname is not None and isinstance(fn_arg, ast.Name):
                    grec.nodes[nname] = (fn_arg.id, has_retry, node.lineno)
                elif nname is not None:
                    grec.dynamic_warnings.append(
                        f"Line {node.lineno}: non-function node binding for {nname!r}"
                    )
                else:
                    grec.dynamic_warnings.append(
                        f"Line {node.lineno}: dynamic node name {_unparse_safe(node.args[0])}"
                    )

        elif method == "add_edge":
            s_arg = node.args[0] if len(node.args) >= 1 else kw_map.get("start_key")
            e_arg = node.args[1] if len(node.args) >= 2 else kw_map.get("end_key")
            src = _const_node_name(s_arg) if s_arg is not None else None
            dst = _const_node_name(e_arg) if e_arg is not None else None
            if src is not None and dst is not None:
                grec.edges.append(EdgeIR(source=src, target=dst, conditional=False))
            else:
                grec.dynamic_warnings.append(f"Line {node.lineno}: dynamic add_edge(...)")

        elif method == "add_conditional_edges":
            s_arg = node.args[0] if len(node.args) >= 1 else kw_map.get("source")
            p_arg = node.args[1] if len(node.args) >= 2 else kw_map.get("path")
            m_arg = node.args[2] if len(node.args) >= 3 else kw_map.get("path_map")
            src = _const_node_name(s_arg) if s_arg is not None else None
            if src is None:
                grec.dynamic_warnings.append(f"Line {node.lineno}: dynamic conditional edge source")
                return
            added_any = False
            if isinstance(m_arg, ast.Dict):
                for val in m_arg.values:
                    dst = _const_node_name(val)
                    if dst is not None:
                        grec.edges.append(EdgeIR(source=src, target=dst, conditional=True))
                        added_any = True
                    else:
                        grec.dynamic_warnings.append(
                            f"Line {node.lineno}: dynamic conditional target {_unparse_safe(val)}"
                        )
            elif isinstance(m_arg, (ast.List, ast.Tuple)):
                for val in m_arg.elts:
                    dst = _const_node_name(val)
                    if dst is not None:
                        grec.edges.append(EdgeIR(source=src, target=dst, conditional=True))
                        added_any = True
            elif m_arg is not None:
                grec.dynamic_warnings.append(
                    f"Line {node.lineno}: unresolved conditional path_map `{_unparse_safe(m_arg)}`"
                )
            elif isinstance(p_arg, ast.Name):
                rfn = scoped_funcs.get(scope_key, {}).get(p_arg.id) or top_funcs.get(p_arg.id)
                if rfn is not None:
                    for dst in _extract_router_literal_strings(rfn.returns, import_map):
                        grec.edges.append(EdgeIR(source=src, target=dst, conditional=True))
                        added_any = True
                if not added_any:
                    grec.dynamic_warnings.append(
                        f"Line {node.lineno}: conditional router `{p_arg.id}` has no static path_map or Literal return"
                    )

    _walk_scope(tree.body, "<module>")

    # P0-04: Detect multiple distinct StateGraphs with colliding or ambiguous registrations!
    active_graphs = [g for g in graphs.values() if g.nodes or g.edges or g.state_class_name]
    if len(active_graphs) > 1:
        dynamic_warnings.append(
            f"Multiple StateGraph instances detected ({', '.join(g.var_name for g in active_graphs)}); "
            "cannot disambiguate active deployment graph statically."
        )

    merged_nodes: dict[str, tuple[str, bool, ast.FunctionDef | ast.AsyncFunctionDef | None]] = {}
    merged_edges: list[EdgeIR] = []
    chosen_state: str | None = None

    for g in active_graphs:
        if chosen_state is None and g.state_class_name is not None:
            chosen_state = g.state_class_name
        dynamic_warnings.extend(g.dynamic_warnings)
        merged_edges.extend(g.edges)
        for nname, (fname, has_retry, _lineno) in g.nodes.items():
            # Resolve function strictly preferring module scope, then unique nested factory def (P0-03!)
            fn_ast: ast.FunctionDef | ast.AsyncFunctionDef | None = top_funcs.get(fname)
            if fn_ast is None:
                matches = [
                    sc_map[fname]
                    for sc_name, sc_map in scoped_funcs.items()
                    if sc_name != "<module>" and fname in sc_map
                ]
                if len(matches) == 1:
                    fn_ast = matches[0]
                elif len(matches) > 1:
                    dynamic_warnings.append(
                        f"Ambiguous nested function `{fname}` for node `{nname}`"
                    )
            if nname in merged_nodes:
                dynamic_warnings.append(
                    f"Node `{nname}` registered multiple times across StateGraph instances"
                )
            merged_nodes[nname] = (fname, has_retry, fn_ast)

    # Only fall back to single state class when NO explicit StateGraph(Other) failed resolution
    user_state_names = [c for c in state_classes if c != "MessagesState"]
    if (chosen_state is None and len(user_state_names) == 1 and not active_graphs) or (
        chosen_state is None
        and len(user_state_names) == 1
        and not any("could not be resolved" in w for w in dynamic_warnings)
    ):
        chosen_state = user_state_names[0]

    return chosen_state, merged_nodes, merged_edges, dynamic_warnings


def compile_workflow_source(source: str | bytes, *, source_path: str = "<memory>") -> WorkflowIR:
    """Compile Python workflow source bytes into a static `WorkflowIR` without executing code."""
    try:
        text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else source
        tree = ast.parse(source, filename=source_path)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return WorkflowIR(
            source_path=source_path,
            parse_errors=[f"{source_path}: {type(exc).__name__}: {exc}"],
        )

    import_map = build_import_map(tree)
    state_classes, is_pydantic_map = _extract_state_classes(tree, import_map)

    # P0-03: Collect top-level functions and per-enclosing-scope nested functions separately!
    top_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    scoped_funcs: dict[str, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {"<module>": {}}
    task_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    shadowed_builtins: set[str] = {k for k in import_map if k in SAFE_PURE_BUILTINS}

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_funcs[stmt.name] = stmt
            scoped_funcs["<module>"][stmt.name] = stmt
            if stmt.name in SAFE_PURE_BUILTINS:
                shadowed_builtins.add(stmt.name)
            if any(_is_task_decorator(d, import_map) for d in stmt.decorator_list):
                task_defs[stmt.name] = stmt
            # Collect direct nested functions inside factory functions (ignoring classes)
            nested_map: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
            for sub in stmt.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nested_map[sub.name] = sub
                    if any(_is_task_decorator(d, import_map) for d in sub.decorator_list):
                        task_defs[sub.name] = sub
            if nested_map:
                scoped_funcs[stmt.name] = nested_map

    # Compile TaskIR bodies so we know whether any @task contains interrupt() (P0-16)
    task_names = set(task_defs.keys())
    tasks_ir: dict[str, TaskIR] = {}
    for tname, tfunc in sorted(task_defs.items()):
        t_probe = _NodeBodyAnalyzer(
            tfunc,
            import_map=import_map,
            task_names=task_names,
            task_map={},
            local_helpers=top_funcs,
            shadowed_builtins=shadowed_builtins,
        )
        t_probe.visit(tfunc)
        tsrc = ast.get_source_segment(text, tfunc) or _unparse_safe(tfunc)
        tasks_ir[tname] = TaskIR(
            name=tname,
            line=tfunc.lineno,
            contains_interrupt=bool(t_probe.interrupts),
            source_code=tsrc,
        )

    state_class_name, node_bindings, edges, dynamic_warnings = _extract_graph_topology(
        tree, top_funcs, scoped_funcs, state_classes, import_map
    )
    state_fields = state_classes.get(state_class_name, {}) if state_class_name else {}
    is_pyd = is_pydantic_map.get(state_class_name, False) if state_class_name else False

    # Graphless fallback ONLY when NO StateGraph constructor/calls appeared in the module (P1-04)
    has_any_graph_call = any(
        isinstance(n, ast.Call)
        and (
            resolve_symbol(n.func, import_map).split(".")[-1] == "StateGraph"
            or (
                isinstance(n.func, ast.Attribute)
                and n.func.attr in ("add_node", "add_edge", "add_conditional_edges")
            )
        )
        for n in ast.walk(tree)
    )
    if not node_bindings and not has_any_graph_call:
        for fname, fdef in top_funcs.items():
            if fname in task_names:
                continue
            probe = _NodeBodyAnalyzer(
                fdef,
                import_map=import_map,
                task_names=task_names,
                task_map=tasks_ir,
                local_helpers=top_funcs,
                shadowed_builtins=shadowed_builtins,
            )
            probe.visit(fdef)
            if probe.interrupts or probe.task_calls:
                node_bindings[fname] = (fname, False, fdef)

    # Pre-analyze local helper functions for transitive `may_sync` / `is_opaque` propagation (P0-02!)
    helper_may_sync: dict[str, bool] = {}
    helper_callees: dict[str, set[str]] = {}
    for hname, hfunc in top_funcs.items():
        if hname in task_names:
            continue
        ha = _NodeBodyAnalyzer(
            hfunc,
            import_map=import_map,
            task_names=task_names,
            task_map=tasks_ir,
            local_helpers=top_funcs,
            shadowed_builtins=shadowed_builtins,
        )
        ha.visit(hfunc)
        helper_may_sync[hname] = bool(ha.interrupts or ha.task_calls)
        helper_callees[hname] = ha.called_helpers

    # Fixed-point transitive closure for `may_sync` across local helpers
    changed = True
    while changed:
        changed = False
        for hname, callees in helper_callees.items():
            if not helper_may_sync.get(hname, False) and any(
                helper_may_sync.get(c, False) for c in callees
            ):
                helper_may_sync[hname] = True
                changed = True

    nodes: dict[str, NodeIR] = {}
    for node_name, (func_name, has_retry, func_ast) in sorted(node_bindings.items()):
        if func_ast is None:
            dynamic_warnings.append(
                f"Node {node_name!r} references external/unresolvable function {func_name!r}"
            )
            nodes[node_name] = NodeIR(
                node_name=node_name,
                function_name=func_name,
                has_retry_policy=has_retry,
                opaque_pre_interrupt=[
                    OpaqueConstructIR(
                        line=1,
                        column=0,
                        kind="unresolved_node_function",
                        detail=f"Function {func_name!r} not defined in module",
                    )
                ],
            )
            continue

        analyzer = _NodeBodyAnalyzer(
            func_ast,
            import_map=import_map,
            task_names=task_names,
            task_map=tasks_ir,
            local_helpers=top_funcs,
            shadowed_builtins=shadowed_builtins,
        )
        analyzer.visit(func_ast)

        opaque_sync = analyzer.opaque_affecting_sync()
        all_unresolved = [oc for _, _, oc in analyzer.all_opaque]

        # P0-02: If a node calls a local helper that transitively calls interrupt()/@task,
        # record it explicitly in opaque_pre_interrupt so it NEVER falsely returns SAFE!
        for callee in sorted(analyzer.called_helpers):
            if helper_may_sync.get(callee, False):
                opaque_sync.append(
                    OpaqueConstructIR(
                        line=func_ast.lineno,
                        column=func_ast.col_offset,
                        kind="helper_contains_sync",
                        detail=f"Local helper `{callee}()` invokes interrupt() or @task",
                    )
                )

        dynamic_warnings.extend(analyzer.dynamic_routes)
        src_seg = ast.get_source_segment(text, func_ast) or _unparse_safe(func_ast)
        nodes[node_name] = NodeIR(
            node_name=node_name,
            function_name=func_name,
            line=func_ast.lineno,
            state_param=analyzer.state_param,
            interrupts=analyzer.interrupts,
            task_calls=analyzer.task_calls,
            opaque_pre_interrupt=opaque_sync,
            unresolved_calls=all_unresolved,
            command_goto_targets=sorted(analyzer.command_gotos),
            send_targets=sorted(analyzer.send_targets),
            dynamic_routes=analyzer.dynamic_routes,
            writes_channels=sorted(analyzer.writes_channels),
            reads_channels=sorted(analyzer.hard_reads | analyzer.soft_reads),
            hard_reads_channels=sorted(analyzer.hard_reads),
            soft_reads_channels=sorted(analyzer.soft_reads),
            interrupt_aliases=sorted(analyzer.interrupt_aliases),
            source_code=src_seg,
            has_retry_policy=has_retry,
        )

    return WorkflowIR(
        source_path=source_path,
        state_class_name=state_class_name,
        is_pydantic_state=is_pyd,
        state_fields=state_fields,
        task_functions=sorted(task_names),
        tasks=tasks_ir,
        nodes=nodes,
        edges=edges,
        parse_errors=[],
        dynamic_graph_warnings=dynamic_warnings,
    )


def compile_workflow_file(path: Path) -> WorkflowIR:
    """Read raw UTF-8 bytes from `path` and compile to `WorkflowIR` without executing code."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return WorkflowIR(
            source_path=str(path),
            parse_errors=[f"{path}: OSError: {exc}"],
        )
    return compile_workflow_source(raw, source_path=str(path))
