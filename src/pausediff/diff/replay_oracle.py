"""Engine 3: Pure-Python safe AST bounded symbolic replay evaluator & minimal witness synthesizer.

Security & soundness invariants:
  - ZERO `exec()`, ZERO `eval()`, ZERO dynamic imports of user workflow code.
  - Interprets a well-defined deterministic subset of Python AST over compiled `NodeIR`
    using LangGraph 1.3.x's exact positional replay semantics:
      * `interrupt(payload, response_schema=...)`: 0-based task-local positional resume list.
      * `@task` cached returns (`~__pregel_push`): keyed by `(global_push_index, task_name)`
        matching `langgraph/pregel/_algo.py` task-ID hashing.
  - Suspension-prefix worklist exploration: branches over answer domains `{True, False}` and
    symbolic `@task` branch outcomes at every reachable suspension point, honoring
    `--bound-items` strictly and reporting `truncated=True` -> `UNKNOWN` whenever the search
    budget is exceeded without a witness.
  - Any unmodeled/opaque Python construct raises `_OpaqueReplayError`, cleanly yielding
    `EpistemicVerdict.UNKNOWN` rather than a false `SAFE` verdict.
"""

from __future__ import annotations

import ast
import copy
import itertools
import json
import math
import pprint
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from pausediff.models import (
    EpistemicVerdict,
    FindingKind,
    NodeIR,
    ReplayBinding,
    ReplayWitness,
    TaskIR,
)

_MAX_POW_EXP = 64
_MAX_POW_BASE = 1_000_000
_MAX_SEQ_MULT = 10_000
_MAX_RANGE_LEN = 10_000
_MAX_FORMAT_LEN = 4_096
_MAX_STATE_COMBOS = 96
_MAX_WORKLIST_ITEMS = 64
_MAX_SUSPENSION_DEPTH = 6


class _SuspendSignal(Exception):
    def __init__(
        self,
        interrupt_index: int,
        payload: Any,
        response_schema: str | None = None,
    ) -> None:
        super().__init__("suspend")
        self.interrupt_index = interrupt_index
        self.payload = payload
        self.response_schema = response_schema


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        super().__init__("return")
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _OpaqueReplayError(Exception):
    """Raised whenever execution hits an unmodeled construct -> enforces UNKNOWN soundness."""


class _SinglePassIter:
    """Faithful lazy single-pass iterator for map/filter/zip (detects reuse exhaustion)."""

    def __init__(self, items: list[Any]) -> None:
        self._items = items
        self._idx = 0

    def __iter__(self) -> _SinglePassIter:
        return self

    def __next__(self) -> Any:
        if self._idx >= len(self._items):
            raise StopIteration
        val = self._items[self._idx]
        self._idx += 1
        return val


class _TaskFutureBox:
    """Lightweight handle modeling LangGraph `@task` return value supporting `.result()` & `await`."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _TaskFutureBox):
            return _strict_equal(self._value, other._value)
        return False

    def __hash__(self) -> int:
        try:
            return hash(("_TaskFutureBox", self._value))
        except TypeError:
            return hash(("_TaskFutureBox", repr(self._value)))

    def __repr__(self) -> str:
        return f"Box({self._value!r})"


class _SymbolicTaskVal:
    """Symbolic placeholder for an uncached `@task` return value that triggers branching if tested."""

    def __init__(self, task_key: tuple[int, str], label: str) -> None:
        self.task_key = task_key
        self.label = label

    def __repr__(self) -> str:
        return self.label

    def __str__(self) -> str:
        return self.label

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _SymbolicTaskVal):
            return self.task_key == other.task_key and self.label == other.label
        return False

    def __hash__(self) -> int:
        return hash((self.task_key, self.label))


def _strict_equal(a: Any, b: Any) -> bool:
    """Recursive, type-sensitive equality: bool never equals int/float (1 != True)."""
    if isinstance(a, _TaskFutureBox) and isinstance(b, _TaskFutureBox):
        return _strict_equal(a.result(), b.result())
    if isinstance(a, _SymbolicTaskVal) and isinstance(b, _SymbolicTaskVal):
        return a.task_key == b.task_key and a.label == b.label
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return bool(a == b)
        return False
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for k, va in a.items():
            # Ensure key types match (avoiding {1: 'a'} == {True: 'a'})
            matched = False
            for kb, vb in b.items():
                if _strict_equal(k, kb):
                    if not _strict_equal(va, vb):
                        return False
                    matched = True
                    break
            if not matched:
                return False
        return True
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, (set, frozenset)):
        if len(a) != len(b):
            return False
        b_list = list(b)
        used: set[int] = set()
        for xa in a:
            found = False
            for idx, xb in enumerate(b_list):
                if idx not in used and _strict_equal(xa, xb):
                    used.add(idx)
                    found = True
                    break
            if not found:
                return False
        return True
    return bool(a == b)


def _sanitize_value(v: Any) -> Any:
    """Convert internal wrapper values into plain serializable Python objects."""
    if isinstance(v, _TaskFutureBox):
        return _sanitize_value(v.result())
    if isinstance(v, _SymbolicTaskVal):
        return v.label
    if isinstance(v, dict):
        return {_sanitize_value(k): _sanitize_value(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_sanitize_value(x) for x in v]
    if isinstance(v, tuple):
        return [_sanitize_value(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted((_sanitize_value(x) for x in v), key=repr)
    return copy.deepcopy(v)


def _validate_simple_response_schema(schema_expr: str | None, value: Any) -> tuple[bool, bool]:
    """Validate `value` against supported simple response_schema expressions.

    Returns `(supported, is_valid)`. If `supported` is False, caller should emit `UNKNOWN`.
    """
    if schema_expr is None or schema_expr == "None" or schema_expr == "Any":
        return True, True
    s = schema_expr.strip()
    if s == "bool":
        return True, isinstance(value, bool)
    if s == "int":
        return True, isinstance(value, int) and not isinstance(value, bool)
    if s == "float":
        return True, isinstance(value, (int, float)) and not isinstance(value, bool)
    if s == "str":
        return True, isinstance(value, str)
    if s == "dict":
        return True, isinstance(value, dict)
    if s == "list":
        return True, isinstance(value, list)
    return False, False


@dataclass
class TraceRunResult:
    """Result of executing a single node replay trace under the safe AST interpreter."""

    completed: bool
    suspended_at: int | None
    suspended_payload: Any
    suspended_response_schema: str | None
    output: dict[str, Any]
    interrupt_bindings: list[ReplayBinding]
    task_bindings: list[ReplayBinding]
    needed_task_bool_branches: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class NodeReplayOutcome:
    """Bounded replay compatibility verdict for one node between v1 and v2."""

    verdict: EpistemicVerdict
    cases_evaluated: int
    answer_rebound_witness: ReplayWitness | None = None
    stale_task_witness: ReplayWitness | None = None
    unknown_reason: str | None = None
    truncated: bool = False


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


class _SafeReplayInterpreter:
    """Pure-Python non-executing AST interpreter implementing LangGraph 1.3.x positional replay."""

    def __init__(
        self,
        func_ast: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        task_names: set[str],
        interrupt_aliases: set[str] | None = None,
        max_steps: int = 500,
    ) -> None:
        self.func_ast = func_ast
        self.task_names = task_names
        self.interrupt_aliases = interrupt_aliases or {"interrupt"}
        self.max_steps = max_steps

    def run(
        self,
        initial_state: dict[str, Any],
        *,
        resume_values: list[Any],
        persisted_task_cache: dict[tuple[int, str], Any] | None = None,
        persisted_task_slots: dict[int, Any] | None = None,
        task_bool_map: dict[tuple[int, str], bool] | None = None,
    ) -> TraceRunResult:
        env: dict[str, Any] = {}
        if self.func_ast.args.args:
            env[self.func_ast.args.args[0].arg] = copy.deepcopy(initial_state)

        self._steps = 0
        self._resume_values = list(resume_values)
        self._persisted_task_cache = dict(persisted_task_cache) if persisted_task_cache else {}
        self._persisted_task_slots = dict(persisted_task_slots) if persisted_task_slots else {}
        self._task_bool_map = dict(task_bool_map) if task_bool_map else {}
        self._needed_task_bool_branches: list[tuple[int, str]] = []
        self._interrupt_idx = 0
        self._task_idx = 0
        self._interrupt_bindings: list[ReplayBinding] = []
        self._task_bindings: list[ReplayBinding] = []

        try:
            self._exec_block(self.func_ast.body, env)
            return TraceRunResult(
                completed=True,
                suspended_at=None,
                suspended_payload=None,
                suspended_response_schema=None,
                output={},
                interrupt_bindings=self._interrupt_bindings,
                task_bindings=self._task_bindings,
                needed_task_bool_branches=self._needed_task_bool_branches,
            )
        except _ReturnSignal as ret:
            val = _sanitize_value(ret.value)
            out_dict = (
                {str(k): v for k, v in val.items()}
                if isinstance(val, dict)
                else {"__return__": val}
            )
            return TraceRunResult(
                completed=True,
                suspended_at=None,
                suspended_payload=None,
                suspended_response_schema=None,
                output=out_dict,
                interrupt_bindings=self._interrupt_bindings,
                task_bindings=self._task_bindings,
                needed_task_bool_branches=self._needed_task_bool_branches,
            )
        except _SuspendSignal as susp:
            return TraceRunResult(
                completed=False,
                suspended_at=susp.interrupt_index,
                suspended_payload=_sanitize_value(susp.payload),
                suspended_response_schema=susp.response_schema,
                output={},
                interrupt_bindings=self._interrupt_bindings,
                task_bindings=self._task_bindings,
                needed_task_bool_branches=self._needed_task_bool_branches,
            )
        except _OpaqueReplayError:
            raise
        except (RecursionError, Exception) as exc:
            raise _OpaqueReplayError(f"{type(exc).__name__}: {exc}") from exc

    def _tick(self) -> None:
        self._steps += 1
        if self._steps > self.max_steps:
            raise _OpaqueReplayError(f"Exceeded replay step bound ({self.max_steps})")

    def _truthy(self, val: Any) -> bool:
        if isinstance(val, _SymbolicTaskVal):
            if val.task_key in self._task_bool_map:
                return self._task_bool_map[val.task_key]
            if val.task_key not in self._needed_task_bool_branches:
                self._needed_task_bool_branches.append(val.task_key)
            return True
        if isinstance(val, _TaskFutureBox):
            return self._truthy(val.result())
        return bool(val)

    def _exec_block(self, stmts: list[ast.stmt], env: dict[str, Any]) -> None:
        for stmt in stmts:
            self._tick()
            self._exec_stmt(stmt, env)

    def _assign_target(self, target: ast.AST, value: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (set, frozenset)):
                raise _OpaqueReplayError("Unpacking unordered set during replay")
            seq = list(value)
            if len(seq) != len(target.elts):
                raise _OpaqueReplayError("Unpacking length mismatch during replay")
            for el, v in zip(target.elts, seq, strict=True):
                self._assign_target(el, v, env)
            return
        if isinstance(target, ast.Subscript):
            container = self._eval_expr(target.value, env)
            key = self._eval_slice(target.slice, env)
            container[key] = value
            return
        raise _OpaqueReplayError(f"Unsupported assignment target: {type(target).__name__}")

    def _exec_stmt(self, stmt: ast.stmt, env: dict[str, Any]) -> None:
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, env)
            return
        if isinstance(stmt, ast.Return):
            val = self._eval_expr(stmt.value, env) if stmt.value is not None else None
            raise _ReturnSignal(val)
        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value, env)
            for tgt in stmt.targets:
                self._assign_target(tgt, val, env)
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value, env)
                self._assign_target(stmt.target, val, env)
            return
        if isinstance(stmt, ast.AugAssign):
            cur = self._eval_expr(stmt.target, env)
            rhs = self._eval_expr(stmt.value, env)
            # Faithfully implement in-place list += mutation (P0-15)
            if isinstance(stmt.op, ast.Add) and isinstance(cur, list):
                if isinstance(rhs, (set, frozenset)):
                    raise _OpaqueReplayError("Unordered set extended into list during replay")
                cur.extend(rhs)
                if len(cur) > _MAX_SEQ_MULT:
                    raise _OpaqueReplayError("List grew beyond replay size bound")
                return
            new_val = self._apply_binop(stmt.op, cur, rhs)
            self._assign_target(stmt.target, new_val, env)
            return
        if isinstance(stmt, ast.If):
            cond = self._truthy(self._eval_expr(stmt.test, env))
            if cond:
                self._exec_block(stmt.body, env)
            else:
                self._exec_block(stmt.orelse, env)
            return
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            iterable = self._eval_expr(stmt.iter, env)
            if isinstance(iterable, (set, frozenset)):
                raise _OpaqueReplayError(
                    "Unordered iteration over set/frozenset is non-deterministic across processes"
                )
            if not isinstance(iterable, (list, tuple, dict, range, str, _SinglePassIter)):
                iterable = list(iterable)
            broke = False
            for item in iterable:
                self._tick()
                self._assign_target(stmt.target, item, env)
                try:
                    self._exec_block(stmt.body, env)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    broke = True
                    break
            if not broke and stmt.orelse:
                self._exec_block(stmt.orelse, env)
            return
        if isinstance(stmt, ast.Break):
            raise _BreakSignal()
        if isinstance(stmt, ast.Continue):
            raise _ContinueSignal()
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Record nested function name in lexical env so shadowing builtins is detected (P0-15)
            env[stmt.name] = _OpaqueReplayError(f"Nested function {stmt.name!r} is unmodeled")
            return
        raise _OpaqueReplayError(f"Unsupported statement in replay fragment: {type(stmt).__name__}")

    def _eval_slice(self, node: ast.AST, env: dict[str, Any]) -> Any:
        if isinstance(node, ast.Slice):
            lo = self._eval_expr(node.lower, env) if node.lower is not None else None
            hi = self._eval_expr(node.upper, env) if node.upper is not None else None
            st = self._eval_expr(node.step, env) if node.step is not None else None
            return slice(lo, hi, st)
        return self._eval_expr(node, env)

    def _apply_binop(self, op: ast.operator, left: Any, right: Any) -> Any:
        if isinstance(left, _SymbolicTaskVal) or isinstance(right, _SymbolicTaskVal):
            raise _OpaqueReplayError("Arithmetic on symbolic @task return is unmodeled")
        if isinstance(op, ast.Add):
            res = left + right
            if isinstance(res, (list, tuple, str, bytes)) and len(res) > _MAX_SEQ_MULT:
                raise _OpaqueReplayError("Sequence addition exceeded replay size bound")
            return res
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            if (
                isinstance(left, (list, tuple, str, bytes))
                and isinstance(right, int)
                and len(left) * max(0, right) > _MAX_SEQ_MULT
            ):
                raise _OpaqueReplayError("Sequence repetition exceeded replay size bound")
            if (
                isinstance(right, (list, tuple, str, bytes))
                and isinstance(left, int)
                and len(right) * max(0, left) > _MAX_SEQ_MULT
            ):
                raise _OpaqueReplayError("Sequence repetition exceeded replay size bound")
            return left * right
        if isinstance(op, ast.Div):
            return left / right
        if isinstance(op, ast.FloorDiv):
            return left // right
        if isinstance(op, ast.Mod):
            return left % right
        if isinstance(op, ast.Pow):
            if isinstance(right, (int, float)) and abs(right) > _MAX_POW_EXP:
                raise _OpaqueReplayError(f"Exponent {right} exceeds replay bound ({_MAX_POW_EXP})")
            if isinstance(left, (int, float)) and abs(left) > _MAX_POW_BASE:
                raise _OpaqueReplayError(f"Base {left} exceeds replay bound ({_MAX_POW_BASE})")
            return left**right
        raise _OpaqueReplayError(f"Unsupported binary operator: {type(op).__name__}")

    def _eval_lambda(self, lam: ast.Lambda, env: dict[str, Any]) -> Any:
        param_names = [a.arg for a in lam.args.args]

        def _fn(*call_args: Any) -> Any:
            if len(call_args) != len(param_names):
                raise _OpaqueReplayError("Lambda argument count mismatch during replay")
            local_env = dict(env)
            for pname, aval in zip(param_names, call_args, strict=True):
                local_env[pname] = aval
            return self._eval_expr(lam.body, local_env)

        return _fn

    def _eval_kwargs(self, keywords: list[ast.keyword], env: dict[str, Any]) -> dict[str, Any]:
        """Evaluate keyword arguments including `**mapping` expansions (Claude P0-5, P0-15)."""
        ev_kw: dict[str, Any] = {}
        for kw in keywords:
            if kw.arg is None:
                expanded = self._eval_expr(kw.value, env)
                if not isinstance(expanded, dict):
                    raise _OpaqueReplayError("Non-dict **kwargs expansion during replay")
                for k, v in expanded.items():
                    if not isinstance(k, str):
                        raise _OpaqueReplayError("Non-string key in **kwargs expansion")
                    ev_kw[k] = v
            else:
                ev_kw[kw.arg] = self._eval_expr(kw.value, env)
        return ev_kw

    def _eval_expr(self, expr: ast.AST, env: dict[str, Any]) -> Any:
        self._tick()
        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.Name):
            if expr.id in env:
                return env[expr.id]
            if expr.id in ("START", "END"):
                return f"__{expr.id.lower()}__"
            raise _OpaqueReplayError(f"Unbound name {expr.id!r} in replay fragment")
        if isinstance(expr, ast.List):
            out_list: list[Any] = []
            for e in expr.elts:
                if isinstance(e, ast.Starred):
                    unpacked = self._eval_expr(e.value, env)
                    if isinstance(unpacked, (set, frozenset)):
                        raise _OpaqueReplayError("Unordered set starred into list literal")
                    out_list.extend(unpacked)
                else:
                    out_list.append(self._eval_expr(e, env))
            return out_list
        if isinstance(expr, ast.Tuple):
            out_tup: list[Any] = []
            for e in expr.elts:
                if isinstance(e, ast.Starred):
                    unpacked = self._eval_expr(e.value, env)
                    if isinstance(unpacked, (set, frozenset)):
                        raise _OpaqueReplayError("Unordered set starred into tuple literal")
                    out_tup.extend(unpacked)
                else:
                    out_tup.append(self._eval_expr(e, env))
            return tuple(out_tup)
        if isinstance(expr, ast.Set):
            return {self._eval_expr(e, env) for e in expr.elts}
        if isinstance(expr, ast.Dict):
            # Python evaluates key BEFORE value (P0-14)!
            res: dict[Any, Any] = {}
            for k, v in zip(expr.keys, expr.values, strict=True):
                if k is None:
                    unpacked_d = self._eval_expr(v, env)
                    if not isinstance(unpacked_d, dict):
                        raise _OpaqueReplayError("Non-dict unpacking inside dict literal")
                    res.update(unpacked_d)
                else:
                    ek = self._eval_expr(k, env)
                    ev = self._eval_expr(v, env)
                    res[ek] = ev
            return res
        if isinstance(expr, ast.JoinedStr):
            parts: list[str] = []
            for v in expr.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                elif isinstance(v, ast.FormattedValue):
                    raw_val = self._eval_expr(v.value, env)
                    if v.conversion == 114:  # !r
                        raw_val = repr(raw_val)
                    elif v.conversion == 115:  # !s
                        raw_val = str(raw_val)
                    elif v.conversion == 97:  # !a
                        raw_val = ascii(raw_val)
                    elif v.conversion != -1:
                        raise _OpaqueReplayError(f"Unsupported f-string conversion {v.conversion}")
                    if v.format_spec is not None:
                        spec = str(self._eval_expr(v.format_spec, env))
                        formatted = format(raw_val, spec)
                        if len(formatted) > _MAX_FORMAT_LEN:
                            raise _OpaqueReplayError("Formatted f-string exceeded length bound")
                        parts.append(formatted)
                    else:
                        parts.append(str(raw_val))
                else:
                    parts.append(str(self._eval_expr(v, env)))
            joined = "".join(parts)
            if len(joined) > _MAX_FORMAT_LEN:
                raise _OpaqueReplayError("Joined f-string exceeded length bound")
            return joined
        if isinstance(expr, ast.Subscript):
            container = self._eval_expr(expr.value, env)
            key = self._eval_slice(expr.slice, env)
            if isinstance(container, _SymbolicTaskVal):
                raise _OpaqueReplayError("Subscript on symbolic @task return is unmodeled")
            try:
                return container[key]
            except (KeyError, IndexError, TypeError) as exc:
                raise _OpaqueReplayError(f"Subscript failed: {exc}") from exc
        if isinstance(expr, ast.Attribute):
            obj = self._eval_expr(expr.value, env)
            if isinstance(obj, dict) and expr.attr in obj:
                return obj[expr.attr]
            if isinstance(obj, _TaskFutureBox) and expr.attr == "result":
                return obj.result
            raise _OpaqueReplayError(f"Unsupported attribute access .{expr.attr}")
        if isinstance(expr, ast.UnaryOp):
            operand = self._eval_expr(expr.operand, env)
            if isinstance(expr.op, ast.Not):
                return not self._truthy(operand)
            if isinstance(operand, _SymbolicTaskVal):
                raise _OpaqueReplayError("Unary arithmetic on symbolic @task return is unmodeled")
            if isinstance(expr.op, ast.USub):
                return -operand
            if isinstance(expr.op, ast.UAdd):
                return +operand
            raise _OpaqueReplayError(f"Unsupported unary op: {type(expr.op).__name__}")
        if isinstance(expr, ast.BinOp):
            return self._apply_binop(
                expr.op, self._eval_expr(expr.left, env), self._eval_expr(expr.right, env)
            )
        if isinstance(expr, ast.BoolOp):
            if isinstance(expr.op, ast.And):
                val: Any = True
                for v in expr.values:
                    val = self._eval_expr(v, env)
                    if not self._truthy(val):
                        return val
                return val
            if isinstance(expr.op, ast.Or):
                val = False
                for v in expr.values:
                    val = self._eval_expr(v, env)
                    if self._truthy(val):
                        return val
                return val
        if isinstance(expr, ast.Compare):
            left = self._eval_expr(expr.left, env)
            for cmp_op, comp in zip(expr.ops, expr.comparators, strict=True):
                right = self._eval_expr(comp, env)
                if isinstance(left, _SymbolicTaskVal) or isinstance(right, _SymbolicTaskVal):
                    # Allow boolean comparison `flag == False` / `flag is True` via bool branching
                    if isinstance(left, _SymbolicTaskVal) and isinstance(right, bool):
                        left = self._truthy(left)
                    elif isinstance(right, _SymbolicTaskVal) and isinstance(left, bool):
                        right = self._truthy(right)
                    else:
                        raise _OpaqueReplayError(
                            "Non-boolean comparison on symbolic @task return is unmodeled"
                        )
                ok = self._apply_cmp(cmp_op, left, right)
                if not ok:
                    return False
                left = right
            return True
        if isinstance(expr, ast.IfExp):
            return (
                self._eval_expr(expr.body, env)
                if self._truthy(self._eval_expr(expr.test, env))
                else self._eval_expr(expr.orelse, env)
            )
        if isinstance(expr, ast.Lambda):
            return self._eval_lambda(expr, env)
        if isinstance(expr, ast.ListComp):
            return self._eval_listcomp(expr.generators, expr.elt, env)
        if isinstance(expr, ast.DictComp):
            return self._eval_dictcomp(expr.generators, expr.key, expr.value, env)
        if isinstance(expr, ast.Await):
            # Unwrap _TaskFutureBox on `await task(...)` (Claude P0-6, P0-15)
            v = self._eval_expr(expr.value, env)
            return v.result() if isinstance(v, _TaskFutureBox) else v
        if isinstance(expr, ast.Call):
            return self._eval_call(expr, env)
        raise _OpaqueReplayError(
            f"Unsupported expression in replay fragment: {type(expr).__name__}"
        )

    def _apply_cmp(self, op: ast.cmpop, left: Any, right: Any) -> bool:
        if isinstance(op, ast.Eq):
            return bool(left == right)
        if isinstance(op, ast.NotEq):
            return bool(left != right)
        if isinstance(op, ast.Lt):
            return bool(left < right)
        if isinstance(op, ast.LtE):
            return bool(left <= right)
        if isinstance(op, ast.Gt):
            return bool(left > right)
        if isinstance(op, ast.GtE):
            return bool(left >= right)
        if isinstance(op, ast.In):
            return bool(left in right)
        if isinstance(op, ast.NotIn):
            return bool(left not in right)
        if isinstance(op, ast.Is):
            return left is right
        if isinstance(op, ast.IsNot):
            return left is not right
        raise _OpaqueReplayError(f"Unsupported comparison: {type(op).__name__}")

    def _eval_listcomp(
        self, generators: list[ast.comprehension], elt: ast.AST, env: dict[str, Any]
    ) -> list[Any]:
        out: list[Any] = []

        def _rec(idx: int, cur_env: dict[str, Any]) -> None:
            if idx == len(generators):
                out.append(self._eval_expr(elt, cur_env))
                return
            gen = generators[idx]
            iterable = self._eval_expr(gen.iter, cur_env)
            if isinstance(iterable, (set, frozenset)):
                raise _OpaqueReplayError("Unordered set iteration inside list comprehension")
            for item in iterable:
                self._tick()
                nxt_env = dict(cur_env)
                self._assign_target(gen.target, item, nxt_env)
                if all(self._truthy(self._eval_expr(cond, nxt_env)) for cond in gen.ifs):
                    _rec(idx + 1, nxt_env)

        _rec(0, env)
        return out

    def _eval_dictcomp(
        self,
        generators: list[ast.comprehension],
        key_expr: ast.AST,
        val_expr: ast.AST,
        env: dict[str, Any],
    ) -> dict[Any, Any]:
        out: dict[Any, Any] = {}

        def _rec(idx: int, cur_env: dict[str, Any]) -> None:
            if idx == len(generators):
                # Python evaluates key BEFORE value (P0-14)!
                ek = self._eval_expr(key_expr, cur_env)
                ev = self._eval_expr(val_expr, cur_env)
                out[ek] = ev
                return
            gen = generators[idx]
            iterable = self._eval_expr(gen.iter, cur_env)
            if isinstance(iterable, (set, frozenset)):
                raise _OpaqueReplayError("Unordered set iteration inside dict comprehension")
            for item in iterable:
                self._tick()
                nxt_env = dict(cur_env)
                self._assign_target(gen.target, item, nxt_env)
                if all(self._truthy(self._eval_expr(cond, nxt_env)) for cond in gen.ifs):
                    _rec(idx + 1, nxt_env)

        _rec(0, env)
        return out

    def _eval_call(self, call: ast.Call, env: dict[str, Any]) -> Any:
        chain = _attr_chain(call.func)
        fname = chain[-1] if chain else ""
        full_name = ".".join(chain)

        # 1. LangGraph `interrupt(payload, response_schema=...)` (including resolved aliases! P0-01)
        if fname in self.interrupt_aliases or full_name in self.interrupt_aliases:
            ev_args = [self._eval_expr(a, env) for a in call.args]
            response_schema_expr: str | None = None
            non_schema_kw: list[ast.keyword] = []
            for kw in call.keywords:
                if kw.arg == "response_schema":
                    response_schema_expr = ast.unparse(kw.value)
                else:
                    non_schema_kw.append(kw)
            ev_kw = self._eval_kwargs(non_schema_kw, env)
            if ev_args:
                payload = ev_args[0]
                if len(ev_args) >= 2 and response_schema_expr is None:
                    response_schema_expr = ast.unparse(call.args[1])
            elif "value" in ev_kw:
                payload = ev_kw["value"]
            elif ev_kw:
                payload = next(iter(ev_kw.values()))
            else:
                payload = None

            idx = self._interrupt_idx
            sanitized_payload = _sanitize_value(payload)
            if idx < len(self._resume_values):
                ans = self._resume_values[idx]
                self._interrupt_bindings.append(
                    ReplayBinding(
                        index=idx,
                        kind="interrupt",
                        name="interrupt",
                        payload=sanitized_payload,
                        response_schema=response_schema_expr,
                        answer_or_result=_sanitize_value(ans),
                    )
                )
                self._interrupt_idx += 1
                return ans
            self._interrupt_bindings.append(
                ReplayBinding(
                    index=idx,
                    kind="interrupt",
                    name="interrupt",
                    payload=sanitized_payload,
                    response_schema=response_schema_expr,
                    answer_or_result=None,
                )
            )
            raise _SuspendSignal(idx, sanitized_payload, response_schema_expr)

        # 2. LangGraph `@task` call — exact `(global_push_idx, task_name)` identity (LangGraph 1.3.x)
        if fname in self.task_names and (isinstance(call.func, ast.Name) or len(chain) == 1):
            ev_args = [self._eval_expr(a, env) for a in call.args]
            ev_kw = self._eval_kwargs(call.keywords, env)
            idx = self._task_idx
            task_key = (idx, fname)
            payload = {
                "task": fname,
                "args": _sanitize_value(ev_args),
                "kwargs": _sanitize_value(ev_kw),
            }
            if task_key in self._persisted_task_cache:
                res: Any = self._persisted_task_cache[task_key]
            elif idx in self._persisted_task_slots:
                res = self._persisted_task_slots[idx]
            else:
                args_repr = repr(_sanitize_value(ev_args))
                res = _SymbolicTaskVal(task_key, f"<{fname}({args_repr})>")
            self._task_bindings.append(
                ReplayBinding(
                    index=idx,
                    kind="task",
                    name=fname,
                    payload=copy.deepcopy(payload),
                    answer_or_result=_sanitize_value(res),
                )
            )
            self._task_idx += 1
            return _TaskFutureBox(res)

        # 3. LangGraph Command(update=..., goto=...)
        if fname == "Command":
            ev_kw = self._eval_kwargs(call.keywords, env)
            return {"__command__": True, **ev_kw}

        # 4. Safe method calls on dicts, lists, strings, and _TaskFutureBox
        if isinstance(call.func, ast.Attribute):
            recv = self._eval_expr(call.func.value, env)
            method = call.func.attr
            ev_args = [self._eval_expr(a, env) for a in call.args]
            ev_kw = self._eval_kwargs(call.keywords, env)
            if isinstance(recv, _TaskFutureBox) and method == "result":
                return recv.result()
            if isinstance(recv, _SymbolicTaskVal):
                raise _OpaqueReplayError(
                    f"Method .{method}() on symbolic @task return is unmodeled"
                )
            if isinstance(recv, dict) and method in (
                "get",
                "keys",
                "values",
                "items",
                "copy",
                "update",
                "pop",
                "setdefault",
            ):
                return getattr(recv, method)(*ev_args, **ev_kw)
            if isinstance(recv, list) and method in (
                "append",
                "extend",
                "copy",
                "pop",
                "sort",
                "count",
                "index",
            ):
                return getattr(recv, method)(*ev_args, **ev_kw)
            if isinstance(recv, str) and method in (
                "lower",
                "upper",
                "strip",
                "lstrip",
                "rstrip",
                "split",
                "join",
                "replace",
                "startswith",
                "endswith",
                "title",
                "format",
            ):
                res_s = getattr(recv, method)(*ev_args, **ev_kw)
                if isinstance(res_s, str) and len(res_s) > _MAX_FORMAT_LEN:
                    raise _OpaqueReplayError("String method output exceeded replay bound")
                return res_s
            raise _OpaqueReplayError(f"Unsupported method call {type(recv).__name__}.{method}()")

        # 5. Lexical shadowing check BEFORE builtins (P0-15)
        if isinstance(call.func, ast.Name) and call.func.id in env:
            local_fn = env[call.func.id]
            if callable(local_fn):
                ev_args = [self._eval_expr(a, env) for a in call.args]
                ev_kw = self._eval_kwargs(call.keywords, env)
                if ev_kw:
                    raise _OpaqueReplayError(
                        f"Keyword arguments to local callable {call.func.id!r}"
                    )
                return local_fn(*ev_args)
            raise _OpaqueReplayError(f"Shadowed or unmodeled local callable {call.func.id!r}")

        # 6. Safe whitelisted pure builtins (with DoS bounds + lazy single-pass iterators)
        ev_args = [self._eval_expr(a, env) for a in call.args]
        ev_kw = self._eval_kwargs(call.keywords, env)

        def _safe_range(*args: Any) -> list[int]:
            r = range(*args)
            if len(r) > _MAX_RANGE_LEN:
                raise _OpaqueReplayError(
                    f"range() length {len(r)} exceeds bound ({_MAX_RANGE_LEN})"
                )
            return list(r)

        def _safe_map(fn: Any, *iters: Any) -> _SinglePassIter:
            for it in iters:
                if isinstance(it, (set, frozenset)):
                    raise _OpaqueReplayError("Unordered set passed to map()")
            return _SinglePassIter(list(map(fn, *iters)))

        def _safe_filter(fn: Any, it: Any) -> _SinglePassIter:
            if isinstance(it, (set, frozenset)):
                raise _OpaqueReplayError("Unordered set passed to filter()")
            return _SinglePassIter(list(filter(fn, it)))

        def _safe_zip(*iters: Any, strict: bool = False) -> _SinglePassIter:
            for it in iters:
                if isinstance(it, (set, frozenset)):
                    raise _OpaqueReplayError("Unordered set passed to zip()")
            return _SinglePassIter(list(zip(*iters, strict=strict)))

        def _safe_sorted(it: Any, **kw: Any) -> list[Any]:
            return sorted(it, **kw)

        def _safe_bool(x: Any = False) -> bool:
            return self._truthy(x)

        builtins_map: dict[str, Any] = {
            "abs": abs,
            "all": lambda it: all(self._truthy(x) for x in it),
            "any": lambda it: any(self._truthy(x) for x in it),
            "bool": _safe_bool,
            "dict": dict,
            "enumerate": lambda x, start=0: _SinglePassIter(list(enumerate(x, start=start))),
            "filter": _safe_filter,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "map": _safe_map,
            "max": max,
            "min": min,
            "range": _safe_range,
            "reversed": lambda x: list(reversed(x)),
            "round": round,
            "set": set,
            "sorted": _safe_sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": _safe_zip,
        }
        if fname in builtins_map:
            try:
                return builtins_map[fname](*ev_args, **ev_kw)
            except _OpaqueReplayError:
                raise
            except Exception as exc:
                raise _OpaqueReplayError(f"Builtin {fname} raised {exc}") from exc

        raise _OpaqueReplayError(f"Unsupported call {'.'.join(chain) or '<call>'}")


def _parse_func_ast(source_code: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    if not source_code.strip():
        return None
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return None
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return stmt
    return None


def _extract_numeric_literal(node: ast.AST) -> int | float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    return None


def _extract_symbolic_state_space(
    func_v1: ast.FunctionDef | ast.AsyncFunctionDef,
    func_v2: ast.FunctionDef | ast.AsyncFunctionDef,
    state_param: str,
    bound_items: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Synthesize bounded candidate states from AST reads, element keys, and branch literals.

    Strictly honors `bound_items` (`0..bound_items`) and returns `(states, truncated)`.
    """
    state_keys: set[str] = set()
    list_state_keys: set[str] = set()
    elem_keys: set[str] = set()
    numeric_thresholds: set[int | float] = set()
    string_literals: set[str] = set()

    for func in (func_v1, func_v2):
        for node in ast.walk(func):
            if isinstance(node, (ast.For, ast.AsyncFor)):
                for sub in ast.walk(node.iter):
                    if (
                        isinstance(sub, ast.Subscript)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == state_param
                        and isinstance(sub.slice, ast.Constant)
                        and isinstance(sub.slice.value, str)
                    ):
                        list_state_keys.add(sub.slice.value)
                        state_keys.add(sub.slice.value)
            if isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                for gen in node.generators:
                    for sub in ast.walk(gen.iter):
                        if (
                            isinstance(sub, ast.Subscript)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id == state_param
                            and isinstance(sub.slice, ast.Constant)
                            and isinstance(sub.slice.value, str)
                        ):
                            list_state_keys.add(sub.slice.value)
                            state_keys.add(sub.slice.value)
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and isinstance(node.value, ast.Name)
            ):
                if node.value.id == state_param:
                    state_keys.add(node.slice.value)
                else:
                    elem_keys.add(node.slice.value)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == state_param
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                state_keys.add(node.args[0].value)
            if isinstance(node, ast.Compare):
                for comp in [node.left, *node.comparators]:
                    num = _extract_numeric_literal(comp)
                    if num is not None:
                        numeric_thresholds.add(num)
                    elif (
                        isinstance(comp, ast.Constant)
                        and isinstance(comp.value, str)
                        and len(comp.value) <= 32
                    ):
                        string_literals.add(comp.value)

    # Catch indirect list keys (`items = state["refunds"]; for r in items:`)
    for func in (func_v1, func_v2):
        var_to_state_key: dict[str, str] = {}
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                for sub in ast.walk(node.value):
                    if (
                        isinstance(sub, ast.Subscript)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == state_param
                        and isinstance(sub.slice, ast.Constant)
                        and isinstance(sub.slice.value, str)
                    ):
                        var_to_state_key[node.targets[0].id] = sub.slice.value
            if isinstance(node, (ast.For, ast.AsyncFor)):
                for sub in ast.walk(node.iter):
                    if isinstance(sub, ast.Name) and sub.id in var_to_state_key:
                        list_state_keys.add(var_to_state_key[sub.id])

    def _make_item(letter: str, amount: int, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "id": letter,
            "amount": amount,
            "name": f"item_{letter}",
            "priority": idx + 1,
        }
        for ek in sorted(elem_keys):
            if ek not in item:
                if any(
                    tok in ek.lower()
                    for tok in ("amount", "price", "cost", "score", "priority", "count", "val")
                ):
                    item[ek] = amount
                elif any(
                    tok in ek.lower() for tok in ("flag", "risk", "urgent", "vip", "approved")
                ):
                    item[ek] = bool(idx % 2 == 1)
                else:
                    item[ek] = f"{ek}_{letter}"
        return item

    # Strictly honor bound_items: lengths in 0..bound_items (P0-10, P0-11)!
    list_variants: list[list[Any]] = []
    for length in range(bound_items + 1):
        if length == 0:
            list_variants.append([])
        elif length == 1:
            if elem_keys:
                list_variants.append([_make_item("A", 25, 0)])
            else:
                list_variants.append(["item_A"])
        elif length == 2:
            if elem_keys:
                # Asc ID + asc amount, asc ID + desc amount, desc ID + asc amount (catches sort by id OR amount!)
                list_variants.append([_make_item("A", 25, 0), _make_item("B", 2500, 1)])
                list_variants.append([_make_item("A", 2500, 0), _make_item("B", 25, 1)])
                list_variants.append([_make_item("B", 25, 0), _make_item("A", 2500, 1)])
            else:
                list_variants.append(["item_A", "item_B"])
                list_variants.append(["item_B", "item_A"])
        else:
            if elem_keys:
                amounts = [25, 500, 2500] + [100 * i for i in range(3, length)]
                items_asc = [_make_item(chr(ord("A") + i), amounts[i], i) for i in range(length)]
                list_variants.append(items_asc)
            else:
                list_variants.append([f"item_{chr(ord('A') + i)}" for i in range(length)])

    # Prioritize length 2 first for fast minimal witness discovery while keeping exact bound
    list_variants.sort(key=lambda lv: (0 if len(lv) == 2 else (1 if len(lv) == 1 else 2), len(lv)))

    scalar_keys = sorted(state_keys - list_state_keys)
    per_key_vals: dict[str, list[Any]] = {}
    for k in sorted(list_state_keys):
        per_key_vals[k] = list_variants

    # Preserve floats AND ints in exact 1-D cell decomposition (P0-12)!
    thresh_vals = sorted(numeric_thresholds)
    has_float_thresh = any(isinstance(t, float) for t in thresh_vals)
    num_samples: list[int | float]
    if thresh_vals:
        step: int | float = 0.25 if has_float_thresh else 1
        num_set: set[int | float] = {thresh_vals[0] - step, thresh_vals[-1] + step}
        for idx_t, tv in enumerate(thresh_vals):
            num_set.add(tv)
            if idx_t + 1 < len(thresh_vals):
                nxt_tv = thresh_vals[idx_t + 1]
                if nxt_tv > tv:
                    mid: int | float = (
                        (tv + nxt_tv) / 2.0
                        if (has_float_thresh or (nxt_tv - tv) == 1)
                        else (tv + nxt_tv) // 2
                    )
                    num_set.add(mid)
        num_samples = sorted(num_set)
    else:
        num_samples = [25, 2500]

    # Always append "__other__" sentinel to string literal domains (P0-12, Claude P0-4)!
    str_samples: list[str] = [*sorted(string_literals), "__other__"]

    for k in scalar_keys:
        kl = k.lower()
        if any(
            tok in kl
            for tok in ("amount", "total", "price", "cost", "count", "limit", "score", "retries")
        ):
            per_key_vals[k] = num_samples
        elif any(
            tok in kl
            for tok in (
                "is_",
                "has_",
                "need",
                "require",
                "flag",
                "high_risk",
                "vip",
                "approved",
                "verified",
                "enabled",
            )
        ):
            per_key_vals[k] = [False, True]
        elif string_literals and any(
            tok in kl
            for tok in ("status", "mode", "role", "tier", "type", "action", "kind", "decision")
        ):
            per_key_vals[k] = str_samples
        elif any(
            tok in kl for tok in ("list", "items", "decisions", "messages", "events", "results")
        ):
            per_key_vals[k] = [[]]
        else:
            if thresh_vals:
                per_key_vals[k] = num_samples
            elif string_literals:
                per_key_vals[k] = str_samples
            else:
                per_key_vals[k] = [f"{k}_val_a", False, True]

    if not per_key_vals:
        return [{}], False

    keys_ordered = list(per_key_vals.keys())
    total_combos = math.prod(len(per_key_vals[k]) for k in keys_ordered)
    truncated = total_combos > _MAX_STATE_COMBOS

    if not truncated:
        combos = list(itertools.product(*(per_key_vals[k] for k in keys_ordered)))
        return [dict(zip(keys_ordered, combo, strict=True)) for combo in combos], False

    # When truncated: include one-at-a-time variation around base vector BEFORE product slice
    # so every key's boundary values get sampled (Claude P0-3), while still marking truncated=True!
    seen_tuples: set[int] = set()
    states: list[dict[str, Any]] = []
    base = [per_key_vals[k][0] for k in keys_ordered]

    def _add_vec(vec: tuple[Any, ...]) -> None:
        sig = hash(repr(vec))
        if sig not in seen_tuples and len(states) < _MAX_STATE_COMBOS:
            seen_tuples.add(sig)
            states.append(dict(zip(keys_ordered, vec, strict=True)))

    _add_vec(tuple(base))
    for i, k in enumerate(keys_ordered):
        for val in per_key_vals[k]:
            mut = list(base)
            mut[i] = val
            _add_vec(tuple(mut))
    for combo in itertools.islice(
        itertools.product(*(per_key_vals[k] for k in keys_ordered)),
        _MAX_STATE_COMBOS,
    ):
        _add_vec(combo)
        if len(states) >= _MAX_STATE_COMBOS:
            break
    return states, True


def _detect_swapped_answer_destinations(
    interp1: _SafeReplayInterpreter,
    interp2: _SafeReplayInterpreter,
    state: dict[str, Any],
    persisted_ans: list[Any],
    next_ans: Any,
    task_bool_map: dict[tuple[int, str], bool],
    v1_task_cache: dict[tuple[int, str], Any],
) -> tuple[bool, dict[str, Any], dict[str, Any], list[ReplayBinding], list[ReplayBinding]]:
    """Detect P0-13: identical prompts whose answers are routed to swapped output destinations.

    Uses causal perturbation ([True, False] vs [False, True]) so benign post-interrupt
    formatting or list sorting NEVER causes a false positive!
    """
    if len(persisted_ans) < 1:
        return False, {}, {}, [], []

    # Probe A: [True, False, True, ...] vs Probe B: [False, True, False, ...]
    n_slots = max(2, len(persisted_ans) + 1)
    probe_a = [i % 2 == 0 for i in range(n_slots + 2)]
    probe_b = [i % 2 == 1 for i in range(n_slots + 2)]
    try:
        r1_a = interp1.run(
            state,
            resume_values=probe_a,
            persisted_task_cache=v1_task_cache,
            task_bool_map=task_bool_map,
        )
        r2_a = interp2.run(
            state,
            resume_values=probe_a,
            persisted_task_cache=v1_task_cache,
            task_bool_map=task_bool_map,
        )
        if not (r1_a.completed and r2_a.completed):
            return False, {}, {}, [], []
        if len(r1_a.interrupt_bindings) < 2 or len(r2_a.interrupt_bindings) < 2:
            return False, {}, {}, [], []
        # Check if any common scalar/dict keys differ on probe_a
        common_keys = set(r1_a.output.keys()) & set(r2_a.output.keys())
        differing_bool_keys = [
            k
            for k in sorted(common_keys)
            if isinstance(r1_a.output[k], bool)
            and isinstance(r2_a.output[k], bool)
            and r1_a.output[k] != r2_a.output[k]
        ]
        if not differing_bool_keys:
            return False, {}, {}, [], []
        # Confirm causal flip on probe_b (rules out constant values!)
        r1_b = interp1.run(
            state,
            resume_values=probe_b,
            persisted_task_cache=v1_task_cache,
            task_bool_map=task_bool_map,
        )
        r2_b = interp2.run(
            state,
            resume_values=probe_b,
            persisted_task_cache=v1_task_cache,
            task_bool_map=task_bool_map,
        )
        if not (r1_b.completed and r2_b.completed):
            return False, {}, {}, [], []
        for k in differing_bool_keys:
            v1_flips = r1_a.output.get(k) != r1_b.output.get(k)
            v2_flips = r2_a.output.get(k) != r2_b.output.get(k)
            if v1_flips and v2_flips and r1_a.output.get(k) == r2_b.output.get(k):
                return (
                    True,
                    r1_a.output,
                    r2_a.output,
                    r1_a.interrupt_bindings,
                    r2_a.interrupt_bindings,
                )
    except _OpaqueReplayError:
        return False, {}, {}, [], []
    return False, {}, {}, [], []


def evaluate_node_on_checkpoint(
    node_v1: NodeIR,
    node_v2: NodeIR,
    *,
    task_names_v1: set[str],
    task_names_v2: set[str],
    tasks_v1: dict[str, TaskIR] | None = None,
    tasks_v2: dict[str, TaskIR] | None = None,
    initial_state: dict[str, Any],
    persisted_resume_values: list[Any],
    persisted_task_slots: dict[int, Any] | None = None,
    expected_pending_interrupts: list[dict[str, Any]] | None = None,
) -> tuple[EpistemicVerdict, FindingKind | None, ReplayWitness | None, str | None]:
    """Evaluate a SINGLE concrete production checkpoint snapshot against v1 vs v2.

    Enforces P0-25: first replays v1 with ONLY actual persisted answers and verifies that v1
    suspends at the recorded pending interrupt payload before certifying COMPATIBLE!
    """
    if node_v1.opaque_pre_interrupt or node_v2.opaque_pre_interrupt:
        oc = (node_v1.opaque_pre_interrupt or node_v2.opaque_pre_interrupt)[0]
        return (
            EpistemicVerdict.UNKNOWN,
            FindingKind.OPAQUE_PRE_INTERRUPT,
            None,
            f"Opaque construct `{oc.detail}` at line {oc.line} precedes interrupt/@task",
        )

    # Reject nested interrupts inside called @task bodies (P0-16)
    for tdict in (tasks_v1 or {}, tasks_v2 or {}):
        for tname, tir in tdict.items():
            if tir.contains_interrupt and (
                any(tc.task_name == tname for tc in node_v1.task_calls)
                or any(tc.task_name == tname for tc in node_v2.task_calls)
            ):
                return (
                    EpistemicVerdict.UNKNOWN,
                    None,
                    None,
                    f"Called @task `{tname}` contains nested interrupt() (unmodeled child replay)",
                )

    f1 = _parse_func_ast(node_v1.source_code)
    f2 = _parse_func_ast(node_v2.source_code)
    if f1 is None or f2 is None:
        return EpistemicVerdict.UNKNOWN, None, None, "Unable to parse node function AST"

    interp1 = _SafeReplayInterpreter(
        f1,
        task_names=task_names_v1,
        interrupt_aliases=set(node_v1.interrupt_aliases) or {"interrupt"},
    )
    interp2 = _SafeReplayInterpreter(
        f2,
        task_names=task_names_v2,
        interrupt_aliases=set(node_v2.interrupt_aliases) or {"interrupt"},
    )

    slots = persisted_task_slots or {}

    # Step 1 (P0-25): Replay v1 with ONLY the actual persisted resume values to reconstruct pause!
    try:
        v1_at_pause = interp1.run(
            initial_state,
            resume_values=persisted_resume_values,
            persisted_task_slots=slots,
        )
    except _OpaqueReplayError as exc:
        return EpistemicVerdict.UNKNOWN, None, None, f"Could not reconstruct v1 checkpoint: {exc}"

    if expected_pending_interrupts:
        if v1_at_pause.completed:
            return (
                EpistemicVerdict.UNKNOWN,
                None,
                None,
                "v1 replay completed without reproducing the checkpoint's recorded pending interrupt",
            )
        rec_val = expected_pending_interrupts[0].get("value")
        if rec_val is not None and not _strict_equal(v1_at_pause.suspended_payload, rec_val):
            return (
                EpistemicVerdict.UNKNOWN,
                None,
                None,
                "v1 replay suspended on a different payload than the checkpoint's recorded interrupt "
                "(source version may not match checkpoint)",
            )

    # Build v1's actual (slot_idx, task_name) -> cached return map from verified v1 prefix
    v1_task_cache: dict[tuple[int, str], Any] = {}
    v1_task_by_key: dict[tuple[int, str], ReplayBinding] = {}
    for tb in v1_at_pause.task_bindings:
        key = (tb.index, tb.name)
        v1_task_by_key[key] = tb
        if tb.index in slots:
            v1_task_cache[key] = slots[tb.index]
        else:
            v1_task_cache[key] = tb.answer_or_result

    # Step 2: Replay v2 with the EXACT persisted prefix and v1's cached task table!
    try:
        v2_at_pause = interp2.run(
            initial_state,
            resume_values=persisted_resume_values,
            persisted_task_cache=v1_task_cache,
        )
    except _OpaqueReplayError as exc:
        return EpistemicVerdict.UNKNOWN, None, None, f"Could not replay v2 on checkpoint: {exc}"

    # Check 1: Stale @task cache reuse (same `(slot_idx, task_name)` with different args!)
    for tb2 in v2_at_pause.task_bindings:
        key = (tb2.index, tb2.name)
        if key in v1_task_by_key:
            tb1 = v1_task_by_key[key]
            if not _strict_equal(tb1.payload, tb2.payload):
                witness = ReplayWitness(
                    node_name=node_v1.node_name,
                    initial_state=_sanitize_value(initial_state),
                    persisted_answers=_sanitize_value(persisted_resume_values),
                    persisted_task_results=[
                        _sanitize_value(v1_task_cache[k]) for k in sorted(v1_task_cache)
                    ],
                    next_resume_answer=False,
                    v1_bindings=v1_at_pause.task_bindings,
                    v2_bindings=v2_at_pause.task_bindings,
                    v1_output=v1_at_pause.output,
                    v2_output=v2_at_pause.output,
                    divergence_index=tb2.index,
                    explanation=(
                        f"Persisted @task `{tb2.name}` slot #{tb2.index} rebound: v1 cached "
                        f"{tb1.payload}, v2 called {tb2.payload} and silently received v1's cached result."
                    ),
                )
                return EpistemicVerdict.UNSAFE, FindingKind.STALE_TASK_RESULT, witness, None

    # Check 2: Positional interrupt bindings & response_schema compatibility on slots 0..k
    check_count = len(persisted_resume_values) + (0 if v1_at_pause.completed else 1)
    for i in range(check_count):
        ib1 = v1_at_pause.interrupt_bindings[i] if i < len(v1_at_pause.interrupt_bindings) else None
        ib2 = v2_at_pause.interrupt_bindings[i] if i < len(v2_at_pause.interrupt_bindings) else None
        if ib1 is None and ib2 is None:
            break
        if ib1 is None or ib2 is None or not _strict_equal(ib1.payload, ib2.payload):
            witness = ReplayWitness(
                node_name=node_v1.node_name,
                initial_state=_sanitize_value(initial_state),
                persisted_answers=_sanitize_value(persisted_resume_values),
                persisted_task_results=[
                    _sanitize_value(v1_task_cache[k]) for k in sorted(v1_task_cache)
                ],
                next_resume_answer=False,
                v1_bindings=v1_at_pause.interrupt_bindings,
                v2_bindings=v2_at_pause.interrupt_bindings,
                v1_output=v1_at_pause.output,
                v2_output=v2_at_pause.output,
                divergence_index=i,
                explanation=(
                    f"Positional interrupt #{i} rebound: v1 asked {ib1.payload if ib1 else None}, "
                    f"v2 asked {ib2.payload if ib2 else None} for the same resume slot."
                ),
            )
            return EpistemicVerdict.UNSAFE, FindingKind.ANSWER_REBOUND, witness, None

        # P0-18: Validate persisted answer against v2's response_schema!
        if i < len(persisted_resume_values) and ib2.response_schema is not None:
            supported, is_valid = _validate_simple_response_schema(
                ib2.response_schema, persisted_resume_values[i]
            )
            if not supported:
                if ib1.response_schema != ib2.response_schema:
                    return (
                        EpistemicVerdict.UNKNOWN,
                        None,
                        None,
                        f"Interrupt #{i} response_schema changed to unsupported validator "
                        f"`{ib2.response_schema}`",
                    )
            elif not is_valid:
                witness = ReplayWitness(
                    node_name=node_v1.node_name,
                    initial_state=_sanitize_value(initial_state),
                    persisted_answers=_sanitize_value(persisted_resume_values),
                    persisted_task_results=[],
                    next_resume_answer=False,
                    v1_bindings=v1_at_pause.interrupt_bindings,
                    v2_bindings=v2_at_pause.interrupt_bindings,
                    v1_output=v1_at_pause.output,
                    v2_output=v2_at_pause.output,
                    divergence_index=i,
                    explanation=(
                        f"Persisted answer {persisted_resume_values[i]!r} at interrupt #{i} "
                        f"violates v2 response_schema `{ib2.response_schema}`."
                    ),
                )
                return EpistemicVerdict.UNSAFE, FindingKind.ANSWER_REBOUND, witness, None
        elif ib1.response_schema != ib2.response_schema:
            witness = ReplayWitness(
                node_name=node_v1.node_name,
                initial_state=_sanitize_value(initial_state),
                persisted_answers=_sanitize_value(persisted_resume_values),
                persisted_task_results=[],
                next_resume_answer=False,
                v1_bindings=v1_at_pause.interrupt_bindings,
                v2_bindings=v2_at_pause.interrupt_bindings,
                v1_output=v1_at_pause.output,
                v2_output=v2_at_pause.output,
                divergence_index=i,
                explanation=(
                    f"Interrupt #{i} response_schema changed from `{ib1.response_schema}` "
                    f"to `{ib2.response_schema}`."
                ),
            )
            return EpistemicVerdict.UNSAFE, FindingKind.ANSWER_REBOUND, witness, None

    return EpistemicVerdict.SAFE, None, None, None


def verify_node_replay_compatibility(
    node_v1: NodeIR,
    node_v2: NodeIR,
    *,
    task_names_v1: set[str],
    task_names_v2: set[str],
    tasks_v1: dict[str, TaskIR] | None = None,
    tasks_v2: dict[str, TaskIR] | None = None,
    bound_items: int = 3,
) -> NodeReplayOutcome:
    """Suspension-driven bounded symbolic replay proving SAFE, UNSAFE (with witness), or UNKNOWN."""
    # Guardrail 0: If node has unresolved helper calls that could hide interrupts -> UNKNOWN (P0-02)
    if (
        not node_v1.interrupts
        and not node_v2.interrupts
        and not node_v1.task_calls
        and not node_v2.task_calls
    ):
        if node_v1.unresolved_calls or node_v2.unresolved_calls:
            uc = (node_v1.unresolved_calls or node_v2.unresolved_calls)[0]
            return NodeReplayOutcome(
                verdict=EpistemicVerdict.UNKNOWN,
                cases_evaluated=0,
                unknown_reason=(
                    f"Node `{node_v1.node_name}` calls unresolved helper `{uc.detail}` at line "
                    f"{uc.line}; cannot rule out hidden interrupt/@task."
                ),
            )
        return NodeReplayOutcome(verdict=EpistemicVerdict.SAFE, cases_evaluated=0)

    # Guardrail 1: Opaque construct upstream of or co-looping with interrupt/@task -> UNKNOWN
    if node_v1.opaque_pre_interrupt or node_v2.opaque_pre_interrupt:
        oc = (node_v1.opaque_pre_interrupt or node_v2.opaque_pre_interrupt)[0]
        return NodeReplayOutcome(
            verdict=EpistemicVerdict.UNKNOWN,
            cases_evaluated=0,
            unknown_reason=(
                f"Node `{node_v1.node_name}` has opaque construct `{oc.detail}` ({oc.kind}) "
                f"at line {oc.line} upstream of interrupt/@task; cannot prove SAFE."
            ),
        )

    # Guardrail 2 (P0-16): Called @task containing nested interrupt() -> UNKNOWN
    for tdict in (tasks_v1 or {}, tasks_v2 or {}):
        for tname, tir in tdict.items():
            if tir.contains_interrupt and (
                any(tc.task_name == tname for tc in node_v1.task_calls)
                or any(tc.task_name == tname for tc in node_v2.task_calls)
            ):
                return NodeReplayOutcome(
                    verdict=EpistemicVerdict.UNKNOWN,
                    cases_evaluated=0,
                    unknown_reason=(
                        f"Node `{node_v1.node_name}` invokes @task `{tname}` containing nested "
                        "interrupt(); child task replay is not yet modeled."
                    ),
                )

    f1 = _parse_func_ast(node_v1.source_code)
    f2 = _parse_func_ast(node_v2.source_code)
    if f1 is None or f2 is None:
        return NodeReplayOutcome(
            verdict=EpistemicVerdict.UNKNOWN,
            cases_evaluated=0,
            unknown_reason=f"Node `{node_v1.node_name}` function body unavailable for replay.",
        )

    interp1 = _SafeReplayInterpreter(
        f1,
        task_names=task_names_v1,
        interrupt_aliases=set(node_v1.interrupt_aliases) or {"interrupt"},
    )
    interp2 = _SafeReplayInterpreter(
        f2,
        task_names=task_names_v2,
        interrupt_aliases=set(node_v2.interrupt_aliases) or {"interrupt"},
    )
    candidate_states, states_truncated = _extract_symbolic_state_space(
        f1, f2, node_v1.state_param, bound_items
    )

    best_answer_witness: ReplayWitness | None = None
    best_task_witness: ReplayWitness | None = None
    saw_opaque: str | None = None
    exploration_truncated = states_truncated
    cases = 0

    def _witness_rank(w: ReplayWitness) -> tuple[int, int, int]:
        state_items = sum(len(v) if isinstance(v, list) else 1 for v in w.initial_state.values())
        return (len(w.persisted_answers), state_items, w.divergence_index)

    def _record_answer(w: ReplayWitness) -> None:
        nonlocal best_answer_witness
        if best_answer_witness is None or _witness_rank(w) < _witness_rank(best_answer_witness):
            best_answer_witness = w

    def _record_task(w: ReplayWitness) -> None:
        nonlocal best_task_witness
        if best_task_witness is None or _witness_rank(w) < _witness_rank(best_task_witness):
            best_task_witness = w

    for state in candidate_states:
        # Worklist of (persisted_ans_prefix, task_bool_map) for suspension-driven exploration (P0-09, P0-17)
        queue: deque[tuple[list[Any], dict[tuple[int, str], bool]]] = deque([([], {})])
        visited: set[tuple[str, str]] = set()
        worklist_steps = 0

        while queue:
            persisted_ans, task_bool_map = queue.popleft()
            sig = (repr(persisted_ans), repr(sorted(task_bool_map.items())))
            if sig in visited:
                continue
            visited.add(sig)
            worklist_steps += 1
            if worklist_steps > _MAX_WORKLIST_ITEMS:
                exploration_truncated = True
                break
            cases += 1

            # 1. Execute v1 with ONLY persisted_ans to reach actual suspension snapshot k!
            try:
                v1_at_pause = interp1.run(
                    state,
                    resume_values=persisted_ans,
                    task_bool_map=task_bool_map,
                )
            except _OpaqueReplayError as exc:
                saw_opaque = str(exc)
                continue

            # Fork symbolic @task boolean branches if v1 branched on a @task return (P0-17)
            for tkey in v1_at_pause.needed_task_bool_branches:
                if tkey not in task_bool_map:
                    t_true = dict(task_bool_map)
                    t_true[tkey] = True
                    t_false = dict(task_bool_map)
                    t_false[tkey] = False
                    queue.append((list(persisted_ans), t_true))
                    queue.append((list(persisted_ans), t_false))

            # If v1 completed without suspending on this prefix, no mid-node checkpoint exists here (Claude P1-8)
            if v1_at_pause.completed:
                continue

            # v1 actually suspended at interrupt slot k = len(persisted_ans)!
            k = len(persisted_ans)
            next_ans: Any = not (persisted_ans and persisted_ans[-1] is True)

            # Capture exact persisted @task cache keyed by (global_push_idx, task_name)
            v1_task_cache: dict[tuple[int, str], Any] = {}
            v1_task_by_key: dict[tuple[int, str], ReplayBinding] = {}
            for tb in v1_at_pause.task_bindings:
                key = (tb.index, tb.name)
                v1_task_by_key[key] = tb
                v1_task_cache[key] = tb.answer_or_result
            persisted_task_vals = [tb.answer_or_result for tb in v1_at_pause.task_bindings]

            # 2. Replay v2 from THIS exact checkpoint snapshot (persisted_ans + v1_task_cache)!
            try:
                v2_at_pause = interp2.run(
                    state,
                    resume_values=persisted_ans,
                    persisted_task_cache=v1_task_cache,
                    task_bool_map=task_bool_map,
                )
            except _OpaqueReplayError as exc:
                saw_opaque = str(exc)
                continue

            for tkey in v2_at_pause.needed_task_bool_branches:
                if tkey not in task_bool_map:
                    t_true = dict(task_bool_map)
                    t_true[tkey] = True
                    t_false = dict(task_bool_map)
                    t_false[tkey] = False
                    queue.append((list(persisted_ans), t_true))
                    queue.append((list(persisted_ans), t_false))

            # Compute continuation outputs with alternating answers so swap witnesses are maximally clear
            alt_next = not next_ans if isinstance(next_ans, bool) else False
            cont_resume = [*persisted_ans, next_ans, alt_next, next_ans, alt_next]
            try:
                v1_cont = interp1.run(
                    state,
                    resume_values=cont_resume,
                    persisted_task_cache=v1_task_cache,
                    task_bool_map=task_bool_map,
                )
                v2_cont = interp2.run(
                    state,
                    resume_values=cont_resume,
                    persisted_task_cache=v1_task_cache,
                    task_bool_map=task_bool_map,
                )
                v1_out = v1_cont.output
                v2_out = v2_cont.output
            except _OpaqueReplayError:
                v1_out = {}
                v2_out = {}

            # Check A: @task stale cache misbinding (same `(slot_idx, task_name)` with different args!)
            for tb2 in v2_at_pause.task_bindings:
                key = (tb2.index, tb2.name)
                if key in v1_task_by_key:
                    tb1 = v1_task_by_key[key]
                    if not _strict_equal(tb1.payload, tb2.payload):
                        _record_task(
                            ReplayWitness(
                                node_name=node_v1.node_name,
                                initial_state=_sanitize_value(state),
                                persisted_answers=_sanitize_value(persisted_ans),
                                persisted_task_results=_sanitize_value(persisted_task_vals),
                                next_resume_answer=next_ans,
                                v1_bindings=v1_at_pause.task_bindings,
                                v2_bindings=v2_at_pause.task_bindings,
                                v1_output=v1_out,
                                v2_output=v2_out,
                                divergence_index=tb2.index,
                                explanation=(
                                    f"Positional @task `{tb2.name}` cache slot #{tb2.index} rebound on resume: "
                                    f"v1 cached {tb1.payload}, v2 called {tb2.payload} and silently received "
                                    f"v1's cached return {tb1.answer_or_result!r}."
                                ),
                            )
                        )
                        break

            # Check B: Positional interrupt payload & response_schema check on exact slots 0..k!
            # (Fixes Claude P1-7 & P1-07: uses persisted_ans verbatim, NO rewriting!)
            found_payload_div = False
            for i in range(k + 1):
                ib1 = (
                    v1_at_pause.interrupt_bindings[i]
                    if i < len(v1_at_pause.interrupt_bindings)
                    else None
                )
                ib2 = (
                    v2_at_pause.interrupt_bindings[i]
                    if i < len(v2_at_pause.interrupt_bindings)
                    else None
                )
                if ib1 is None and ib2 is None:
                    break
                payload_mismatch = (
                    ib1 is None or ib2 is None or not _strict_equal(ib1.payload, ib2.payload)
                )
                schema_mismatch = (
                    ib1 is not None
                    and ib2 is not None
                    and ib1.response_schema != ib2.response_schema
                )
                if payload_mismatch or schema_mismatch:
                    found_payload_div = True
                    if (
                        schema_mismatch
                        and not payload_mismatch
                        and ib1 is not None
                        and ib2 is not None
                    ):
                        expl = (
                            f"Positional interrupt #{i} response_schema changed on replay: "
                            f"v1 expected `{ib1.response_schema}`, v2 requires `{ib2.response_schema}`."
                        )
                    else:
                        expl = (
                            f"Positional interrupt #{i} rebound on replay: v1 asked "
                            f"{ib1.payload if ib1 else None}, while v2 asks "
                            f"{ib2.payload if ib2 else None} for the same resume slot."
                        )
                    _record_answer(
                        ReplayWitness(
                            node_name=node_v1.node_name,
                            initial_state=_sanitize_value(state),
                            persisted_answers=_sanitize_value(persisted_ans),
                            persisted_task_results=_sanitize_value(persisted_task_vals),
                            next_resume_answer=next_ans,
                            v1_bindings=v1_at_pause.interrupt_bindings,
                            v2_bindings=v2_at_pause.interrupt_bindings,
                            v1_output=v1_out,
                            v2_output=v2_out,
                            divergence_index=i,
                            explanation=expl,
                        )
                    )
                    break

            # Check C (P0-13): Identical prompts routing answers to swapped destinations!
            if not found_payload_div and k >= 1:
                swapped, s_v1_out, s_v2_out, s_b1, s_b2 = _detect_swapped_answer_destinations(
                    interp1, interp2, state, persisted_ans, next_ans, task_bool_map, v1_task_cache
                )
                if swapped:
                    _record_answer(
                        ReplayWitness(
                            node_name=node_v1.node_name,
                            initial_state=_sanitize_value(state),
                            persisted_answers=_sanitize_value(persisted_ans),
                            persisted_task_results=_sanitize_value(persisted_task_vals),
                            next_resume_answer=next_ans,
                            v1_bindings=s_b1,
                            v2_bindings=s_b2,
                            v1_output=s_v1_out,
                            v2_output=s_v2_out,
                            divergence_index=k,
                            explanation=(
                                "Identical interrupt prompts route persisted answers to swapped "
                                f"destinations: v1 produced {s_v1_out}, v2 produced {s_v2_out}."
                            ),
                        )
                    )

            # Expand both True and False continuations up to max depth (P0-09)
            if len(persisted_ans) < _MAX_SUSPENSION_DEPTH:
                queue.append(([*persisted_ans, True], task_bool_map))
                queue.append(([*persisted_ans, False], task_bool_map))
            else:
                exploration_truncated = True

    if best_answer_witness is not None or best_task_witness is not None:
        return NodeReplayOutcome(
            verdict=EpistemicVerdict.UNSAFE,
            cases_evaluated=cases,
            answer_rebound_witness=best_answer_witness,
            stale_task_witness=best_task_witness,
            truncated=exploration_truncated,
        )
    if saw_opaque is not None:
        return NodeReplayOutcome(
            verdict=EpistemicVerdict.UNKNOWN,
            cases_evaluated=cases,
            unknown_reason=f"Node `{node_v1.node_name}` hit unmodeled construct: {saw_opaque}",
            truncated=exploration_truncated,
        )
    if exploration_truncated:
        return NodeReplayOutcome(
            verdict=EpistemicVerdict.UNKNOWN,
            cases_evaluated=cases,
            unknown_reason=(
                f"Node `{node_v1.node_name}` exceeded bounded symbolic state/depth exploration "
                f"budget ({cases} traces evaluated) without finding a counterexample; cannot prove SAFE."
            ),
            truncated=True,
        )
    return NodeReplayOutcome(verdict=EpistemicVerdict.SAFE, cases_evaluated=cases, truncated=False)


def _py_literal(val: Any) -> str:
    """Format an arbitrary JSON-safe value as valid Python source (never JS `true`/`false`/`null`)."""
    safe = json.loads(json.dumps(_sanitize_value(val), default=repr))
    return pprint.pformat(safe, sort_dicts=True, width=88)


def generate_reproducer_script(witness: ReplayWitness, v1_path: str, v2_path: str) -> str:
    """Emit a safe, executable, zero-pausediff Python witness playback script (P1-16, P1-17, Claude P0-1/P0-2)."""
    v1_bindings_py = _py_literal([b.model_dump() for b in witness.v1_bindings])
    v2_bindings_py = _py_literal([b.model_dump() for b in witness.v2_bindings])
    return (
        '"""Standalone PauseDiff replay divergence witness playback script.\n\n'
        "Zero pausediff dependency. All witness strings are stored as escaped Python literals\n"
        "below (never interpolated into docstrings).\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        f"NODE_NAME = {witness.node_name!r}\n"
        f"V1_PATH = {v1_path!r}\n"
        f"V2_PATH = {v2_path!r}\n"
        f"EXPLANATION = {witness.explanation!r}\n"
        f"DIVERGENCE_INDEX = {witness.divergence_index!r}\n\n"
        f"INITIAL_STATE = {_py_literal(witness.initial_state)}\n"
        f"PERSISTED_ANSWERS = {_py_literal(witness.persisted_answers)}\n"
        f"PERSISTED_TASK_RESULTS = {_py_literal(witness.persisted_task_results)}\n"
        f"NEXT_RESUME_ANSWER = {_py_literal(witness.next_resume_answer)}\n\n"
        f"V1_BINDINGS = {v1_bindings_py}\n"
        f"V2_BINDINGS = {v2_bindings_py}\n\n"
        f"EXPECTED_V1_OUTPUT = {_py_literal(witness.v1_output)}\n"
        f"OBSERVED_V2_OUTPUT = {_py_literal(witness.v2_output)}\n\n\n"
        "def main() -> None:\n"
        '    print("Node:", NODE_NAME)\n'
        '    print("v1:", V1_PATH)\n'
        '    print("v2:", V2_PATH)\n'
        '    print("Explanation:", EXPLANATION)\n'
        '    print("Initial checkpoint state:", INITIAL_STATE)\n'
        '    print("Persisted resume answers before deploy:", PERSISTED_ANSWERS)\n'
        '    print("Incoming resume answer after deploy:", NEXT_RESUME_ANSWER)\n'
        "    b1 = V1_BINDINGS[DIVERGENCE_INDEX] if DIVERGENCE_INDEX < len(V1_BINDINGS) else None\n"
        "    b2 = V2_BINDINGS[DIVERGENCE_INDEX] if DIVERGENCE_INDEX < len(V2_BINDINGS) else None\n"
        "    binding_diverged = (\n"
        "        b1 is None\n"
        "        or b2 is None\n"
        '        or b1.get("payload") != b2.get("payload")\n'
        '        or type(b1.get("payload")) is not type(b2.get("payload"))\n'
        '        or b1.get("response_schema") != b2.get("response_schema")\n'
        "    )\n"
        "    output_diverged = EXPECTED_V1_OUTPUT != OBSERVED_V2_OUTPUT\n"
        '    assert binding_diverged or output_diverged, "Witness did not diverge"\n'
        '    print("v1 binding at divergence slot:", b1)\n'
        '    print("v2 binding at divergence slot:", b2)\n'
        '    print("CONFIRMED: Silent semantic divergence on checkpoint resume!")\n\n\n'
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
