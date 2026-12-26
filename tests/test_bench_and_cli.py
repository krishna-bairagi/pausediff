"""Integration tests for 28-case PauseDiffBench, CLI commands, HTML/SARIF, and wheel cleanliness."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from typer.testing import CliRunner

from pausediff.bench.suite import run_benchmark
from pausediff.cli import app
from pausediff.diff.automata import diff_workflow_sources
from pausediff.report.html_report import render_diff_html

runner = CliRunner()


def test_pausediff_bench_28_cases_100_percent_accuracy() -> None:
    summary = run_benchmark()
    assert summary.total_cases == 28
    assert summary.passed_cases == 28
    assert summary.recall == 1.0
    assert summary.false_positive_rate == 0.0
    assert summary.unknown_accurate == 3
    assert summary.exact_set_accuracy == 1.0


def test_cli_demo_bench_diff_scan_check_and_overwrite_guards(tmp_path: Path) -> None:
    # 1. demo
    res_demo = runner.invoke(app, ["demo"])
    assert res_demo.exit_code == 0, res_demo.output
    assert "ANSWER_REBOUND" in res_demo.output

    # 2. bench --json-out
    bench_json = tmp_path / "bench.json"
    res_bench = runner.invoke(app, ["bench", "--json-out", str(bench_json)])
    assert res_bench.exit_code == 0, res_bench.output
    assert json.loads(bench_json.read_text(encoding="utf-8"))["passed_cases"] == 28

    # 3. diff (UNSAFE exit 1 + JSON/SARIF/HTML/repro outputs)
    v1 = tmp_path / "v1.py"
    v2 = tmp_path / "v2.py"
    base = (
        "from typing import TypedDict\n"
        "from langgraph.graph import StateGraph\n"
        "from langgraph.types import interrupt\n"
        "class State(TypedDict):\n    refunds: list[dict]\n    decisions: list[dict]\n"
        "def review(state: State) -> dict:\n"
        "    out = []\n"
        "    for r in state['refunds']:\n"
        "        ok = interrupt({'id': r['id'], 'amount': r['amount']})\n"
        "        out.append({'id': r['id'], 'ok': ok})\n"
        "    return {'decisions': out}\n"
        "g = StateGraph(State)\ng.add_node('review', review)\n"
    )
    v1.write_text(base, encoding="utf-8")
    v2.write_text(
        base.replace(
            "for r in state['refunds']:",
            "for r in sorted(state['refunds'], key=lambda r: -r['amount']):",
        ),
        encoding="utf-8",
    )

    diff_json = tmp_path / "diff.json"
    diff_sarif = tmp_path / "diff.sarif"
    diff_html = tmp_path / "diff.html"
    diff_repro = tmp_path / "repro.py"
    res_diff = runner.invoke(
        app,
        [
            "diff",
            str(v1),
            str(v2),
            "--json-out",
            str(diff_json),
            "--sarif-out",
            str(diff_sarif),
            "--html-out",
            str(diff_html),
            "--repro-out",
            str(diff_repro),
        ],
    )
    assert res_diff.exit_code == 1
    assert json.loads(diff_json.read_text(encoding="utf-8"))["verdict"] == "UNSAFE"
    assert json.loads(diff_sarif.read_text(encoding="utf-8"))["version"] == "2.1.0"
    html_text = diff_html.read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text
    assert diff_repro.is_file()

    # Overwrite protection refuses to clobber v1 or v2
    assert runner.invoke(app, ["diff", str(v1), str(v2), "--json-out", str(v1)]).exit_code != 0
    assert v1.read_text(encoding="utf-8") == base

    # 4. strict-unknown exit code 3
    v_unk = tmp_path / "v_unk.py"
    v_unk.write_text(
        "from langgraph.graph import StateGraph\n"
        "from langgraph.types import interrupt\n"
        "def n(state):\n    x = opaque_ext(state)\n    interrupt(x)\n"
        "g = StateGraph(dict)\ng.add_node('n', n)\n",
        encoding="utf-8",
    )
    assert runner.invoke(app, ["diff", str(v_unk), str(v_unk), "--strict-unknown"]).exit_code == 3
    assert runner.invoke(app, ["diff", str(v_unk), str(v_unk)]).exit_code == 0

    # 5. directory check overwrite guard & non-empty requirement
    proj = tmp_path / "proj"
    proj.mkdir()
    bad_file = proj / "bad.py"
    bad_file.write_text(
        "import uuid\ndef n(s):\n    u = uuid.uuid4()\n    interrupt(u)\n", encoding="utf-8"
    )
    assert runner.invoke(app, ["check", str(proj), "--sarif-out", str(bad_file)]).exit_code != 0
    assert runner.invoke(app, ["check", str(proj), "--max-findings", "0"]).exit_code == 1
    assert runner.invoke(app, ["check", str(proj), "--max-findings", "1"]).exit_code == 0


def test_html_xss_escape_and_zero_pytest_or_langgraph_required_in_src() -> None:
    rep = diff_workflow_sources(
        "def f(s): return {}",
        "def f(s): return {}",
        v1_path="<script>alert(1)</script>",
        v2_path="v2.py",
    )
    html_out = render_diff_html(rep)
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    # Core runtime src/pausediff MUST NOT import pytest or langgraph (pure Python core!)
    src_root = Path(__file__).resolve().parent.parent / "src" / "pausediff"
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_bytes(), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("pytest", "langgraph")), (
                        f"Forbidden import {alias.name} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("pytest", "langgraph")), (
                    f"Forbidden import {mod} in {py_file}"
                )
