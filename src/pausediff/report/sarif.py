"""SARIF 2.1.0 serializer for PauseDiff diff and lint reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import quote

from pausediff.models import DiffReport, LintReport, Severity

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"


def _sarif_level(sev: Severity) -> str:
    if sev in (Severity.CRITICAL, Severity.HIGH):
        return "error"
    if sev == Severity.MEDIUM:
        return "warning"
    return "note"


def _to_sarif_uri(file_path: str) -> str:
    p = Path(file_path)
    if p.is_absolute():
        return p.as_uri()
    return quote(file_path.replace("\\", "/"), safe="/:@-._~")


def diff_report_to_sarif(report: DiffReport, *, tool_version: str = "0.1.0") -> dict[str, Any]:
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in report.findings:
        rid = f.kind.value
        if rid not in rules_map:
            rules_map[rid] = {"id": rid, "shortDescription": {"text": rid}}

        # P1-19: Attribute primary location to v2 when line_v2 exists, else v1; attach v1 as relatedLocation when both exist!
        if f.line_v2 is not None:
            primary_uri = _to_sarif_uri(report.v2_path)
            primary_line = f.line_v2
        else:
            primary_uri = _to_sarif_uri(report.v1_path)
            primary_line = f.line_v1 or 1

        entry: dict[str, Any] = {
            "ruleId": rid,
            "level": _sarif_level(f.severity),
            "message": {"text": f"{f.message} Fix: {f.recommendation}"},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": primary_uri},
                        "region": {"startLine": primary_line, "startColumn": 1},
                    }
                }
            ],
        }
        if f.line_v1 is not None and f.line_v2 is not None:
            entry["relatedLocations"] = [
                {
                    "id": 1,
                    "message": {"text": "Corresponding v1 workflow location"},
                    "physicalLocation": {
                        "artifactLocation": {"uri": _to_sarif_uri(report.v1_path)},
                        "region": {"startLine": f.line_v1, "startColumn": 1},
                    },
                }
            ]
        results.append(entry)

    notifications: list[dict[str, Any]] = [
        {"level": "error", "message": {"text": err}} for err in report.input_errors
    ] + [{"level": "warning", "message": {"text": r}} for r in report.unknown_reasons]

    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "columnKind": "unicodeCodePoints",
                "tool": {
                    "driver": {
                        "name": "pausediff",
                        "version": tool_version,
                        "informationUri": "https://github.com/krishna-bairagi/pausediff",
                        "rules": list(rules_map.values()),
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": (
                            len(report.input_errors) == 0 and len(report.unknown_reasons) == 0
                        ),
                        "toolExecutionNotifications": notifications,
                    }
                ],
                "results": results,
            }
        ],
    }


def lint_report_to_sarif(report: LintReport, *, tool_version: str = "0.1.0") -> dict[str, Any]:
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in report.findings:
        rid = f.rule_id.value
        if rid not in rules_map:
            rules_map[rid] = {
                "id": rid,
                "name": f.rule_id.name,
                "shortDescription": {"text": f.message},
            }
        results.append(
            {
                "ruleId": rid,
                "level": _sarif_level(f.severity),
                "message": {"text": f"{f.message} Fix: {f.suggestion}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": _to_sarif_uri(f.file_path)},
                            "region": {"startLine": f.line, "startColumn": f.column + 1},
                        }
                    }
                ],
            }
        )

    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "columnKind": "unicodeCodePoints",
                "tool": {
                    "driver": {
                        "name": "pausediff",
                        "version": tool_version,
                        "informationUri": "https://github.com/krishna-bairagi/pausediff",
                        "rules": list(rules_map.values()),
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": len(report.parse_errors) == 0,
                        "toolExecutionNotifications": [
                            {"level": "error", "message": {"text": err}}
                            for err in report.parse_errors
                        ],
                    }
                ],
                "results": results,
            }
        ],
    }
