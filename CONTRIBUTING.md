# Contributing to `pausediff`

Thank you for contributing to `pausediff`!

## Local Verification

```bash
uv sync --all-extras
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run pausediff demo
uv run pausediff bench
```

## Engineering Invariants

1. **Zero code execution on analyzed workflows:** Never import, `eval`, or `exec` user workflow modules inside `src/pausediff/`.
2. **Zero `pickle` deserialization:** Checkpoint scanners open SQLite DBs strictly read-only (`mode=ro`) and decode only safe `msgpack` / `json` payloads; unsafe or unknown codecs fail closed to `UNKNOWN`.
3. **Three-valued epistemic honesty (`SAFE` / `UNSAFE` / `UNKNOWN`):** Any dynamic/unmodeled construct upstream of an `interrupt()` or `@task` must return `UNKNOWN`, never `SAFE`.
4. **Real runtime-oracle backing:** Every compatibility detector must be validated against real `langgraph` + `SqliteSaver` fixtures in `tests/test_langgraph_runtime_oracle.py`.
5. **Pure-Python core wheel:** `src/pausediff/` must never require `pytest` or `langgraph` at runtime.
