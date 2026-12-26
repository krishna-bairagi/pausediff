# Security Policy

## Security Boundaries

- `pausediff diff`, `pausediff lint`, and `pausediff check` **never** import, execute, or evaluate target Python source files; they read raw bytes and call `ast.parse` exclusively.
- `pausediff scan` opens SQLite checkpoint stores strictly read-only (`file:<uri>?mode=ro`, `uri=True`) and uses a safe pure-Python `msgpack` decoder with **zero `pickle.loads` execution**. Any `pickle` or unrecognized codec fails closed as `UNKNOWN`.
- All HTML reports escape every dynamic string via `html.escape` and embed zero external CDN links.
- All CLI file writes use atomic temp-file replacement (`0o644` for new files) and refuse to overwrite input files or colliding output targets.

## Reporting a Vulnerability

Please report security issues via GitHub Security Advisories or private maintainer contact rather than posting active exploits publicly.
