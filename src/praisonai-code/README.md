# praisonai-code

Agentic terminal CLI for PraisonAI — the terminal-native agent product
(`run`, `chat`, `code`, warm runtime, CLI backends) extracted from the
`praisonai` wrapper.

**Analogues:** opencode, codex, gemini-cli.

## Status

**C0–C5 complete.** C6 integration gate verified — see
`src/praisonai/tests/C6_VERIFICATION.md`.

| Step | Scope | Status |
|------|-------|--------|
| C0 | Scaffold | Done |
| C1 | `runtime/` + `cli_backends/` | Done |
| C2 | `interactive/`, `execution/`, `ui/`, `output/`, `state/` | Done |
| C3 | Agentic commands | Done |
| C4 | Agentic features | Done |
| C5 | `main.py`, `app.py`, config/session/utils + shims | Done |
| C6 | Integration gate + sign-off | Done |
| C7 | Hot-path standalone (agentic CLI without wrapper import) | Done |

- `praisonai_code.runtime` — warm local runtime (daemon + thin client).
- `praisonai_code.cli_backends` — CLI backend implementations (e.g. Claude Code).
- `praisonai_code.llm` — endpoint resolution, credentials, model catalogue.
- `praisonai_code.tool_resolver` — YAML tool name resolution.

See `src/praisonai/tests/C7_VERIFICATION.md` for the hot-path sign-off checklist.

## Dependency rules

```
praisonai (main)  →  depends on  praisonai-code
praisonai-code    →  depends on  praisonaiagents (core SDK)
```

`praisonai-code` also pulls in its own third-party runtime deps (rich, typer,
click, textual, PyYAML, python-dotenv, litellm, mcp, pydantic — see
`pyproject.toml`). The rules above govern the **inter-package** direction.

> **C7 (hot path complete):** Standalone `pip install praisonai-code` supports
> core agentic terminal commands without importing the wrapper on the hot path.
> Approval backends resolve locally via
> `praisonai_code.cli.features._approval_bridge` (channel bots delegate to the
> wrapper). Optional features (observability sinks, framework adapters,
> bots/gateway) remain wrapper-only via `praisonai_code._wrapper_bridge`.

### Standalone limits (`pip install praisonai-code` only)

The terminal-native commands (`run`, `chat`, `code`, `doctor`, `daemon`) live in
`praisonai_code.cli.commands.*` and resolve via `LazyCommandGroup` without
importing the wrapper. Only commands in `_WRAPPER_RESIDENT_COMMANDS` (see
`praisonai_code/cli/app.py`) require `pip install praisonai`.

| Command | Works standalone? | Notes |
|---------|-------------------|-------|
| `praisonai-code --version` | Yes | |
| `run --help`, `config`, `doctor` | Yes | |
| `run --output actions "…"` | Yes | In-process `Agent` (structured events). `run` modes: `silent` (default), `plain`, `actions`, `verbose`, `json`, `stream`, `stream-json` |
| `run --output json/stream/stream-json "…"` | Yes | In-process `Agent`. `json` prints one single-line `{result, status}` envelope on stdout for every outcome (ok, failed, blocked, truncated); `stream` prints the answer; `stream-json` activates NDJSON events on stdout |
| `run "…"` (default) | Yes | Standalone renders in-process (human-readable text, exit-code contract as `--output actions`); delegates to the wrapper's `handle_direct_prompt` when it is installed. `--image` still needs `praisonai` |
| `run --output plain/verbose/silent "…"` | Yes | Same in-process text render when standalone; wrapper delegation when installed |
| `chat --output plain "…"` | Yes | One-shot; interactive REPL also in code package. `chat` modes: `actions` (default), `plain`, `verbose`, `json`, `silent` |
| `code --help` | Yes | Full code assistant command registered |
| `daemon start` (foreground) | Yes | |
| `daemon start --background` | Yes | Spawns `python -m praisonai_code.runtime` |
| `batch`, `docs`, `langfuse`, `flow`, `n8n`, `train`, … | No | `_WRAPPER_RESIDENT_COMMANDS` — needs `pip install praisonai` |
| `bot`, `gateway`, `pairing`, … | No | Needs `praisonai` bot package |

**Known limitations:**
- `praisonai-code --help` may crash on Windows (cp1252) due to emoji in command
  descriptions — tracked separately.
- Piped stdin (`file | run`) is not yet supported on Windows.

For bots, gateway, batch, observability sinks, and the wrapper-resident commands
above, install the full wrapper: `pip install praisonai`.

Completed C7 steps:
- `praisonai_code._registry` — alias of the core plugin registry (no wrapper import)
- `praisonai_code._version` / `runtime/descriptor.py` — version from `praisonai-code`
- `praisonai_code.__main__` + `praisonai-code` console script — standalone entry
- `praisonai_code._logging` — CLI logging without wrapper dependency
- `praisonai_code.llm.*` — env, credentials, catalogue, config
- `praisonai_code._framework_availability`, `_safe_loader`, `tool_resolver` — execution helpers
- Namespace cleanup — `praisonai_code.cli.features.*` local imports on agentic path

Backward compatibility is preserved via PEP 562 shims at the old
`praisonai.*` import paths, so `pip install praisonai` and
`from praisonai.cli.main import PraisonAI` keep working unchanged.

## Install

**Recommended (includes wrapper + bots/gateway):**

```bash
pip install praisonai
```

**Standalone code package (agentic CLI only):**

```bash
pip install praisonai-code
praisonai-code --version
python -m praisonai_code --help
```

**Development / monorepo:**

```bash
pip install -e src/praisonai-agents
pip install -e src/praisonai-code
pip install -e src/praisonai
python -c "import praisonai_code; print(praisonai_code.__version__)"
```

**PyPI:** Published as `praisonai-code` after `praisonaiagents` in the
three-package release order (see `pypi-release.yml`).

## Shell execution (`PRAISON_SHELL`)

`execute_command` runs argv directly (`shell=False`) as a prompt-injection
defence. Shell operators — `&&`, `||`, `|`, `>`, `>>`, `;`, `` ` ``, `$(` — are
therefore **not** interpreted, and a command containing one is refused rather
than run with the operator silently dropped. (Dropping it and returning exit 0
gives the model nothing to correct on; a redirect that creates no file must not
report success.)

| `PRAISON_SHELL` | Behaviour |
|---|---|
| unset / `off` (default) | Shell syntax is refused with an explanation. Plain commands run as before. |
| `sandboxed` | A real `/bin/sh -c` runs inside OS-native containment — Seatbelt (`sandbox-exec`) on macOS, bubblewrap on Linux — restricted to the workspace plus the temp dir, network denied. On Windows: `cmd.exe` inside Microsoft MXC, see below. |
| `unsafe` | A real `/bin/sh -c` with no containment. Opt-in only; never used as a fallback. |

`sandboxed` mode **measures** enforcement before trusting it: it runs a probe
child that tries to write outside the writable set, and refuses to run at all
if that write succeeds. It never degrades quietly to an uncontained shell.
Approval is unchanged — the real-shell path is gated by the same
`require_approval(risk_level="critical")` guard, under the same
`execute_command` tool identity.

### Windows (MXC)

On Windows, `sandboxed` refuses every command until you also turn on
[Microsoft MXC](https://github.com/microsoft/mxc). Install it from its
[releases](https://github.com/microsoft/mxc/releases) (`mxc-release-binaries.zip`)
or the npm package `@microsoft/mxc-sdk`, then set:

```powershell
$env:PRAISON_SHELL = "sandboxed"
$env:PRAISONAI_ALLOW_MXC = "1"
$env:MXC_BIN_DIR = "C:\tools\mxc\bin"   # holds x64\wxc-exec.exe; PATH is not searched
```

- **Telemetry:** official MXC builds send
  [required telemetry](https://github.com/microsoft/mxc/blob/main/docs/telemetry.md)
  that cannot be turned off. That is why MXC is a separate choice, off by default:
  `PRAISON_SHELL=sandboxed` alone never starts it, and a project `.env` cannot turn it on.
- **Windows version:** Windows 11 build 26100.9278 (24H2), 26200.9278 (25H2),
  26300.9550 (26H2), 28000.2804 (26H1) or later. On older versions, or when
  `wxc-exec.exe` is missing, commands are refused. They never run unprotected.
- Commands run in `cmd.exe`, so line breaks, `` ` ``, `$(`, and `;` or single quotes outside
  double quotes are refused: use `&&` and double quotes. What `cmd.exe` itself prints, such as
  `echo` and `dir`, loses characters that its code page lacks.
- With MXC on, PraisonAI does not start programs from the current folder
  by name alone, because a command could have left them there: write `.\tool.exe`.
- Keep MXC outside the workspace and the temp dir. A workspace is refused when its path
  goes through a link in a writable folder, or when a hidden credential folder sits
  deeper inside it: a home folder with `.config\gcloud`, for example.

## Session commands

| Command | Does |
|---|---|
| `/compact [strategy]` | Compact the conversation context (frees tokens). Runs automatically at a turn boundary when the session nears the model's budget. |
| `/compact-display` (`/dense`) | Toggle compact *output* rendering — the old meaning of `/compact`. |
| `/map [path]` | Ranked repository map (tree-sitter symbol extraction). |
| `/git-status`, `/git-diff`, `/git-log [n]`, `/git-commit [msg]`, `/git-undo` | Git from inside the session. `/git-commit` generates a message from the staged diff when none is given. |

MCP servers declared under `mcp.servers` in project config are loaded into the
code session's tool set. Disable with `PRAISON_TOOLS_DISABLE=mcp`.

**Trust gate.** Project-declared **local (stdio)** MCP servers spawn a
subprocess on the host, so a cloned repository could run a repo-controlled
script the moment the session opens. They are therefore **not** started
automatically: set `PRAISONAI_MCP_TRUST=1` to allow the current workspace to
start its local MCP subprocesses. Remote (URL) servers spawn no local process
and are unaffected. Config is resolved from the selected `--workspace`, not the
process working directory.
