# PraisonAI Browser

Browser automation for [PraisonAI](https://github.com/mervinpraison/PraisonAI) — Chrome extension bridge, CDP/hybrid agents, and Playwright automation as a standalone package or part of the full `praisonai` stack.

## Install

```bash
pip install "praisonai-browser[all]"

# Or via the umbrella product
pip install "praisonai[browser]"
```

## Quickstart

```bash
praisonai-browser start --port 8765
praisonai-browser run "Search for AI news on Google"
praisonai-browser doctor
```

With the full stack: `praisonai browser start`, `praisonai browser run "..."`.

## Extension role registration

Sockets without an `Origin` header (CLI, or a Chrome MV3 offscreen document) are treated as CLI clients by default. An extension context that omits `Origin` should send `{"type": "register", "client": "extension"}` right after connecting so the bridge routes `start_automation` to it.

## Extension compatibility

An extension can also state what it supports:

```json
{"type": "register", "client": "extension", "protocol": 1, "version": "1.4.0", "commands": ["start_automation"]}
```

| Field | Type |
|-------|------|
| `protocol` | integer, the bridge protocol the extension speaks (this bridge: `1`) |
| `version` | string, at most 32 printable characters, shown in `/health` |
| `commands` | list of at most 50 strings of at most 64 characters; must include `start_automation` |

All three are optional, and values of the wrong type or size are ignored. An extension that sends `protocol` must send `commands` too, otherwise it counts as `incompatible`. When `protocol` was sent, the `registered` reply has the bridge's own `protocol` and the resulting `compatibility`. `/health` lists `version`, `protocol` and `compatibility` of each extension under `extensions`.

`praisonai-browser doctor extension` shows one of four states:

| State | Meaning | Goals |
|-------|---------|-------|
| `none` | No extension is connected | Not sent |
| `incompatible` | Another `protocol`, or a required command is missing | Refused with the code `EXTENSION_INCOMPATIBLE` |
| `unverified` | The extension sent no `protocol` (older extensions) | Sent |
| `compatible` | Same `protocol` and all required commands | Sent |

With several extensions, the best state counts. `launch --engine auto` uses the extension when it is `compatible` or `unverified`; otherwise, or when the run through the extension fails, it prints the reason and uses CDP. `launch --engine extension` waits up to 30 seconds for such an extension, then stops with an error.

## Stack

```
praisonaiagents  (browser protocols)
   └── praisonai-browser  (this package)
        └── praisonai     (wrapper shims: praisonai.browser.*)
```

Old import paths (`praisonai.browser`, `python -m praisonai.browser.server`) keep working via wrapper shims.

Boundary details: `src/praisonai/tests/PRAISONAI_BROWSER_MANIFEST.md`.
