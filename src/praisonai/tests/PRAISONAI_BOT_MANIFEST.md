# praisonai-bot Boundary Manifest (C9 — implemented)

> **Status:** Implemented in C9. PyPI package `praisonai-bot` (currently 0.0.6+). Wrapper shims preserve `praisonai.bots.*` / `praisonai.gateway.*` imports.

## Four-tier stack

```
praisonaiagents → praisonai-code + praisonai-bot → praisonai (wrapper)
```

## Two daemon concepts (do not merge)

| Name | Location | Purpose |
|------|----------|---------|
| `praisonai daemon` | `praisonai_code/cli/commands/daemon.py` | Warm runtime (code tier) |
| `praisonai-bot` OS service | `praisonai_bot/daemon/{systemd,launchd,windows}.py` | Bot/gateway systemd unit |

## Owned by `praisonai-bot` (`praisonai_bot/`)

### Runtime

| Path | Notes |
|------|-------|
| `praisonai_bot/bots/*` | Platform adapters, BotOS, registry |
| `praisonai_bot/gateway/*` | WebSocket gateway, pairing, push |
| `praisonai_bot/daemon/*` | OS service generators |
| `praisonai_bot/integration/*` | gateway_host, host_app, kanban_bridge |
| `praisonai_bot/kanban/*` | SQLite store for kanban dispatcher |
| `praisonai_bot/claw/*` | Claw default app |
| `praisonai_bot/tools/audio.py` | Telegram STT/TTS |
| `praisonai_bot/scheduler/*` | Gateway scheduled-job tick (`ScheduledAgentExecutor`) |

### CLI

| Path | Notes |
|------|-------|
| `praisonai_bot/cli/commands/*` | bot, gateway, pairing, identity, onboard, kanban, claw, mint_link |
| `praisonai_bot/cli/features/*` | gateway, bots_cli, onboard, approval, recipe_gateway |

Console script: `praisonai-bot`

## Companion infra (package-adjacent — not PyPI)

Gateway Kubernetes packaging lives under `src/praisonai-bot/praisonai_bot/infra/`, inside the wheel.

| Path | Notes |
|------|-------|
| [`../../praisonai-bot/praisonai_bot/infra/helm/praisonai-gateway/`](../../praisonai-bot/praisonai_bot/infra/helm/praisonai-gateway/) | Helm chart for gateway WebSocket + REST (port 8765); uses GHCR `ghcr.io/mervinpraison/praisonai` image |
| Install | `helm install praisonai-gateway ./src/praisonai-bot/praisonai_bot/infra/helm/praisonai-gateway` from a git checkout |
| Runtime | `praisonai gateway start --host 0.0.0.0` (wrapper image) or `praisonai-bot gateway start` (bot-only image) |
| Python imports | **None** — chart is not imported by `praisonai_bot` code |

Orchestration cross-links: [`PRAISONAI_DEPLOY_MANIFEST.md`](PRAISONAI_DEPLOY_MANIFEST.md) (C14) documents `praisonai deploy helm --chart gateway`.

## Wrapper shims (backward compat)

| Shim | Target |
|------|--------|
| `praisonai.bots` | `alias_package` → `praisonai_bot.bots` |
| `praisonai.gateway` | `alias_package` → `praisonai_bot.gateway` |
| `praisonai.daemon` | `alias_package` → `praisonai_bot.daemon` |
| `praisonai.cli.commands.{bot,gateway,...}` | `sys.modules` → `praisonai_bot.cli.commands.*` |
| `praisonai.scheduler.executor` | Re-export → `praisonai_bot.scheduler.executor` |

## Stays in `praisonaiagents` (protocols only)

| Module | Location |
|--------|----------|
| `BotOSProtocol`, `BotProtocol` | `praisonaiagents/bots/protocols.py` |
| `GatewayProtocol`, `GatewayConfig` | `praisonaiagents/gateway/` |
| `BotGatewayFacadeProtocol` | `praisonaiagents/cli/protocols.py` |

## Stays in `praisonai-code`

- `cli/commands/daemon.py` (warm runtime)
- Doctor checks via `_bot_bridge`
- `_BOT_RESIDENT_COMMANDS` routing to `praisonai_bot.cli.commands.*`
- `serve gateway` / `serve ui-gateway` / `serve recipe` bridges to bot package

## Stays in `praisonai` wrapper

- `cli/commands/dashboard.py` (unified flow+claw+ui launcher)
- `cli/features/serve.py` (HTTP agents/mcp/a2a serve — not gateway recipe)
- `scheduler/run_policy.py` (optional safety gate for unattended runs)
- `jobs/*` (async runs API — lazy `praisonai` + recipe deps; UI bridge only)
- Framework adapters (deploy extracted to `praisonai-deploy` in C14)

## Install matrix

| Install | Bots/Gateway |
|---------|--------------|
| `pip install praisonaiagents` | Protocols only |
| `pip install praisonai-bot` | Standalone gateway + Telegram polling (`praisonai-bot gateway start`); `[bot]` adds Discord, Slack and Telegram webhooks |
| `pip install praisonai` | Full stack via dep + shims |
| `pip install praisonai[bot]` | Alias → `praisonai-bot[bot]` |

## Publish order

`praisonaiagents` → tier-2 packages → `praisonai-sandbox` → `praisonai-deploy` → `praisonai`

See `src/praisonai/scripts/publish_all.py` and `.github/workflows/pypi-release.yml`.
