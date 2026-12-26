# Agent Instructions

## Project guidelines

Follow conventions, preserve public behavior and test affected entry points thoroughly. Use the routing table and [ARCHITECTURE.md](ARCHITECTURE.md) §2 for dependency direction. Keep core light and protocol-driven. Reject scope creep in triage, design and review. Match the API to a framework need or user goal. Prefer existing `instructions`, `backstory`, `tools`, `hooks` and `memory`. New surface requires a real consumer and distinct benefit. Preserve legacy `praisonai.*` imports and CLI entry points using the [Python SDK guide](src/praisonai-agents/AGENTS.md) §2.3 and the [shim helpers](src/praisonai/praisonai/cli/_shim.py).

## Issue and PR routing

Read the [Python SDK guide](src/praisonai-agents/AGENTS.md) for Python changes. Read the linked manifest for cross-package work. Test from the listed directory and check wrapper compatibility for legacy paths. See the SDK guide §9 for test isolation and live tests.

| Area | Source | Package guidance and validation |
|------|--------|---------------------------------|
| Python core SDK and protocols (`praisonaiagents`) | [src/praisonai-agents/](src/praisonai-agents/) | `pytest tests/unit/` |
| Wrapper, classic CLI, integrations, serve and dashboard (`praisonai`) | [src/praisonai/](src/praisonai/) | `pytest tests/unit/` or the affected suites |
| Agentic terminal CLI and OpenShip runtime (`praisonai-code`) | [src/praisonai-code/](src/praisonai-code/) | Python SDK guide §2.3 and `pytest tests/unit/` |
| Bots and gateway (`praisonai-bot`) | [src/praisonai-bot/](src/praisonai-bot/) | Python SDK guide §12, [C9 manifest](src/praisonai/tests/PRAISONAI_BOT_MANIFEST.md), `pytest tests/unit/` |
| Fine-tuning and agent training (`praisonai-train`) | [src/praisonai-train/](src/praisonai-train/) | [C10 manifest](src/praisonai/tests/PRAISONAI_TRAIN_MANIFEST.md), `pytest tests/unit/` |
| Browser automation (`praisonai-browser`) | [src/praisonai-browser/](src/praisonai-browser/) | [C11 manifest](src/praisonai/tests/PRAISONAI_BROWSER_MANIFEST.md), `pytest tests/browser/` |
| MCP server host (`praisonai-mcp`) | [src/praisonai-mcp/](src/praisonai-mcp/) | [C12 manifest](src/praisonai/tests/PRAISONAI_MCP_MANIFEST.md), `pytest tests/unit/ tests/mcp_server/` |
| Sandbox backends (`praisonai-sandbox`) | [src/praisonai-sandbox/](src/praisonai-sandbox/) | [C13 manifest](src/praisonai/tests/PRAISONAI_SANDBOX_MANIFEST.md), `pytest tests/ -m 'not network and not local_service'` |
| Deployment (`praisonai-deploy`) | [src/praisonai-deploy/](src/praisonai-deploy/) | [C14 manifest](src/praisonai/tests/PRAISONAI_DEPLOY_MANIFEST.md), `pytest tests/ -m 'not network and not local_service'` |
| TypeScript and JavaScript SDK (npm `praisonai`) | [src/praisonai-ts/](src/praisonai-ts/) | [TypeScript SDK guide](src/praisonai-ts/AGENTS.md), `npm run build && npx tsc -p tsconfig.test.json && npm test` |
| Rust SDK and CLI | [src/praisonai-rust/](src/praisonai-rust/) | [Rust SDK guide](src/praisonai-rust/AGENTS.md), `cargo test --workspace` |
| Desktop app | [src/praisonai-desktop/](src/praisonai-desktop/) | [Desktop CI](.github/workflows/desktop.yml) and [release checks](.github/workflows/desktop-release.yml) |
| Mobile app | [src/praisonai-mobile/](src/praisonai-mobile/) | [Mobile CI](.github/workflows/mobile.yml), including the TypeScript SDK build used by the app |
| Agent-callable tools and new vendor `*_tools.py` | [PraisonAI-Tools](https://github.com/MervinPraison/PraisonAI-Tools) | Add new vendor tools in PraisonAI-Tools. Existing core tools are legacy. Run repo tests. |
| Lifecycle plugins and optional sandbox extensions | [PraisonAI-Plugins](https://github.com/MervinPraison/PraisonAI-Plugins) | Use `praisonai.plugins` for lifecycle hooks and `praisonai.sandbox` for optional sandbox backends. See the Python SDK guide §6.2 and run the plugin repo tests. |
| Remote MCP connector presets | [PraisonAI-Connectors](https://github.com/MervinPraison/PraisonAI-Connectors) | Author endpoint manifests there. Sync a checked snapshot into `praisonai-mcp`, which owns configuration, transport, and native authentication. |
| Portable Agent Skills content | [PraisonAI-Skills](https://github.com/MervinPraison/PraisonAI-Skills) | Author and validate `SKILL.md` folders there. Core owns discovery and validation. `praisonai-code` owns the skills CLI. |
| Documentation | [PraisonAIDocs](https://github.com/MervinPraison/PraisonAIDocs) | `nav-check` |

For TS/JS issues and PRs, always read the TypeScript SDK guide. Implement fixes in this monorepo. The **Sync to praisonai-js** workflow updates the [npm mirror](https://github.com/MervinPraison/praisonai-js) from here. Include Mobile CI when changing SDK exports consumed by the app.

## Reviewing a pull request

Follow the [PR maintenance runbook](.github/PR_MAINTENANCE.md). Use trusted `main` policy, read the full diff and applicable guides, and record the reviewed SHA. Grade SDK value and readiness separately. Strong means material, evidenced user or framework benefit in the owning package. Marginal means limited benefit or evidence. Insufficient means duplication, unjustified surface or wrong ownership. Trace APIs, dependencies, entry points and shared protocols to consumers and legacy paths. Cite findings with file and line references. Record test results, including failures, and unavailable checks. A green shard covers only the tests it runs. Keep review-only requests read-only. Apply or push fixes only when asked.

The [Claude Assistant workflow](.github/workflows/claude.yml) runs read-only triage for first-time external issues (`NONE`) using the guides from `main`. Issues from `OWNER`, `MEMBER`, `COLLABORATOR` or `CONTRIBUTOR`, or owner-labeled `claude`, run `fix-issue` and open a ready PR. Same-repo ready PRs to `main` run read-only `review-pr`. For ready PRs from forks a [timer](.github/workflows/claude-fork-reviews.yml) starts the same review every 30 minutes, at most 5 at a time, 30 a day and 6 per author (`vars.CLAUDE_MAX_DAILY_FORK_REVIEWS`, `vars.CLAUDE_MAX_DAILY_FORK_REVIEWS_PER_AUTHOR`, 0 switches it off). No job may check out or run a fork's code. Owner `@claude` comments run `fix-pr` on open same-repo PR branches. Owners can dispatch `triage-issue`, `review-pr`, `fix-issue` or `fix-pr` from `main`. Supply a `validation` command for affected package tests, or let PR CI run. UTC daily defaults are 500 issue runs and 500 reviews (`vars.CLAUDE_MAX_DAILY_RUNS`, `vars.CLAUDE_MAX_DAILY_PR_REVIEWS`). Earlier active PR runs reserve review slots. A completed run counts once if `Run Claude` started. Manual dispatch and owner `@claude` bypass the cap.

## Before you build

Check these before writing code. If a check fails, move the code or drop the change.

- **Package and tier.** Use the routing table above. Tier 1 `praisonaiagents` holds protocols, hooks, base classes and light adapters only. Heavy code goes to a Tier 2 package or the wrapper.
- **Dependency direction.** Tier 2 packages depend only on `praisonaiagents`, never on the `praisonai` wrapper or on each other. Reach another tier through a lazy `_*_bridge` module. `src/praisonai/tests/unit/test_tier_dependencies.py` enforces this.
- **Reuse before adding.** Does an Agent parameter, config object, hook or tool already do it? Then do not add a parameter, module or export.
- **New extension point.** Write the `XProtocol` in that module's `protocols.py` first, then the adapters.
- **New Agent parameter.** Resolve it in `config/agent_init.py` (`resolve_agent_<param>`), using `False` / `True` / `XConfig`.
- **Imports.** No optional dependency at module level, and nothing heavy in `__init__.py`.
- **Speed.** For changes to `Agent.__init__` or `config/agent_init.py`, run `benchmarks/simple_benchmark.py` and `benchmarks/import_time.py` before and after. Neither may get slower.

## Pull request rules

- Base every PR on `main`. Never base a PR on another PR's branch: a child merged into a parent branch does not reach `main`.
- Keep PRs small and independently testable. Aim for at most 5 non-test files and fewer than 100 non-test lines added or removed in total.
- PRs that edit the same lines (for example one sorted import) go in one PR or land one at a time.
- Maintainers verify checks and reviews for the current head SHA before merging. Open as a draft to hold a PR for human review.
- Before merging several PRs together, merge them in a scratch worktree and run every touched test file; two green PRs can break `main` together.
- No feature is removed without a deprecation cycle. Prefer delegate, shim or alias.
- Guard and ratchet tests (`tests/unit/named_loggers/`, `test_silent_except_ratchet.py`, `tests/unit/contract/`, `tests/unit/security/`, `tools/test_outbound_fetch_guard.py`, `test_tier_dependencies.py`) encode decisions. Fix the code, not the guard.
- When editing this guide, run the [rules budget test](src/praisonai-agents/tests/unit/memory/test_repository_guide.py).

## Security

- Report and discuss vulnerabilities only through the private advisories in [SECURITY.md](SECURITY.md). Do not describe an unfixed vulnerability in a public issue, PR title, PR body or commit message; use a neutral title.
- Fix the class, not one input: a path check, URL check, bind default or approval gate belongs in one shared helper with a test that covers every caller.
- A new network server defaults to loopback (`127.0.0.1`); a non-loopback bind needs authentication.

Use the shared helper for each concern; do not write a one-off check:

| Concern | Shared helper in `praisonaiagents` |
|---|---|
| Server bind and token | `require_bind_token`, `token_matches` (`agent/launch_security.py`) |
| A path from a model, a peer or a project file | `resolve_inside` (`tools/path_safety.py`) |
| An outbound URL from a model or a peer | `safe_fetch`, `safe_stream` (`tools/url_safety.py`) |
| Project folder settings, `.env` | `key_allowed`, `drop_project_trust_keys` (`config/trust.py`), `drop_project_env` |
| MCP servers named in a project file | `mcp/trust.py` (`mcp.trusted_servers` in the user's config) |
| A tool with an outside effect | Declare that it needs approval; `tests/unit/approval/test_side_effect_tools_require_approval.py` lists every such tool |
