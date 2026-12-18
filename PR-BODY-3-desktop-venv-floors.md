## Summary
Bump Desktop `ENGINE_PACKAGES` floors to `praisonai>=4.9.7` / `praisonaiagents>=1.9.8` so upgrade installs re-stamp and sync the engine venv. `/health` reports `praisonai_version` and `venv_status`.

## Test plan
- [ ] Stamp with old floors → `needs_reprovision` true
- [ ] After reconcile, venv `praisonai` matches shell line
- [ ] `GET /health` includes `venv_status`
