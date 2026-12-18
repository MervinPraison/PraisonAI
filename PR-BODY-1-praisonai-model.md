## Summary
Python `Agent._resolve_default_model` now honors `PRAISONAI_MODEL` (after `OPENAI_MODEL_NAME`), matching TypeScript `resolveDefaultModel`.

## Test plan
- [x] pytest `tests/unit/agent/test_praisonai_model_env.py`
- [ ] `PRAISONAI_MODEL=gpt-4o-mini` with no `OPENAI_MODEL_NAME` → `Agent().llm == gpt-4o-mini`
