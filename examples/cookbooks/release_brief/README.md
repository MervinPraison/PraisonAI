# Release brief: one project folder, one checked deliverable

A single agent writes a release brief from this folder's records, and a deterministic
checker confirms the brief before the example reports success.

| File | Purpose |
|------|---------|
| `sources/inventory.json` | Two synthetic products |
| `sources/strategy.json` | Dated strategy record: owner, focus product, playbook, release date |
| `skills/release-brief/SKILL.md` | The brief template the agent reads on its first job |
| `agents.yaml` | The agent, its model, tool and skill |
| `tools.py` | Read-only `read_project_source` tool |
| `release_brief.py` | Offline runner and checker |

## First command (offline, no API key)

From the repository checkout, run:

```bash
pip install praisonai
python examples/cookbooks/release_brief/release_brief.py
```

The command prints the JSON brief and `CHECK PASSED`, and exits 0. Offline runs use
a scripted model to verify the tool calls, first-turn skill context and checked
output. Real-model quality is assessed separately below. Add `--via yaml` to
build the agent from `agents.yaml` with the PraisonAI wrapper. The regression suite
also exercises the stock CLI with a scripted model and the cookbook's own
`tools.py`. The scripted model follows the same field mapping as the checker so
these tests verify the SDK wiring and artifact handling.

The job offers only `read_project_source`, which reads the two synthetic source
files and the playbook. The model sees the playbook's description on the first
request and reads the template when it needs the body.

For project-specific reads from Python while keeping the host's working directory
fixed, pass `RulesConfig(workspace_path=...)` and
`SkillsConfig(dirs=[...], auto_discover=False)`, as this example does. Session
history and skill write destinations have their own settings.

## Try a change

1. Change `owner` and `revision` in `sources/strategy.json`, then run the command
   again. The brief shows the new owner and `source_revision`.
2. Delete `release_date` and run again. The brief lists it in `missing_facts`, and
   the command prints `CHECK FAILED` and exits 1.

The checker reads the sources again for every run, so a stale brief also fails.

## Real model

```bash
export OPENAI_API_KEY=...
python examples/cookbooks/release_brief/release_brief.py --via yaml --live
```

To run the YAML directly with the standard CLI, opt in to this cookbook's local
tool and disable the generic skill reader for the run. The checked command above
also verifies the model's output and returns a failure status if it disagrees
with the sources.

```bash
cd examples/cookbooks/release_brief
PRAISONAI_ALLOW_LOCAL_TOOLS=true PRAISONAI_DISABLE_SKILL_TOOLS=1 praisonai run agents.yaml
```

## Live ease-of-use test (manual, not in CI)

CI only proves the pieces work together. To judge ease of use, give a new user this folder
and the README with no other help, with `--live` and a real key, and ask them to:

1. produce a brief and say which files it came from;
2. change the owner and produce a second brief;
3. remove a fact and explain why the check failed.

Record the time per step, where they got stuck, and whether the live model's brief
passed the checker on the first try.
