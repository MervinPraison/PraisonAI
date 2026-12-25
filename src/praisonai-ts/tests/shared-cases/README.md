# Cases shared with the Python package

Each case says what an agent is asked and what the model server answers, and then what must have
happened: the requests sent, the order of requests and tool runs, the results. Both packages run the
same files:

```bash
npx jest tests/shared-cases                                    # here
python -m pytest tests/shared_cases                            # in src/praisonai-agents
```

Both talk to a real server on 127.0.0.1 that speaks OpenAI chat completions. No key is needed.

## A case

| Field | Meaning |
|---|---|
| `agent` | Options in the names of the JavaScript package. Of its own: `tools` (names from the runner), `mustSay` (a guardrail that wants this word), `retries`, `parallelTools` |
| `team` | In place of `agent`: `process` and `agents`; each entry of `ask` is then a task |
| `ask` | The questions, one after the other, to the same agent. An object holds options for one question |
| `server` | A request takes the first reply that is left. A reply with `when` waits for a request whose last message contains that text. Replies with `together` are sent once all of them have been asked for, so the case fails when the requests come one after the other |
| `expect` | What must have happened. A field that is left out is not compared. The requests of a `parallel` team stand in the order of its tasks |
| `wording` | Why a text in `requests` holds `…`, which stands for any text |
| `differs` | For one language: `why`, and what it does in place of `expect` |

A request is shown as its messages without the system prompt (`user: ...`, `assistant: ...`,
`calls <tool> <arguments>`, `tool: ...`), the names of its tools, and every other field of the body.
`{"failed": "..."}` is a call that failed: it rejects in JavaScript; in Python `chat()` gives `None`
and keeps the exception.

## The same everywhere, so not in each case

- The system prompt: each language has its own text around what the user wrote. `system` names what must be in it.
- `stream`: each language decides by itself.
- Python writes the result of a tool as JSON, so a text has quotes around it.

## Adding one

Write the case, run both. When the languages differ, first find out which is right. Python is the
reference: put what it does in `expect` and the reason in `differs.javascript`, unless Python is wrong.
