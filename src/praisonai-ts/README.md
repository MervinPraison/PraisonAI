# PraisonAI TypeScript Node.js AI Agents Framework

PraisonAI runs AI agents on your own computers, even fully offline, so private data never has to leave the building. It is built for highly regulated teams, and free and open source for everyone.

This package is the TypeScript and JavaScript SDK of the open-source PraisonAI agent framework. Build single agents, multi-agent workflows, tools and memory in Node.js, on hosted models or on local models such as Ollama. Data stays on your own machines only when the model runs locally too; with a hosted model such as the default OpenAI one, prompts are sent to that provider. The Python framework and the full docs are at [github.com/MervinPraison/PraisonAI](https://github.com/MervinPraison/PraisonAI) and [praison.ai/docs](https://praison.ai/docs).

## Installation

```bash
npm install praisonai
export OPENAI_API_KEY='your-api-key'
```

Requires Node.js 18 or later. ESM and CommonJS both work.

## Usage

Save an example as `app.mts` and run it with `npx tsx app.mts`. Answers print to the terminal as they arrive.

### 1. A Team of Agents

Agents work in order. Each one receives the answer of the one before it.

```typescript
import { Agent, AgentTeam } from 'praisonai';

const researcher = new Agent({
  name: 'Researcher',
  instructions: 'You research topics and list the key facts.',
});

const writer = new Agent({
  name: 'Writer',
  instructions: 'You turn research into short, clear articles.',
});

const team = new AgentTeam({
  agents: [researcher, writer],
  tasks: ['Research renewable energy at home', 'Write an article from the research'],
});

const [research, article] = await team.start();
```

Add `process: 'parallel'` to run all the agents at the same time.

### 2. A Team with Tools

A tool is a plain function, or a `tool()` with typed inputs. Each agent gets only the tools it needs.

```typescript
import { Agent, AgentTeam, tool } from 'praisonai';

const getWeather = (city: string) => `Weather in ${city}: 22°C, sunny`;

const tripCost = tool({
  name: 'trip_cost',
  description: 'Work out the cost of a trip',
  parameters: {
    type: 'object',
    properties: { days: { type: 'number' }, pricePerDay: { type: 'number' } },
    required: ['days', 'pricePerDay'],
  },
  execute: ({ days, pricePerDay }: { days: number; pricePerDay: number }) => days * pricePerDay,
});

const forecaster = new Agent({ instructions: 'You report the weather.', tools: [getWeather] });
const planner = new Agent({ instructions: 'You plan trips that suit the weather.', tools: [tripCost] });

const team = new AgentTeam({
  agents: [forecaster, planner],
  tasks: ['What is the weather in Paris?', 'Plan a 3-day trip at 80 euros a day'],
});

await team.start();
```

### 3. An Answer You Can Compute With

Give a call a schema as `output`. The answer is checked against it, and TypeScript knows its type.
This one is written with zod: `npm install zod`. A plain JSON Schema object works too.

```typescript
import { Agent } from 'praisonai';
import { z } from 'zod';

const Trip = z.object({ city: z.string(), days: z.number(), sights: z.array(z.string()) });

const agent = new Agent({ instructions: 'You plan city trips.' });
const trip = await agent.start('Two days in Rome', { output: Trip });

console.log(trip.sights.length, trip.days + 1);
```

To fill a form or a list while the model still writes, read the `partial` events (OpenAI and compatible servers).
Nothing in them is checked: a field may be missing, cut short or wrong. The answer is `event.output` of `finish`.

```typescript
import { Agent } from 'praisonai';
import { z } from 'zod';

const Trip = z.object({ city: z.string(), days: z.number(), sights: z.array(z.string()) });
const agent = new Agent({ instructions: 'You plan city trips.' });

for await (const event of agent.streamEvents('Two days in Rome', { output: Trip })) {
  if (event.type === 'partial') console.log(event.partial.city ?? '...', event.partial.sights ?? []);
  if (event.type === 'finish') console.log(event.output.sights.length);
  if (event.type === 'error') console.error(event.error.message);
}
```

`await agent.run('Two days in Rome', { returnOutcome: true })` tells you how a run went: its answer, steps, tokens and cost, also when it failed.

### 4. Task-Based Agent Example

Use `Task` to say who does what, what a good answer looks like, and which tasks it builds on.

```typescript
import { Agent, AgentTeam, Task } from 'praisonai';

const chef = new Agent({
  name: 'Chef',
  role: 'Nutrition Expert',
  goal: 'Create healthy and delicious recipes',
});

const blogger = new Agent({
  name: 'Blogger',
  role: 'Food Blogger',
  goal: 'Write engaging posts about food',
});

const recipes = new Task({
  name: 'recipes',
  description: 'Create 5 healthy recipes with ingredients and steps',
  expected_output: 'A numbered list of recipes in markdown',
  agent: chef,
});

const post = new Task({
  name: 'post',
  description: 'Write a blog post about the recipes',
  agent: blogger,
  dependencies: [recipes], // waits for the recipes, and reads them
});

const team = new AgentTeam({ agents: [chef, blogger], tasks: [recipes, post] });
const [recipeText, postText] = await team.start();
```

#### Watch a Team Work, and Stop It

Every event says which agent and task it belongs to, also when tasks run at the same time.

```typescript
import { Agent, AgentTeam } from 'praisonai';

const chef = new Agent({ name: 'Chef', instructions: 'You create healthy recipes.' });
const blogger = new Agent({ name: 'Blogger', instructions: 'You write about food.' });
const team = new AgentTeam([chef, blogger]);
const stop = new AbortController(); // stop.abort() stops every agent and tool at once

for await (const event of team.streamEvents('For a family of four', { signal: stop.signal })) {
  if (event.type === 'task_start') console.log(`${event.agent} starts ${event.task}`);
  if (event.type === 'text') process.stdout.write(event.delta);
  if (event.type === 'finish') console.log(event.result.tasks);
  if (event.type === 'error') console.error(event.error.message, event.result.tasks);
}
```

`event.result.tasks` lists every task with its `status`, `result` and `error`, so finished work is kept
when another task fails. Without streaming, use `team.start(input, { returnResult: true })`, or read
`error.teamResult` when `team.start()` throws.

A `Task` keeps its answer, and a new team does not run it again. To share `Task` objects between
requests, pass `{ rerun: true }`: every run then gets its own answers.

`AutoAgents` plans the team for you, from one line of text, and runs it:

```typescript
import { AutoAgents } from 'praisonai';

const answers = await new AutoAgents({ pattern: 'sequential' }).start('Write a short article about tea');
console.log(answers[answers.length - 1]); // the last agent's answer
```

### 5. A Single Agent

```typescript
import { Agent } from 'praisonai';

const agent = new Agent({ instructions: 'You explain science in simple terms.' });

await agent.chat('Why is the sky blue?');
await agent.chat('Now explain it to a five-year-old.'); // remembers the first question
```

An agent remembers everything said to it, so create one agent for each conversation.

### 6. Choose a Model

Set `llm` on any agent. One team can mix providers, and a local model needs no API key.

```typescript
import { Agent, AgentTeam } from 'praisonai';

const team = new AgentTeam({
  agents: [
    new Agent({ instructions: 'You find key facts.', llm: 'ollama/llama3.2' }),
    new Agent({ instructions: 'You write articles.', llm: 'anthropic/claude-sonnet-5-5' }),
  ],
  tasks: ['Give me 5 facts about tea', 'Write an article from the facts'],
});

await team.start();
```

| Model | Example `llm` | What it needs |
|-------|---------------|---------------|
| OpenAI (default) | `gpt-6-luna` | `OPENAI_API_KEY` |
| Anthropic | `anthropic/claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| Google | `google/gemini-3.8-flash` | `GOOGLE_API_KEY` |
| Ollama | `ollama/llama3.2` | Ollama running on your computer |

You can also import a model: `import { anthropic } from 'praisonai/anthropic'` and
`llm: anthropic('claude-sonnet-5-5')`. The same works for `praisonai/google`, `praisonai/openai` and
`praisonai/openai-compatible`.

For any other OpenAI-compatible server, set `baseURL` and `llm`. A name such as
`meta-llama/Llama-3.3-70B` is sent as it is. If it begins like a provider, as `google/gemma-3-27b` does,
write `openai/google/gemma-3-27b`. Without an `apiKey` that server gets your `OPENAI_API_KEY`.

More providers work through the optional AI SDK packages. For Mistral, the tested pairings are
`ai@6.0.347` with `@ai-sdk/mistral@3.0.85`, and `ai@7.1.5` with `@ai-sdk/mistral@4.0.99`.
AI SDK 7 sends system messages as leading instructions, in their original order.

More: [Agent Teams](https://praison.ai/docs/js/agents) · [Tasks](https://praison.ai/docs/js/tasks) · [Tools](https://praison.ai/docs/js/tools) · [all TypeScript docs](https://praison.ai/docs/js/typescript) · [`examples/`](https://github.com/MervinPraison/PraisonAI/tree/main/src/praisonai-ts/examples)

### 7. Test without a Model

`praisonai/testing` plays the model's part, so tests need no key, network or money. It works in Jest,
Vitest and `node:test`.

```typescript
import { Agent } from 'praisonai';
import { mockModel, toolCall, expectToolCalled } from 'praisonai/testing';

const getWeather = (city: string) => `Weather in ${city}: 22°C, sunny`;
const model = mockModel([toolCall('getWeather', { city: 'Paris' }), 'It is sunny in Paris.']);
const agent = new Agent({ instructions: 'You report the weather.', tools: [getWeather], llm: model });

await agent.chat('What is the weather in Paris?');
expectToolCalled(model, 'getWeather', { city: 'Paris' });
```

For a team that your program made, `mockAgents(team, { researcher: 'Three facts.', writer: 'An article.' })` gives
each agent a script by its name.

`crash()` ends a program as if it were killed, and `untilCrash()` keeps the test runner alive, so you can test that a
`durable` agent does nothing twice:

```typescript
import { Agent, tool } from 'praisonai';
import { mockModel, toolCall, crash, untilCrash, type ScriptEntry } from 'praisonai/testing';

let paid = 0;
const pay = tool({ name: 'pay', description: 'Pay a bill', execute: () => { paid++; return 'paid'; } });
const start = (script: ScriptEntry[], options = {}) => new Agent({
  instructions: 'You pay bills.', llm: mockModel(script), tools: [pay], durable: true, journalPath: './test-journal.db',
}).start('Pay the bill', options);

const [resumeRunId] = await untilCrash(() => start([toolCall('pay'), crash]));
await start(['It is paid.'], { resumeRunId });   // paid is still 1
```

### 8. Runs That Survive a Crash

With `durable: true` an agent writes each step to a file before it acts on it. When the program is killed, the next
one goes on where it was, and a tool that had finished does not run twice. Needs Node.js.

```typescript
import { Agent, RunJournal, tool } from 'praisonai';

const pay = tool({
  name: 'pay',
  description: 'Pay an invoice',
  parameters: { type: 'object', properties: { invoice: { type: 'string' } }, required: ['invoice'] },
  // The key is the same for every attempt at this call: give it to the payment service.
  execute: async ({ invoice }: { invoice: string }, context) => `Paid ${invoice} (${context?.idempotencyKey})`,
});
const agent = new Agent({ name: 'Cashier', instructions: 'You pay invoices.', tools: [pay], durable: true });

// At the start of the program: go on with what was cut off.
const journal = new RunJournal();
for (const id of await journal.interruptedRuns()) {
  const run = await journal.runMeta(id);
  // Another program may have gone on with it while this one was busy.
  if (run?.agent !== agent.name || !(await journal.interruptedRuns()).includes(id)) continue;
  if (run.attempts >= 3) {
    // An error that stays would cost money at every start.
    console.error(`Gave up on ${id}: ${run.lastError}`);
    await journal.closeRun(id, 'failed');
    continue;
  }
  try {
    console.log(await agent.start(run.task, { resumeRunId: id }));
  } catch (error) {
    console.error(id, error); // it stays in the list, unless it failed for good. The next one has its turn
  }
}
```

What to know:

- **The answer** is in the journal from the moment that a run has succeeded, so it is not lost when the program is killed
  before it could use it: `(await journal.runMeta(id)).answer`, with the id from `agent.lastDurableRunId` or
  `journal.endedRuns()`. After a call with a schema as `output` it is the JSON that the model gave: `Person.parse(answer)`.
  `journal.deleteRun(id)` removes a run that you are done with, and `journal.deleteEndedRuns()` or
  `praisonai-ts run --delete-ended` all that have ended, of every agent that writes to this file.
- **A tool that was at work** when the program was killed runs again only when it says `restartSafe: true`, or says nothing
  and its name begins with `get`, `read`, `list` or `search` and has no word such as `update`. Else the model is told that
  it may have done its work.
- **The turns before the run** are not in the journal. Give the agent a `sessionId` (a `db` alone is not enough: the next
  program would not find the conversation in it); without one, a second turn that is resumed does not know the first.
- **Pictures** are not in the journal. `runMeta(id).attachments` says how many the prompt had, and `resumeRunId` is refused
  until the call gives as many `attachments`. Give the other options of the call again too, such as `output`.
- **An agent behind a tool or a handoff** has no run of its own. When it was at work, a handoff or an `asTool()` is not
  called a second time after a crash, whatever its name, unless the tool says `restartSafe: true`. Then it begins anew: its
  tools get the same `idempotencyKey` for a call with the same prompt, name and arguments, and a new one for a call that
  its model words differently this time.

## Async Jobs API

Use `JobsClient` from TypeScript or JavaScript to call a running PraisonAI Jobs server. The default URL is `http://127.0.0.1:8005`. Set `baseUrl` to the server's public URL, including any reverse proxy path prefix before `/api/v1/runs`. If the server uses `PRAISONAI_JOBS_API_KEY`, pass the same key as `apiKey`.

The server deduplicates idempotency keys across sessions. Use a distinct key for each intended run. The SDK rejects `idempotency_scope`.

The CLI uses `PRAISONAI_JOBS_URL` and `PRAISONAI_JOBS_API_KEY` for remote runs. See `praisonai-ts jobs remote --help` for all commands and connection flags.

```bash
JOB_ID=$(praisonai-ts jobs remote submit "Summarize this report" --json | jq -er '.job_id')
praisonai-ts jobs remote status "$JOB_ID"
praisonai-ts jobs remote result "$JOB_ID"
```

This example uses `jq` to capture the ID from the submit response. Run `result` after the run reaches a terminal status.

```bash
praisonai-ts jobs remote list --status running --session-id my-session --page 2 --page-size 20
praisonai-ts jobs remote submit "Summarize this report" --idempotency-key report-42
```

```js
import { JobsClient } from 'praisonai';

const jobs = new JobsClient({
  baseUrl: process.env.PRAISONAI_JOBS_URL,
  apiKey: process.env.PRAISONAI_JOBS_API_KEY,
});

const { job_id } = await jobs.submit(
  { prompt: 'Summarize the meeting notes.' },
  { idempotencyKey: 'meeting-42' },
);
const { status } = await jobs.getStatus(job_id);
```

Reuse the same idempotency key when retrying the same submission. The server gives the `Idempotency-Key` header precedence over the JSON body's `idempotency_key`. Submission bodies and responses use the API's snake_case fields. Accepted submissions include Location and Retry-After when present. The HTTP request and response body share a 30-second deadline, configurable with `requestTimeoutMs`.

`list({ status, sessionId, page, pageSize })` accepts optional filters and pagination. Call `getResult(job_id)` after the job reaches `succeeded`, `failed`, or `cancelled`. Use `cancel(job_id)` to request cancellation of unfinished work. The server returns HTTP 409 when a result is requested before the job finishes or cancellation is requested after it finishes.

For unsuccessful HTTP responses, `JobsApiError` exposes `status`, the server's `detail`, and the raw `retryAfter` header when present. Fetch and JSON decoding errors propagate to the caller. See the [TypeScript](https://github.com/MervinPraison/PraisonAI/blob/main/src/praisonai-ts/examples/jobs/client.ts) and [JavaScript](https://github.com/MervinPraison/PraisonAI/blob/main/src/praisonai-ts/examples/jobs/client.mjs) examples.

## Shared Task Board

Agents in several processes, in JavaScript and Python, can work on one board of tasks. It is a SQLite file, `~/.praisonai/kanban.db`, and the same one as in Python. Node 22.13 and later need nothing else; on older versions install `better-sqlite3`.

```js
import { Agent } from 'praisonai';
import { getKanbanTools } from 'praisonai/kanban';

const planner = new Agent({ instructions: 'Split the goal into tasks on the board.', tools: getKanbanTools() });
await planner.start('Release version 2');
```

`kanban_create` and `kanban_link` ask in the terminal first, because a task that is ready may start another agent. A program without a terminal allows them with `getApprovalManager().addAutoApprove(/^kanban_/)`. `praisonai-ts kanban list` shows the board.

A worker in code takes a task with `claimTask()`. Only one worker gets it, and when that process dies, `reclaimStaleClaims()` gives the task back.

```js
import { SQLiteKanbanStore } from 'praisonai/kanban';

const board = new SQLiteKanbanStore();
await board.reclaimStaleClaims();
for (const { id, title } of await board.listTasks({ claimable: true })) {
  if (!(await board.claimTask(id, 'worker-1'))) continue; // another worker was faster
  await doTheWork(title); // for more than half an hour, call board.heartbeat(id, 'worker-1') in between
  await board.moveTask(id, 'done', { workerId: 'worker-1' });
}
```

## Development

```bash
git clone https://github.com/MervinPraison/PraisonAI.git
cd PraisonAI/src/praisonai-ts
npm install
npm run build
npm test
```

Try an example from the repository:

```bash
npx tsx examples/simple/multi-agent.ts
npx tsx examples/simple/single-agent.ts
```

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License - see the LICENSE file for details
