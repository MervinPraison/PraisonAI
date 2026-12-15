# PraisonAI TypeScript Node.js AI Agents Framework

PraisonAI runs AI agents on your own computers, even fully offline, so private data never has to leave the building. It is built for highly regulated teams, and free and open source for everyone.

This package is the TypeScript and JavaScript SDK of the open-source PraisonAI agent framework. Build single agents, multi-agent workflows, tools and memory in Node.js, on hosted models or on local models such as Ollama. Data stays on your own machines only when the model runs locally too; with a hosted model such as the default OpenAI one, prompts are sent to that provider. The Python framework and the full docs are at [github.com/MervinPraison/PraisonAI](https://github.com/MervinPraison/PraisonAI) and [praison.ai/docs](https://praison.ai/docs).

## Installation

```bash
npm install praisonai
```

For the optional Mistral AI SDK backend, tested pairings are `ai@6.0.347` with
`@ai-sdk/mistral@3.0.85`, and `ai@7.1.5` with `@ai-sdk/mistral@4.0.99`.
AI SDK 7 sends system messages as leading instructions, in their original order.


## Development Setup

1. Clone the repository:
```bash
git clone https://github.com/MervinPraison/PraisonAI.git
cd src/praisonai-ts
```

2. Install dependencies:
```bash
npm install
```

3. Build the package:
```bash
npm run build
```

## Usage

Here are examples of different ways to use PraisonAI:

### 1. Single Agent Example

```typescript
import { Agent, AgentTeam } from 'praisonai';

async function main() {
    // Create a simple agent (no task specified)
    const agent = new Agent({
        name: "BiologyExpert",
        instructions: "Explain the process of photosynthesis in detail.",
        verbose: true
    });

    // Run the agent with AgentTeam
    const team = new AgentTeam({
        agents: [agent],
        tasks: ["Explain the process of photosynthesis in detail."],
        verbose: true
    });

    try {
        console.log('Starting single agent example...');
        const results = await team.start();
        console.log('\nFinal Results:', results);
    } catch (error) {
        console.error('Error:', error);
    }
}

main();
```

### 2. Multi-Agent Example

```typescript
import { Agent, AgentTeam } from 'praisonai';

async function main() {
    // Create multiple agents with different roles
    const researchAgent = new Agent({
        name: "ResearchAgent",
        instructions: "Research and provide detailed information about renewable energy sources.",
        verbose: true
    });

    const summaryAgent = new Agent({
        name: "SummaryAgent",
        instructions: "Create a concise summary of the research findings about renewable energy sources. Use {previous_result} as input.",
        verbose: true
    });

    const recommendationAgent = new Agent({
        name: "RecommendationAgent",
        instructions: "Based on the summary in {previous_result}, provide specific recommendations for implementing renewable energy solutions.",
        verbose: true
    });

    // Run the agents in sequence with AgentTeam
    const team = new AgentTeam({
        agents: [researchAgent, summaryAgent, recommendationAgent],
        tasks: [
            "Research and analyze current renewable energy technologies and their implementation.",
            "Summarize the key findings from the research.",
            "Provide actionable recommendations based on the summary."
        ],
        verbose: true
    });

    try {
        console.log('Starting multi-agent example...');
        const results = await team.start();
        console.log('\nFinal Results:', results);
    } catch (error) {
        console.error('Error:', error);
    }
}

main();
```

### 3. Task-Based Agent Example

```typescript
import { Agent, Task, AgentTeam } from 'praisonai';

async function main() {
    // Create agents first
    const dietAgent = new Agent({
        name: "DietAgent",
        role: "Nutrition Expert",
        goal: "Create healthy and delicious recipes",
        backstory: "You are a certified nutritionist with years of experience in creating balanced meal plans.",
        verbose: true,  // Enable streaming output
        instructions: `You are a professional chef and nutritionist. Create 5 healthy food recipes that are both nutritious and delicious.
Each recipe should include:
1. Recipe name
2. List of ingredients with quantities
3. Step-by-step cooking instructions
4. Nutritional information
5. Health benefits

Format your response in markdown.`
    });

    const blogAgent = new Agent({
        name: "BlogAgent",
        role: "Food Blogger",
        goal: "Write engaging blog posts about food and recipes",
        backstory: "You are a successful food blogger known for your ability to make recipes sound delicious and approachable.",
        verbose: true,  // Enable streaming output
        instructions: `You are a food and health blogger. Write an engaging blog post about the provided recipes.
The blog post should:
1. Have an engaging title
2. Include an introduction about healthy eating`
    });

    // Create tasks
    const createRecipesTask = new Task({
        name: "Create Recipes",
        description: "Create 5 healthy and delicious recipes",
        agent: dietAgent
    });

    const writeBlogTask = new Task({
        name: "Write Blog",
        description: "Write a blog post about the recipes",
        agent: blogAgent,
        dependencies: [createRecipesTask]  // This task depends on the recipes being created first
    });

    // Run the tasks with AgentTeam
    const team = new AgentTeam({
        tasks: [createRecipesTask, writeBlogTask],
        verbose: true
    });

    try {
        console.log('Starting task-based example...');
        const results = await team.start();
        console.log('\nFinal Results:', results);
    } catch (error) {
        console.error('Error:', error);
    }
}

main();
```

### Running the Examples

1. First, set up your environment variables:
```bash
export OPENAI_API_KEY='your-api-key'
```

2. Create a new TypeScript file (e.g., `example.ts`) with any of the above examples.

3. Run the example:
```bash
npx ts-node example.ts
```

For more examples, check out the `examples/concepts/` directory in the repository.

### Async Jobs API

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

const jobs = new JobsClient({ baseUrl: process.env.PRAISONAI_JOBS_URL, apiKey: process.env.PRAISONAI_JOBS_API_KEY });
const { job_id } = await jobs.submit({ prompt: 'Summarize the meeting notes.' }, { idempotencyKey: 'meeting-42' });
const status = await jobs.getStatus(job_id);
```

Reuse the same idempotency key when retrying the same submission. The server gives the `Idempotency-Key` header precedence over the JSON body's `idempotency_key`. Submission bodies and responses use the API's snake_case fields. Accepted submissions include Location and Retry-After when present. The HTTP request and response body share a 30-second deadline, configurable with `requestTimeoutMs`.

`list({ status, sessionId, page, pageSize })` accepts optional filters and pagination. Call `getResult(job_id)` after the job reaches `succeeded`, `failed`, or `cancelled`. Use `cancel(job_id)` to request cancellation of unfinished work. The server returns HTTP 409 when a result is requested before the job finishes or cancellation is requested after it finishes.

For unsuccessful HTTP responses, `JobsApiError` exposes `status`, the server's `detail`, and the raw `retryAfter` header when present. Fetch and JSON decoding errors propagate to the caller. See the [TypeScript](examples/jobs/client.ts) and [JavaScript](examples/jobs/client.mjs) examples.

## Package Structure

```
src/
├── agent/         # Agent-related interfaces and implementations
├── agents/        # Multi-agent system management
├── knowledge/     # Knowledge base and management
├── llm/          # Language Model interfaces
├── memory/       # Memory management systems
├── process/      # Process management
├── task/         # Task management
└── tools/        # Various utility tools
    ├── arxivTools.ts
    └── ... (other tools)
```

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT License - see the LICENSE file for details

## Testing

### Manual Testing

```bash
export OPENAI_API_KEY='your-api-key'
npx ts-node tests/development/simple/single-agent.ts
npx ts-node tests/development/simple/multi-agent.ts
npx ts-node tests/development/simple/multi-agents-simple.js
```

## Examples Testing

```bash
export OPENAI_API_KEY='your-api-key'
npx ts-node examples/simple/single-agent.ts
npx ts-node examples/simple/multi-agent.ts
```

### Automated Testing (WIP)

```bash
npm run test
```

