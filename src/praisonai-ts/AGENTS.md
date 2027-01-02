# AGENTS.md - PraisonAI TypeScript SDK Comprehensive Guide

> **For AI Agents and Developers**: This document provides the complete context needed to work with the PraisonAI TypeScript SDK, including design principles, architecture, repository structure, and implementation guidelines.

---

## 1. What is PraisonAI TypeScript?

PraisonAI TypeScript is a **high-performance, agentic AI framework** for Node.js/JavaScript, designed for building production-ready AI agents and multi-agent workflows.

### Core Philosophy

```
Simpler than competitors • More extensible • Faster • Agent-centric
```

| Principle | Description |
|-----------|-------------|
| **Agent-Centric** | Every design decision centers on Agents, workflows, sessions, tools, and memory |
| **TypeScript-First** | Full type safety with excellent IntelliSense support |
| **AI SDK Integration** | First-class support for Vercel AI SDK providers |
| **Minimal API** | Fewer parameters, sensible defaults, explicit overrides |
| **Performance-First** | Lazy loading, optional dependencies, no hot-path regressions |
| **Multi-Agent Safe** | Concurrent execution, no shared mutable state issues |
| **TDD Mandatory** | Tests first; failing tests prove gaps; passing tests prove fixes |
| **Production-Ready** | Safe by default, async-safe, observable |

---

## 2. Repository Structure

### 2.1 Canonical Paths

```
/Users/praison/praisonai-package/
├── src/
│   ├── praisonai-agents/          # Python SDK (praisonaiagents)
│   │   ├── praisonaiagents/       # Python package
│   │   ├── tests/                 # Unit & integration tests
│   │   └── examples/              # Package-level examples
│   │
│   ├── praisonai-ts/              # TypeScript SDK (this package)
│   │   ├── src/                   # Source code
│   │   ├── tests/                 # Unit & integration tests
│   │   ├── examples/              # TypeScript examples
│   │   └── package.json           # Package config
│   │
│   └── praisonai/                 # Wrapper (praisonai CLI)
│
├── examples/                      # Main examples directory
│   ├── python/                    # Python examples
│   ├── yaml/                      # YAML configuration examples
│   └── js/                        # JavaScript/TypeScript examples
│
/Users/praison/PraisonAIDocs/      # Documentation (Mintlify)
```

### 2.1.1 Issue routing and npm mirror

| Step | Location |
|------|----------|
| **Report issues** | [MervinPraison/PraisonAI](https://github.com/MervinPraison/PraisonAI) — use the bug/feature templates |
| **Implement fixes** | **`src/praisonai-ts/`** in this monorepo (this directory) |
| **npm mirror** | [MervinPraison/praisonai-js](https://github.com/MervinPraison/praisonai-js) — updated from the monorepo, not the fix target |

After a TypeScript PR merges on PraisonAI, maintainers sync the npm mirror:

```bash
gh workflow run "Sync to praisonai-js" --repo MervinPraison/PraisonAI
```

Direction is **monorepo → praisonai-js** only. Do not implement TS fixes in praisonai-js for PraisonAI issues.

### 2.1.2 Issue triage and PR review

Use this section when triaging GitHub issues or reviewing PRs that touch `src/praisonai-ts/`. Root [`AGENTS.md`](../../AGENTS.md) and [`.github/workflows/claude.yml`](../../.github/workflows/claude.yml) point here for TypeScript scope.

**Triage**

| Step | Action |
|------|--------|
| 1 | Confirm the issue is TypeScript/JavaScript (`npm install praisonai`), not Python-only |
| 2 | Read this file and §25 (Python parity) before planning |
| 3 | Route agent-callable tools → PraisonAI-Tools; lifecycle plugins → PraisonAI-Plugins; docs → PraisonAIDocs |
| 4 | Plan changes under `src/praisonai-ts/src/` — never in `praisonaiagents/` |

**PR review checklist** (same bar as Python SDK: lightweight and powerful)

- [ ] **Scope:** Fix belongs in TS SDK, not duplicate of Python-only logic in the wrong package
- [ ] **API surface:** Prefer existing `Agent` options; reject knobs with no consumer or that duplicate behaviour
- [ ] **Types:** Full TypeScript types; no `any` without justification
- [ ] **Parity:** If the change mirrors Python, check §25 and update parity trackers when needed
- [ ] **Tests:** `npm run build && npx tsc -p tsconfig.test.json && npm test` pass; new behaviour has unit tests in `tests/`
- [ ] **Deps:** Optional deps only; lazy import heavy modules
- [ ] **Backward compatible:** Public API breaks require deprecation path
- [ ] **Mirror:** Do not merge direct fixes to praisonai-js — sync workflow publishes after monorepo merge

**Commands for reviewers and CI**

```bash
cd src/praisonai-ts && npm install && npm run build && npx tsc -p tsconfig.test.json && npm test
```

### 2.2 TypeScript SDK Source Structure

```
src/
├── agent/              # Agent implementations
│   ├── simple.ts       # Main Agent class
│   ├── audio.ts        # AudioAgent
│   ├── video.ts        # VideoAgent
│   ├── vision.ts       # VisionAgent
│   ├── code.ts         # CodeAgent
│   ├── research.ts     # DeepResearchAgent
│   ├── context.ts      # ContextAgent
│   ├── handoff.ts      # Agent handoff system
│   └── router.ts       # RouterAgent
│
├── tools/              # Tool SDK
│   ├── decorator.ts    # Tool function & FunctionTool class
│   ├── registry/       # Tool registry with middleware
│   ├── tools.ts        # Tools facade (built-ins)
│   └── builtins/       # Built-in tool modules
│
├── workflows/          # Workflow engine
│   ├── index.ts        # Workflow, Task, Pipeline
│   ├── loop.ts         # Loop pattern
│   └── repeat.ts       # Repeat pattern
│
├── memory/             # Memory systems
│   ├── memory.ts       # Base Memory class
│   ├── auto-memory.ts  # AutoMemory with auto-detection
│   ├── file-memory.ts  # FileMemory for persistence
│   └── rules-manager.ts # Rules management
│
├── hooks/              # Hooks & middleware
│   ├── manager.ts      # HooksManager
│   ├── callbacks.ts    # Callbacks system
│   └── workflow-hooks.ts # Workflow-specific hooks
│
├── llm/                # LLM providers
│   ├── openai.ts       # OpenAI client
│   ├── default-model.ts # Provider default models (same order as Python)
│   ├── providers/      # Provider implementations
│   │   ├── ai-sdk/     # Vercel AI SDK integration
│   │   ├── anthropic.ts
│   │   ├── google.ts
│   │   └── openai.ts
│   └── backend-resolver.ts # Automatic backend selection
│
├── knowledge/          # Knowledge & RAG
│   ├── knowledge.ts    # Knowledge base
│   ├── rag.ts          # RAG implementation
│   ├── graph-rag.ts    # Graph-based RAG
│   └── query-engine.ts # Query processing
│
├── mcp/                # Model Context Protocol
│   ├── index.ts        # MCP client
│   ├── server.ts       # MCP server
│   ├── session.ts      # Session management
│   └── transports.ts   # Transport layer (stdio, SSE, WebSocket)
│
├── observability/      # Observability adapters
│   ├── adapters/       # External integrations
│   │   └── external/   # Langfuse, LangSmith, Helicone, etc.
│   └── types.ts        # Trace types
│
├── eval/               # Evaluation framework
│   ├── judge.ts        # LLM-based evaluation
│   ├── base.ts         # Evaluator base
│   └── results.ts      # Results handling
│
├── guardrails/         # Guardrails for answers and tool calls
├── session/            # Session management
├── context/            # Context optimization
├── telemetry/          # Telemetry collection
├── integrations/       # External integrations
│   ├── computer-use.ts # Computer Use
│   ├── postgres.ts     # PostgreSQL
│   ├── slack.ts        # Slack
│   └── voice/          # Voice integrations
│
├── ai/                 # AI SDK helpers
│   ├── generate-text.ts
│   ├── generate-object.ts
│   ├── generate-image.ts
│   └── speech.ts
│
├── cli/                # CLI
│   ├── spec/           # CLI spec: the list of commands and flags
│   ├── commands/       # One module per command
│   ├── features/       # Feature modules
│   └── output/, runtime/, config/
│
├── (Python-parity modules) approval/, bots/, gateway/, runtime/, skills/,
│   escalation/, goal/, planning/, kanban/, plugins/, process/, rag/, db/, compute/,
│   managed/, model-harness/, os/, frameworks/, trace/, task/, utils/, …
│
└── index.ts            # Main exports
```

File counts are left out on purpose; they go stale. Count with `find src/<dir> -name '*.ts' | wc -l`.

---

## 3. Core Classes & Types

### 3.1 Agent

The primary class for creating AI agents:

```typescript
import { Agent } from 'praisonai';

interface SimpleAgentConfig {
  name?: string;           // Agent identifier
  instructions?: string;   // System prompt/instructions
  llm?: string | object;   // 'gpt-6-luna', { model, temperature, ... } or a model object
  verbose?: boolean;       // Print the answer (default: on a terminal only)
  output?: string | object; // 'silent', 'verbose', 'status', 'trace', 'debug', 'editor', 'json', a file name
  stream?: boolean;        // Enable streaming
  tools?: any[];           // Tool functions or FunctionTool instances
  db?: DbAdapter;          // Database adapter for persistence
  sessionId?: string;      // Session identifier
  memory?: boolean;        // Enable memory
  cache?: boolean;         // Enable response caching
  telemetry?: boolean;     // Enable telemetry
  role?: string;           // Agent role
  goal?: string;           // Agent goal
  backstory?: string;      // Agent backstory
}
```

An Agent remembers its conversation in `start()`, `chat()` and `stream()`. Code that serves several people needs one Agent for each conversation.

### 3.2 AgentTeam (Agents)

Multi-agent orchestration:

```typescript
import { AgentTeam, Agent } from 'praisonai';

interface AgentTeamConfig {
  agents?: Agent[];                         // List of agents
  tasks?: (Task | string)[];                // Tasks to execute
  verbose?: boolean;                        // Enable logging
  process?: 'sequential' | 'parallel' | 'hierarchical';
  manager_llm?: string;                     // Manager LLM for hierarchical
}

// Aliases for Python parity
export type Agents = AgentTeam;
export type PraisonAIAgents = AgentTeam;
```

### 3.3 Task

Task definition for workflows:

```typescript
import { Task, Agent } from 'praisonai';

interface TaskConfig {
  name?: string;
  description: string;
  expected_output?: string;
  agent?: Agent;
  dependencies?: Task[];
}
```

### 3.4 FunctionTool

Type-safe tool creation:

```typescript
import { tool, FunctionTool } from 'praisonai';

const myTool = tool({
  name: 'search',
  description: 'Search the web',
  parameters: {
    type: 'object',
    properties: {
      query: { type: 'string', description: 'Search query' }
    },
    required: ['query']
  },
  async execute({ query }) {
    return `Results for: ${query}`;
  }
});
```

---

## 4. Core Engineering Principles

### 4.1 TypeScript-First Design

```typescript
// ✅ CORRECT: Full type safety
interface ToolConfig<TParams = any, TResult = any> {
  name: string;
  description?: string;
  parameters?: ToolParameters | any;
  execute: (params: TParams, context?: ToolContext) => Promise<TResult> | TResult;
}

// ❌ WRONG: Using any without generics
function createTool(config: any): any;
```

### 4.2 AI SDK Integration

OpenAI, Claude and Gemini have built-in clients. Every other provider goes through the Vercel AI SDK, an optional peer dependency:

```typescript
const agent = new Agent({
  instructions: "Be helpful",
  llm: "mistral/mistral-large-latest"  // needs: npm install ai @ai-sdk/mistral
});

// Get backend info
const backend = await agent.getBackend();
const source = agent.getBackendSource(); // 'ai-sdk' | 'native' | 'custom'
```

### 4.3 Lazy Import Pattern

```typescript
// ✅ CORRECT: Lazy import for optional dependencies
async function useFirecrawl() {
  const { Firecrawl } = await optionalImport('@mendable/firecrawl-js',
    () => import('@mendable/firecrawl-js'), { neededBy: 'Firecrawl' });
  return new Firecrawl();
}

// ❌ WRONG: Top-level import of optional dependency
import { Firecrawl } from '@mendable/firecrawl-js';
```

`optionalImport` (`src/utils/optional-import.ts`) gives the exact install command when the package is missing, and the build keeps a missing package from breaking a user's bundler. No `require()`: the build stops on one in the ES module output. A synchronous load on Node uses `nodeRequire()` (`src/utils/node-require.ts`).

### 4.4 Async/Await Pattern

```typescript
// Entry points: Always async
async start(prompt: string): Promise<string>;
async chat(prompt: string): Promise<string>;

// Internal: Prefer async
async processToolCalls(toolCalls: any[]): Promise<ToolResult[]>;

// Utilities: Support both
function parseArgs(args: string[]): ParsedArgs;
async function loadConfig(path: string): Promise<Config>;
```

### 4.5 Error Handling

```typescript
// Custom error classes
export class MissingDependencyError extends Error {
  constructor(packageName: string, installCommand?: string) {
    super(`Missing dependency: ${packageName}. Install with: ${installCommand}`);
    this.name = 'MissingDependencyError';
  }
}

export class MissingEnvVarError extends Error {
  constructor(envVar: string) {
    super(`Missing environment variable: ${envVar}`);
    this.name = 'MissingEnvVarError';
  }
}
```

---

## 5. Built-in Tools

### 5.1 Tools Facade

Access all built-in tools through the `tools` object:

```typescript
import { Agent, tools } from 'praisonai';

const agent = new Agent({
  instructions: "Research assistant",
  tools: [
    tools.tavily(),           // Web search
    tools.codeExecution(),    // Code sandbox
    tools.firecrawl(),        // Web scraping
    tools.perplexity(),       // Perplexity search
  ]
});
```

### 5.2 Available Built-in Tools

| Category | Tools |
|----------|-------|
| **Search** | `tavily()`, `tavilySearch()`, `tavilyExtract()`, `tavilyCrawl()` |
| **Search** | `exa()`, `exaSearch()`, `perplexity()`, `perplexitySearch()` |
| **Search** | `parallel()`, `parallelSearch()` (multi-provider) |
| **Scraping** | `firecrawl()`, `firecrawlScrape()`, `firecrawlCrawl()` |
| **Domain Search** | `valyuWebSearch()`, `valyuFinanceSearch()`, `valyuPaperSearch()` |
| **Domain Search** | `valyuBioSearch()`, `valyuPatentSearch()`, `valyuSecSearch()` |
| **Security** | `guard()`, `redact()`, `verify()` (superagent) |
| **Code** | `codeExecution()`, `executeCode()`, `codeMode()` |
| **Bedrock** | `bedrockCodeInterpreter()`, `bedrockBrowserNavigate()` |
| **Vector** | `airweave()`, `airweaveSearch()` |
| **Custom** | `custom()` for custom tool creation |

---

## 6. LLM Providers

### 6.1 Supported Providers

| Provider | Config Key | Models |
|----------|------------|--------|
| **OpenAI** | `openai/gpt-4o-mini` | gpt-4o, gpt-4o-mini, gpt-4-turbo |
| **Anthropic** | `anthropic/claude-3-5-sonnet-latest` | Any Anthropic model id |
| **Google** | `google/gemini-1.5-flash` | Any Gemini model id |
| **AI SDK** | via peer dependency | All AI SDK providers |

Model precedence: `model` > `llm` > the model from `auth`, then `resolveDefaultModel()` in `src/llm/default-model.ts`. That function checks `OPENAI_MODEL_NAME`, then `PRAISONAI_MODEL`, and only then walks the provider credentials in `PROVIDER_DEFAULT_MODELS` (the same rows in the same order as Python's `Agent._PROVIDER_DEFAULT_MODELS`), taking the model of the first API key found. Final fallback: `gpt-6-luna`.

OpenAI is asked over Chat Completions. GPT-6 Astra and GPT-6.1 and later take tools only through the Responses API, so on OpenAI's own server `createChat` loads `src/llm/openai-responses.ts` for them; `llm: { model, api: 'responses' }` asks for it with any model or server.

A model can also be a static import, so that a bundle needs no lookup by name. `praisonai/anthropic`, `/google`, `/openai` and `/openai-compatible` (`src/<name>.ts`) must not import another provider, the registry or the AI SDK:

```typescript
import { anthropic } from "praisonai/anthropic";
const agent = new Agent({ llm: anthropic("claude-sonnet-5-5") });
```

### 6.2 Backend Resolution

```typescript
// OpenAI, Claude, Gemini and registerProvider() names: built-in client,
// with or without the `ai` package installed. Other providers: AI SDK.
const agent = new Agent({ llm: "anthropic/claude-sonnet-5-5" });

// Use the AI SDK for every provider: PRAISONAI_BACKEND=ai-sdk
// or, below the Agent, resolveBackend(model, { backend: 'ai-sdk' })

// Check backend
const backend = await agent.getBackend();
console.log(agent.getBackendSource()); // 'ai-sdk' | 'native'
```

---

## 7. Memory System

### 7.1 Memory Types

```typescript
import { Agent, Memory, FileMemory, AutoMemory, createLLMSummarizer } from 'praisonai';

// Basic memory
const memory = new Memory({ maxEntries: 500 });

// Kept in a file, one JSON object per line
const fileMemory = new FileMemory({ filePath: './memory.jsonl' });

// Stores what its policies select; with a summarizer it also shortens long
// messages, and the older half of its entries once there are 50
const writer = new Agent({ instructions: 'You summarise conversations.' });
const autoMemory = new AutoMemory({ summaryThreshold: 50, summarizer: createLLMSummarizer(writer) });
```

### 7.2 Memory with Agent

```typescript
import { Agent, db } from 'praisonai';

const agent = new Agent({
  instructions: "You are a helpful assistant",
  db: db("sqlite:./data.db"),
  sessionId: "conversation-123",
  memory: true
});
```

---

## 8. Hooks & Callbacks

### 8.1 Agent Hooks

```typescript
import { Agent } from 'praisonai';

const agent = new Agent({
  instructions: 'Be helpful',
  hooks: {
    agent_start: () => console.log('Starting'),
    pre_tool_call: (context) => { console.log('Calling a tool'); return context; } // null blocks the call
  }
});
```

### 8.2 Workflow Hooks

```typescript
import { createWorkflowHooks } from 'praisonai';

const hooks = createWorkflowHooks({
  onStepStart: (step) => console.log('Step', step),
  onWorkflowComplete: (workflow) => console.log('Done', workflow)
});
```

---

## 9. Workflows

### 9.1 Steps

`AgentFlow` is the class; `Workflow` is an alias. A step can be a function, an Agent, `parallel()`, `route()`, `loop()`, `repeatPattern()` or `pause()`. `.step(name, ...)` takes a function or an Agent; `addStep()` takes any of them.

```typescript
import { Agent, AgentFlow } from 'praisonai';

const writer = new Agent({ instructions: 'You write short articles.' });

const flow = new AgentFlow('article')
  .step('facts', async (topic) => `Three facts about ${topic}`)
  .step('write', async (facts) => writer.chat(`Write an article from: ${facts}`));

const { output } = await flow.run('tea');
```

### 9.2 Loop Pattern

```typescript
import { Agent, loop } from 'praisonai';

const greeter = new Agent({ instructions: 'You greet people.' });
const { results } = await loop(greeter, { over: 'people', parallel: true }).run({ people: ['Ada', 'Bob'] });
```

### 9.3 Repeat Pattern

```typescript
import { Agent, repeatPattern } from 'praisonai';

const editor = new Agent({ instructions: 'You improve the text. Say DONE when it is good.' });
const polish = repeatPattern(editor, {
  until: ({ lastResult }) => String(lastResult).includes('DONE'),
  maxIterations: 3
});
const result = await polish.run('Teh text to improve');
```

---

## 10. MCP (Model Context Protocol)

### 10.1 MCP Client

```typescript
import { createMCPClient } from 'praisonai';

const client = createMCPClient({
  transport: 'stdio',
  command: 'npx',
  args: ['-y', '@modelcontextprotocol/server-filesystem', '/path']
});

await client.connect();
const tools = await client.listTools();
const result = await client.callTool('read_file', { path: '/file.txt' });
```

### 10.2 MCP Server

```typescript
import { createMCPServer } from 'praisonai';

const server = createMCPServer({
  name: 'my-server',
  version: '1.0.0',
  tools: [myTool1, myTool2]
});

await server.start({ stdio: true });
```

---

## 11. Observability

### 11.1 External Adapters

```typescript
import { createObservabilityAdapter, setObservabilityAdapter } from 'praisonai';

// Reads LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY
setObservabilityAdapter(await createObservabilityAdapter('langfuse'));
```

### 11.2 Supported Platforms

- Langfuse, LangSmith, LangWatch
- Arize, Axiom, Braintrust
- Helicone, Laminar, Maxim
- Patronus, Scorecard, SignOz
- Traceloop, Weave

---

## 12. Guardrails

A guardrail checks the answer of an Agent before you get it. It may be a function, a rule in words that a model judges, or a `guardrail()`.

```typescript
import { Agent, guardrail } from 'praisonai';

const noPrices = guardrail({
  name: 'no-prices',
  check: (answer) => /[$€£]\d/.test(answer)
    ? { status: 'failed', message: 'Do not name a price.' }
    : { status: 'passed' }
});

const agent = new Agent({
  instructions: 'Be helpful',
  guardrails: [noPrices, 'The answer is polite'],
  maxGuardrailRetries: 2
});
```

---

## 13. Specialized Agents

### 13.1 Available Agent Types

| Agent | Purpose |
|-------|---------|
| `Agent` | Base agent for general tasks |
| `AudioAgent` | Speech synthesis and transcription |
| `VideoAgent` | Video generation and analysis |
| `VisionAgent` | Image analysis and understanding |
| `CodeAgent` | Code generation and execution |
| `DeepResearchAgent` | Multi-step research workflows |
| `RouterAgent` | Route requests to appropriate agents |
| `ContextAgent` | Context-aware responses |

### 13.2 Example: AudioAgent

```typescript
import { createAudioAgent } from 'praisonai';

const audioAgent = createAudioAgent({ provider: 'openai', voice: 'alloy' });

// Text to speech
const { audio } = await audioAgent.speak("Hello, world!");

// Speech to text
const { text } = await audioAgent.transcribe('./question.mp3');
```

---

## 14. CLI Commands

### 14.1 Basic Usage

```bash
# Install globally
npm install -g praisonai

# Chat with an agent
praisonai-ts chat "Hello"

# Multi-agent
praisonai-ts agents run "Research and summarise AI news"

# List every command
praisonai-ts help
```

### 14.2 Command Categories

| Category | Commands |
|----------|----------|
| **Agent** | `chat`, `run`, `agent`, `auto`, `research`, `interactive` |
| **Multi-Agent** | `agents run`, `workflow`, `flow`, `handoff`, `router` |
| **Tools** | `tools list`, `tools info`, `skills list`, `skills discover` |
| **Memory** | `memory list`, `memory add`, `memory search`, `memory clear`, `session`, `knowledge` |
| **MCP** | `mcp list`, `mcp add`, `mcp remove`, `mcp start`, `mcp stop` |
| **Quality** | `eval accuracy`, `eval performance`, `eval reliability`, `guardrail check`, `benchmark` |
| **Models** | `providers`, `llm providers`, `llm test`, `llm validate`, `embed`, `image` |

The source of truth is `src/cli/spec/cli-spec.ts` (`COMMANDS`). There is no `serve` command in the TypeScript CLI. `gateway start` and `gateway doctor` read Python's `gateway.yaml` through `src/gateway/config.ts`. A running gateway holds Python's lock file (`src/gateway/pid-lock.ts`), which `gateway stop` and `gateway status` read.

---

## 15. Testing

### 15.1 Test Structure

```
tests/
├── unit/              # Unit tests
├── integration/       # Integration tests
├── cli/               # CLI tests
├── tools/             # Tool tests
├── live/              # Real provider calls (opt-in)
├── runtimes/          # Run against the packed tarball, with its size limits
├── development/       # Development test scripts
├── fixtures/, helpers/, __mocks__/
└── jest.setup.ts
```

### 15.2 Run Tests

```bash
# Types of src/ and tests/ (jest compiles without checking them)
npx tsc -p tsconfig.test.json

# All tests
npm test

# With coverage
npm test -- --coverage

# Specific test file
npm test -- tests/unit/agent.test.ts

# What a user installs: pack, install, run, and compare its size with tests/runtimes/limits.json
node scripts/check-package.mjs
```

Script a model offline with `praisonai/testing` (`src/testing.ts`), in our own tests too.

---

## 16. Dependencies

### 16.1 Required Dependencies

```json
{
  "dependencies": {
    "@modelcontextprotocol/sdk": "^1.32.0",
    "fast-xml-parser": "^5.12.2",
    "openai": "^6.49.0"
  }
}
```

### 16.2 Optional Peer Dependencies

Every other package the SDK can use is an optional peer: named in `peerDependencies` and in `peerDependenciesMeta` with `"optional": true`. npm installs none of them. Whoever uses the feature installs the package, and a missing one gives the exact install command.

- Vendor SDKs whose API the code depends on list the majors that were tried, such as `"ai": "^4.0.0 || ^5.0.0 || ^6.0.0 || ^7.0.0"`.
- General packages an app may already have at any version (`chalk`, `express`, `pg`, `better-sqlite3`) use `*`: npm refuses to install the SDK when a range does not match the app's own version.
- A new literal `import('x')` of a package that is not a dependency needs an entry here. `tests/unit/packaging/manifest.test.ts` checks it. Without the entry, Vite cannot build an app that lacks the package.

Nothing goes in `optionalDependencies`: npm installs those for everyone.

### 16.3 Bundle Size

`"sideEffects": false` lets a bundler drop what an app does not use, so a module must not register anything when it is imported. `praisonai/core` is the small entry (Agent, AgentTeam, Task, tools, handoffs). The Node modules it can reach are listed under `browser` in `package.json`, and `npm run check:webview` fails on any other.

`package.json` is the source of truth; update this section when it changes. Node `>=18`.

---

## 17. Quick Reference

### 17.1 Core Imports

```typescript
// Most common
import { Agent, AgentTeam, Task, tool, tools } from 'praisonai';

// Memory
import { Memory, FileMemory, AutoMemory, db } from 'praisonai';

// Hooks
import { HooksManager, createWorkflowHooks } from 'praisonai';

// MCP
import { MCPClient, MCPServer, createMCPClient } from 'praisonai';

// Observability
import { createObservabilityAdapter, setObservabilityAdapter } from 'praisonai';

// Specialized agents
import { AudioAgent, VideoAgent, VisionAgent, CodeAgent } from 'praisonai';

// Workflows
import { AgentFlow, parallel, route, loop, repeatPattern } from 'praisonai';

// RAG
import { RAG, createRAG, Knowledge } from 'praisonai';

// Eval
import { Evaluator, EvalSuite, createEvaluator } from 'praisonai';
```

### 17.2 File Locations

| What | Where |
|------|-------|
| Agent class | `src/agent/simple.ts` |
| Tool decorator | `src/tools/decorator.ts` |
| Tool registry | `src/tools/registry/index.ts` |
| Built-in tools | `src/tools/builtins/` |
| Hook system | `src/hooks/` |
| Memory | `src/memory/` |
| Workflows | `src/workflows/` |
| MCP | `src/mcp/` |
| LLM providers | `src/llm/providers/` |
| Observability | `src/observability/` |

---

## 18. Naming Conventions

```typescript
// Registration/Mutation
registerTool()       // Register tool to registry
addHook()            // Add hook to manager

// Retrieval
getTool()            // Single tool by name
getRegistry()        // Get global registry
listTools()          // All tools

// Creation
createAgent()        // Factory function
createMCPClient()    // Factory function

// Types & Interfaces
interface AgentConfig { }     // Configuration
interface AgentCallbacks { }  // Callbacks
type AgentResult = { }        // Result type

// Classes
class Agent { }               // Main class
class FunctionTool { }        // Tool class
class ToolRegistry { }        // Registry class
```

---

## 19. CLI Parity Requirement

Every feature implemented must have a corresponding CLI representation:

```typescript
// Pattern: If you add an API, add a CLI command
// Feature: Agent memory
// API: await agent.clearMemory()
// CLI: praisonai-ts memory clear --user-id <name>
```

| Feature | API | CLI Equivalent |
|---------|-----|----------------|
| Chat | `agent.chat(prompt)` | `praisonai-ts chat` |
| Multi-agent | `team.start(task)` | `praisonai-ts agents run` |
| Memory | `memory.search(query)` | `praisonai-ts memory search` |

---

## 20. Verification Checklist

For every feature/change, verify:

- [ ] **Tests pass**: `npm test`
- [ ] **TypeScript compiles**: `npm run build`, and with the tests `npx tsc -p tsconfig.test.json`
- [ ] **Lint clean**: `npm run lint`
- [ ] **Package shape**: `npm run verify:dist` after a build; `npm run check:examples` when examples change; `npm run check:docs -- README.md ../../../PraisonAIDocs/docs/js` when a public name or option changes
- [ ] **Parity gates pass** (§25): exports, signatures, behaviour
- [ ] **No heavy imports at top-level**: Check lazy loading
- [ ] **Async-safe**: Proper Promise handling
- [ ] **Multi-agent safe**: No shared mutable state
- [ ] **CLI works**: Command appears in `--help`
- [ ] **Docs updated**: JSDoc with examples

---

## 21. Documentation Standards

### 21.1 JSDoc Comments

All public APIs must have JSDoc with examples:

```typescript
/**
 * Creates an agent with the given configuration.
 *
 * @param config - Agent configuration
 * @returns Configured agent instance
 *
 * @example
 * ```typescript
 * const agent = new Agent({
 *   instructions: "Be helpful"
 * });
 * const response = await agent.chat("Hello");
 * ```
 */
export class Agent { }
```

### 21.2 Mermaid Diagrams

Use two-color scheme for architecture diagrams:
- **Dark Red (#8B0000)**: Agents, inputs, outputs
- **Teal (#189AB4)**: Tools, utilities

```mermaid
graph LR
    A[Agent]:::agent --> B[Tool]:::tool
    B --> C[Result]:::agent
    classDef agent fill:#8B0000,color:#fff
    classDef tool fill:#189AB4,color:#fff
```

### 21.3 Beginner-Friendly

Documentation should make users feel: *"With just a few lines of code, I can do this!"*

```typescript
// 3 lines to chat with AI
const agent = new Agent({ instructions: "Be helpful" });
const response = await agent.chat("Hello");
console.log(response);
```

---

## 22. Free Core / Paid Upgrade Path

Design features so that:

| Aspect | Guideline |
|--------|------------|
| **Core remains free** | Essential agent functionality always open source |
| **Clear upgrade path** | Support, cloud, managed services as paid options |
| **Reduces friction** | Features reduce production risk, not just add functionality |
| **Safe by default** | Simple to adopt, hard to misuse |

---

## 23. Implementation Checklist

For every feature/change:

- [ ] **TypeScript-first**: Full type definitions with generics
- [ ] **No new deps**: Use optional dependencies only
- [ ] **Lazy imports**: Heavy deps imported inside functions
- [ ] **Naming**: Follow conventions (create*, get*, XConfig)
- [ ] **Tests**: Write unit tests in `tests/`
- [ ] **Docs**: Update this file and Mintlify docs
- [ ] **Examples**: Add to `examples/` directory
- [ ] **Async-safe**: Support async/await patterns
- [ ] **Error handling**: Use custom error classes

---

## 24. Design Goals

> Make PraisonAI the **best TypeScript agent framework in the world**

1. **Simpler** than competitors (fewer concepts, cleaner API)
2. **More extensible** (registry-driven, plugin-ready)
3. **Faster** (lazy loading, AI SDK integration)
4. **Type-safe** (full TypeScript support)
5. **Production-ready** (observability, guardrails, MCP)

---

## 25. Python Parity

This TypeScript SDK maintains feature parity with the Python SDK:

| Python | TypeScript | Notes |
|--------|------------|-------|
| `Agent` | `Agent` | Same API |
| `Agents` | `AgentTeam` | `Agents` is alias |
| `Task` | `Task` | Same API |
| `@tool` | `tool()` | Function vs decorator |
| `Memory` | `Memory`, `FileMemory` | Same concepts |
| `Hooks` | `HooksManager` | Same events |
| `Knowledge` | `Knowledge`, `RAG` | Same features |

### 25.1 Parity gates (CI: `.github/workflows/parity-gate.yml`)

Three generated reports, each stricter than the last. Do not edit them by hand.

| Report | Question it answers | Check locally (from the repo root) |
|--------|---------------------|-------------------------------------|
| `PARITY.md`, `FEATURE_PARITY_TRACKER.json` | Is the name exported? | `python3 src/praisonai/scripts/generate_parity_tracker.py --check` |
| `SIGNATURE_PARITY.md`, `signature-parity.json` | Does each Python parameter exist, with the same required-ness and default? | `PYTHONPATH=src/praisonai python3 -m praisonai._dev.parity.signatures --check` |
| `BEHAVIOUR_PARITY.md`, `behaviour-parity.json` | Is an accepted option acted on? The count may only go down. | `PYTHONPATH=src/praisonai python3 -m praisonai._dev.parity.behaviour --check` |

Rules:

- Use the same name as Python (camelCase of the snake_case name). Add an alias only when Python has one.
- Do not accept an option and ignore it. If it cannot be honoured yet, record it in the `UNHONOURED_OPTIONS` ledger so the behaviour gate counts it.
- A default that differs from Python is a bug unless it has a waiver, with a reason and owner, in `src/praisonai/praisonai/_dev/parity/signatures/waivers.yaml`. (`rules.yaml` in the same folder only defines normalisation and equivalent representations.)
- Regenerate the reports in the same PR as the change. The names generator writes when run without flags (`python3 src/praisonai/scripts/generate_parity_tracker.py`); the signature and behaviour modules take `--write` instead of `--check`.

---

*This document is the source of truth for the PraisonAI TypeScript SDK architecture and design principles.*
