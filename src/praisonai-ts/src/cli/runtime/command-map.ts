/**
 * Every CLI command and the module that runs it.
 *
 * The specifiers are written out so that TypeScript checks them, a bundler can
 * follow them, and a command name typed by a user never becomes a path.
 * Each module is loaded only when its command runs.
 */

export type CommandModule = {
  execute: (args: string[], options: Record<string, any>) => Promise<void>;
};

export const COMMAND_LOADERS: Readonly<Record<string, () => Promise<CommandModule>>> = {
  agent: () => import('../commands/agent'),
  agents: () => import('../commands/agents'),
  approval: () => import('../commands/approval'),
  auto: () => import('../commands/auto'),
  autonomy: () => import('../commands/autonomy'),
  benchmark: () => import('../commands/benchmark'),
  cache: () => import('../commands/cache'),
  chat: () => import('../commands/chat'),
  checkpoints: () => import('../commands/checkpoints'),
  context: () => import('../commands/context'),
  cost: () => import('../commands/cost'),
  db: () => import('../commands/db'),
  embed: () => import('../commands/embed'),
  eval: () => import('../commands/eval'),
  'external-agents': () => import('../commands/external-agents'),
  'fast-context': () => import('../commands/fast-context'),
  flow: () => import('../commands/flow'),
  gateway: () => import('../commands/gateway'),
  git: () => import('../commands/git'),
  'graph-rag': () => import('../commands/graph-rag'),
  guardrail: () => import('../commands/guardrail'),
  handoff: () => import('../commands/handoff'),
  help: () => import('../commands/help'),
  hooks: () => import('../commands/hooks'),
  image: () => import('../commands/image'),
  interactive: () => import('../commands/interactive'),
  jobs: () => import('../commands/jobs'),
  kanban: () => import('../commands/kanban'),
  knowledge: () => import('../commands/knowledge'),
  llm: () => import('../commands/llm'),
  mcp: () => import('../commands/mcp'),
  memory: () => import('../commands/memory'),
  n8n: () => import('../commands/n8n'),
  observability: () => import('../commands/observability'),
  planning: () => import('../commands/planning'),
  'prompt-expand': () => import('../commands/prompt-expand'),
  providers: () => import('../commands/providers'),
  'query-rewrite': () => import('../commands/query-rewrite'),
  'repo-map': () => import('../commands/repo-map'),
  reranker: () => import('../commands/reranker'),
  research: () => import('../commands/research'),
  router: () => import('../commands/router'),
  run: () => import('../commands/run'),
  sandbox: () => import('../commands/sandbox'),
  scheduler: () => import('../commands/scheduler'),
  session: () => import('../commands/session'),
  skills: () => import('../commands/skills'),
  telemetry: () => import('../commands/telemetry'),
  tools: () => import('../commands/tools'),
  vector: () => import('../commands/vector'),
  version: () => import('../commands/version'),
  voice: () => import('../commands/voice'),
  workflow: () => import('../commands/workflow'),
};
