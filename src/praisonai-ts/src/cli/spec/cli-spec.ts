/**
 * PraisonAI CLI Specification - TypeScript Runtime
 * Parsed and validated spec from cli-spec.v1.yaml
 */

export const CLI_SPEC_VERSION = '1.0.0';

export interface CommandArg {
  name: string;
  type: 'string' | 'integer' | 'boolean';
  required: boolean;
  position?: number;
  description?: string;
}

export interface CommandFlag {
  name: string;
  short?: string;
  type: 'string' | 'integer' | 'boolean';
  default?: string | number | boolean;
  enum?: string[];
  description?: string;
  required?: boolean;
  /** It may also be given without a value: the next word is its value only when it ends with this. */
  optionalValue?: string;
  /** The number may be below 0, as in `--priority -1`. */
  signed?: boolean;
}

export interface Subcommand {
  description: string;
  /** After this many arguments the rest belongs to another program, dashes included. */
  literalFrom?: number;
  args?: CommandArg[];
  flags?: CommandFlag[];
}

export interface Command {
  description: string;
  args?: CommandArg[];
  flags?: CommandFlag[];
  subcommands?: Record<string, Subcommand>;
}

const EVAL_AGENT_FLAGS: CommandFlag[] = [
  { name: 'agent', short: 'a', type: 'string', description: 'A YAML file with the agent to test (the first in it)' },
  { name: 'llm', type: 'string', description: 'Model of the agent' }
];
const MODEL_FLAG: CommandFlag = { name: 'model', short: 'm', type: 'string', description: 'Model to use' };
const EVAL_PROMPT_FLAGS: CommandFlag[] = [{ name: 'prompt', type: 'string', description: 'Another name for --input' }, MODEL_FLAG];

export const COMMANDS: Record<string, Command> = {
  chat: {
    description: 'Chat with an AI agent',
    args: [
      { name: 'prompt', type: 'string', required: true, position: 0 }
    ],
    flags: [
      { name: 'model', short: 'm', type: 'string', description: 'Model to use (e.g., openai/gpt-6-luna)' },
      { name: 'stream', short: 's', type: 'boolean', default: false, description: 'Enable streaming output' },
      { name: 'session', type: 'string', description: 'Session ID for conversation continuity' },
      { name: 'tools', short: 't', type: 'string', description: 'Comma-separated list of tools' },
      { name: 'memory', type: 'boolean', description: 'Use what was saved with "memory add"' },
      { name: 'knowledge', type: 'boolean', description: 'Use what was saved with "knowledge add"' },
      { name: 'mcp', type: 'string', description: 'Use the tools of these MCP servers (comma-separated names from "mcp add", or all)' },
      { name: 'user-id', type: 'string', description: 'Whose memories to use' }
    ]
  },
  run: {
    description: 'Run an agent with a task',
    args: [
      { name: 'task', type: 'string', required: false, position: 0, description: 'What the agent should do. Not needed with --resume, --interrupted and --delete-ended' }
    ],
    flags: [
      { name: 'agent', short: 'a', type: 'string', description: 'YAML or JSON file that describes the agent: name, instructions, role, goal, backstory, model, tools' },
      { name: 'model', short: 'm', type: 'string', description: 'Model to use' },
      { name: 'session', type: 'string', description: 'Session ID for conversation continuity' },
      { name: 'tools', short: 't', type: 'string', description: 'Comma-separated list of tools' },
      { name: 'memory', type: 'boolean', description: 'Use what was saved with "memory add"' },
      { name: 'knowledge', type: 'boolean', description: 'Use what was saved with "knowledge add"' },
      { name: 'mcp', type: 'string', description: 'Use the tools of these MCP servers (comma-separated names from "mcp add", or all)' },
      { name: 'user-id', type: 'string', description: 'Whose memories to use' },
      { name: 'durable', type: 'boolean', description: 'Write down each step, so that the run can go on after a crash' },
      { name: 'resume', type: 'string', description: 'Go on with the run that has this id. Give the same --agent, --tools and --session as before' },
      { name: 'interrupted', type: 'boolean', description: 'List the runs that did not end' },
      { name: 'delete-ended', type: 'boolean', description: 'Remove all runs that have ended from the journal, also those of other agents and programs. Stands alone' }
    ]
  },
  workflow: {
    description: 'Execute a multi-agent workflow',
    args: [
      { name: 'file', type: 'string', required: true, position: 0, description: 'Workflow YAML file path' },
      { name: 'input', type: 'string', required: false, position: 1, description: 'What the workflow works on: {{input}} in the file' }
    ],
    flags: [
      { name: 'parallel', type: 'boolean', default: false, description: 'Run workflow steps in parallel where possible' },
      { name: 'model', short: 'm', type: 'string', description: 'Model of the agents that name none' },
      { name: 'trace', type: 'boolean', default: false, description: 'Print what ran and how long it took to stderr' },
      { name: 'cache', type: 'string', optionalValue: '.json', description: 'Take the steps that were finished before with the same input from this .json file, also those of a run that ended well. Delete the file to begin anew. Default: one in ~/.praisonai/runs' },
      { name: 'answer', type: 'string', description: 'What to answer the pause at which the workflow waits, as JSON or text. Needs the --cache and the input it was started with' },
      { name: 'pause-id', type: 'string', description: 'With --answer: the id of the pause it is for, so that an answer sent twice does not count for the next pause' }
    ]
  },
  agents: {
    description: 'Run multi-agent orchestration',
    args: [
      { name: 'task', type: 'string', required: false, position: 0, description: 'Task for agents to complete' }
    ],
    subcommands: {
      run: { description: 'Run multiple agents', args: [{ name: 'task', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'agents', short: 'a', type: 'string', description: 'Comma-separated agent instructions' },
      { name: 'process', type: 'string', enum: ['sequential', 'parallel'], default: 'sequential', description: 'Process mode' },
      { name: 'model', short: 'm', type: 'string', description: 'Model for all agents' }
    ]
  },
  eval: {
    description: 'Evaluate agent performance',
    subcommands: {
      accuracy: {
        description: 'Ask an agent, and let a model judge the answer (exits with 1 when it fails)',
        flags: [
          { name: 'input', short: 'i', type: 'string', required: true, description: 'The question' },
          { name: 'prompt', type: 'string', description: 'Another name for --input' },
          { name: 'expected', short: 'e', type: 'string', required: true, description: 'The answer it should mean' },
          { name: 'iterations', short: 'n', type: 'integer', default: 1 },
          { name: 'threshold', short: 't', type: 'string', default: '7', description: 'Average score to pass, up to 10' },
          { name: 'model', short: 'm', type: 'string', description: 'Model of the judge, and of the agent unless --llm is given' },
          ...EVAL_AGENT_FLAGS
        ]
      },
      performance: {
        description: 'Run performance benchmark',
        flags: [
          { name: 'input', short: 'i', type: 'string', description: 'What to ask' },
          { name: 'iterations', short: 'n', type: 'integer', default: 10 },
          { name: 'warmup', short: 'w', type: 'integer', default: 2 },
          ...EVAL_PROMPT_FLAGS,
          ...EVAL_AGENT_FLAGS
        ]
      },
      reliability: {
        description: 'Check that the model calls the expected tools',
        flags: [
          { name: 'input', short: 'i', type: 'string', required: true, description: 'The question that should make the model call the tools' },
          { name: 'expected-tools', type: 'string', description: 'Comma-separated tools it must call' },
          { name: 'forbidden-tools', type: 'string', description: 'Comma-separated tools it must not call' },
          ...EVAL_PROMPT_FLAGS,
          ...EVAL_AGENT_FLAGS
        ]
      },
      judge: {
        description: 'Let a model score a text (exits with 1 when it fails)',
        flags: [
          { name: 'input', short: 'i', type: 'string', description: 'The text to judge' },
          { name: 'file', short: 'f', type: 'string', description: 'A file with the text to judge' },
          { name: 'expected', short: 'e', type: 'string', description: 'What it should mean' },
          { name: 'criteria', type: 'string', description: 'What it should fulfil' },
          { name: 'threshold', short: 't', type: 'string', default: '7', description: 'Score to pass, up to 10' },
          MODEL_FLAG
        ]
      },
      'list-judges': { description: 'List the kinds of judges' },
      list: { description: 'Same as list-judges' }
    }
  },
  providers: {
    description: 'List available LLM providers',
    subcommands: {
      list: { description: 'List the providers' },
      doctor: { description: 'Check which providers are set up' },
      test: { description: 'Test a provider', args: [{ name: 'provider', type: 'string', required: true, position: 0 }] },
      info: { description: 'Show one provider', args: [{ name: 'provider', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'model', short: 'm', type: 'string', description: 'With test: the model to ask' },
      { name: 'provider', type: 'string', description: 'With test and doctor: the provider, the same as the argument' },
      { name: 'base-url', type: 'string', description: 'With test: the address of the server, such as http://localhost:8000/v1' }
    ]
  },
  llm: {
    description: 'AI SDK provider management and testing',
    subcommands: {
      providers: { description: 'List available AI SDK providers' },
      test: {
        description: 'Test connectivity to a provider',
        args: [{ name: 'provider', type: 'string', required: false, position: 0 }]
      },
      validate: {
        description: 'Validate provider configuration',
        args: [{ name: 'provider', type: 'string', required: false, position: 0 }]
      },
      run: {
        description: 'Run a prompt with a specific model',
        args: [{ name: 'prompt', type: 'string', required: true, position: 0 }]
      },
      models: { description: 'List models' },
      config: { description: 'Show the configuration' },
      trace: { description: 'Run a prompt and show its trace', args: [{ name: 'prompt', type: 'string', required: false, position: 0 }] },
      tools: { description: 'Run a prompt with a tool', args: [{ name: 'prompt', type: 'string', required: false, position: 0 }] },
      json: { description: 'Run a prompt and print the answer as JSON; without one, show sample code', args: [{ name: 'prompt', type: 'string', required: false, position: 0 }] }
    },
    flags: [
      { name: 'model', short: 'm', type: 'string', description: 'Model to use (provider/model format)' },
      { name: 'stream', short: 's', type: 'boolean', default: false, description: 'Enable streaming output' },
      { name: 'timeout', type: 'integer', description: 'Request timeout in milliseconds' },
      { name: 'provider', type: 'string', description: 'Provider ID' },
      { name: 'base-url', type: 'string', description: 'With test: the address of the server, such as http://localhost:8000/v1' }
    ]
  },
  tools: {
    description: 'List or manage tools',
    subcommands: {
      list: {
        description: 'List available tools'
      },
      info: {
        description: 'Show tool information',
        args: [
          { name: 'name', type: 'string', required: true, position: 0 }
        ]
      },
      doctor: { description: 'Check packages and environment variables of the tools' },
      example: { description: 'Show a usage example', args: [{ name: 'name', type: 'string', required: true, position: 0 }] },
      add: { description: 'Save a tool from a file or an npm package', args: [{ name: 'source', type: 'string', required: true, position: 0 }] },
      test: { description: 'Test a tool', args: [{ name: 'name', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'tag', type: 'string', description: 'Show only tools with this tag' },
      { name: 'live', type: 'boolean', description: 'Call the real service in a test' }
    ]
  },
  memory: {
    description: 'Manage agent memory',
    subcommands: {
      list: { description: 'List all memories' },
      add: { description: 'Add a new memory', args: [{ name: 'content', type: 'string', required: true, position: 0 }] },
      search: { description: 'Search memories', args: [{ name: 'query', type: 'string', required: true, position: 0 }] },
      clear: { description: 'Clear all memories' }
    },
    flags: [
      { name: 'user-id', type: 'string', description: 'Whose memories to use' }
    ]
  },
  session: {
    description: 'Manage agent sessions',
    subcommands: {
      list: { description: 'List all sessions' },
      create: { description: 'Create a new session', args: [{ name: 'id', type: 'string', required: false, position: 0 }] },
      get: { description: 'Get session details', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      delete: { description: 'Delete a session', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      export: { description: 'Export session data', args: [{ name: 'id', type: 'string', required: true, position: 0 }] }
    }
  },
  knowledge: {
    description: 'Manage knowledge base',
    subcommands: {
      add: { description: 'Add a text, a file (text, PDF, Word, Excel or PowerPoint), a folder or a web page', args: [{ name: 'source', type: 'string', required: true, position: 0 }] },
      search: { description: 'Search knowledge base', args: [{ name: 'query', type: 'string', required: true, position: 0 }] },
      list: { description: 'List all knowledge entries' },
      clear: { description: 'Remove every knowledge entry' }
    }
  },
  skills: {
    description: 'Manage agent skills',
    subcommands: {
      list: { description: 'List loaded skills' },
      discover: { description: 'Discover skills in directory', args: [{ name: 'path', type: 'string', required: false, position: 0 }] },
      validate: { description: 'Validate a skill', args: [{ name: 'path', type: 'string', required: true, position: 0 }] },
      info: { description: 'Show skill information', args: [{ name: 'name', type: 'string', required: true, position: 0 }] }
    }
  },
  mcp: {
    description: 'Model Context Protocol management',
    subcommands: {
      list: { description: 'List registered MCP servers' },
      add: {
        description: 'Add an MCP server: a program with its arguments, or an address with --header KEY=VALUE',
        literalFrom: 2,
        args: [
          { name: 'name', type: 'string', required: true, position: 0 },
          { name: 'command', type: 'string', required: true, position: 1 }
        ]
      },
      remove: { description: 'Remove an MCP server', args: [{ name: 'name', type: 'string', required: true, position: 0 }] },
      tools: { description: 'Connect to an MCP server and list its tools', args: [{ name: 'name', type: 'string', required: false, position: 0 }] },
      run: { description: 'Run one tool of a server', args: [{ name: 'tool', type: 'string', required: false, position: 0 }] },
      resources: { description: 'List the resources of a server', args: [{ name: 'name', type: 'string', required: false, position: 0 }] },
      prompts: { description: 'List the prompts of a server', args: [{ name: 'name', type: 'string', required: false, position: 0 }] },
      test: { description: 'Connect to a server and show what it offers', args: [{ name: 'name', type: 'string', required: false, position: 0 }] },
      info: { description: 'The same as test', args: [{ name: 'name', type: 'string', required: false, position: 0 }] },
      start: { description: 'Run an MCP server here until it is stopped', args: [{ name: 'name', type: 'string', required: true, position: 0 }] },
      stop: { description: 'Stop an MCP server', args: [{ name: 'name', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'command', type: 'string', description: 'A server that is not saved: its command line' },
      { name: 'url', type: 'string', description: 'A server that is not saved: its address' },
      { name: 'server', type: 'string', description: 'With run: the name of a saved server' },
      { name: 'tool', type: 'string', description: 'With run: the tool, the same as the first argument' },
      { name: 'args', type: 'string', description: 'With run: the input of the tool, as JSON' },
      { name: 'transport', type: 'string', description: 'For --url: auto, sse or http-streaming' }
    ]
  },
  auto: {
    description: 'Auto-generate agents from topic',
    args: [{ name: 'topic', type: 'string', required: true, position: 0 }],
    flags: [
      { name: 'pattern', type: 'string', enum: ['sequential', 'parallel', 'routing', 'orchestrator-workers', 'evaluator-optimizer'], description: 'Agent pattern (sequential, parallel, routing, orchestrator-workers, evaluator-optimizer)' },
      { name: 'agents', type: 'integer', description: 'Most agents to generate, 1 to 10 (default 3)' },
      MODEL_FLAG
    ]
  },
  image: {
    description: 'Image generation and analysis',
    subcommands: {
      generate: { description: 'Generate image from text', args: [{ name: 'prompt', type: 'string', required: true, position: 0 }] },
      analyze: { description: 'Analyze an image', args: [{ name: 'url', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'size', type: 'string', description: 'Image size' },
      { name: 'quality', type: 'string', description: 'Image quality' },
      { name: 'style', type: 'string', description: 'Image style' },
      { name: 'file', type: 'string', description: 'Where to save the generated image' },
      { ...MODEL_FLAG, description: 'With analyze: the model that looks at the image' }
    ]
  },
  research: {
    description: 'Deep research on a topic',
    args: [{ name: 'query', type: 'string', required: true, position: 0 }],
    flags: [
      { name: 'depth', type: 'integer', description: 'Most rounds of searching; with OpenAI, most tool calls' },
      { name: 'max-sources', type: 'integer', description: 'Most sources to list' },
      MODEL_FLAG
    ]
  },
  guardrail: {
    description: 'Content validation and safety',
    subcommands: {
      check: { description: 'Check content against guardrails', args: [{ name: 'content', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'criteria', type: 'string', description: 'Custom validation criteria' },
      MODEL_FLAG
    ]
  },
  telemetry: {
    description: 'Usage monitoring and analytics',
    subcommands: {
      status: { description: 'Show telemetry status' },
      enable: { description: 'Enable telemetry' },
      disable: { description: 'Disable telemetry' },
      clear: { description: 'Clear telemetry data' },
      export: { description: 'Export telemetry data' }
    }
  },
  approval: {
    description: 'Tool approval management (AI SDK v6 parity)',
    subcommands: {
      status: { description: 'Show approval status' },
      pending: { description: 'List pending approval requests' },
      approve: { description: 'Approve a pending request', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      deny: { description: 'Deny a pending request', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      cancel: { description: 'Cancel a pending request', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      'cancel-all': { description: 'Cancel all pending requests' },
      'auto-approve': { description: 'Auto-approve a tool', args: [{ name: 'tool', type: 'string', required: true, position: 0 }] },
      'auto-deny': { description: 'Auto-deny a tool', args: [{ name: 'tool', type: 'string', required: true, position: 0 }] },
      interactive: { description: 'Start interactive approval mode' }
    },
    flags: [
      { name: 'timeout', type: 'integer', description: 'Approval timeout in ms' }
    ]
  },
  planning: {
    description: 'Task planning and todo management',
    subcommands: {
      create: { description: 'Create a new plan', args: [{ name: 'name', type: 'string', required: true, position: 0 }] },
      todo: { description: 'Manage todo items' },
      list: { description: 'List saved plans' }
    }
  },
  'query-rewrite': {
    description: 'Rewrite queries for better search results',
    args: [{ name: 'query', type: 'string', required: true, position: 0 }],
    flags: [
      { name: 'strategy', type: 'string', description: 'Rewrite strategy (auto, basic, hyde, step_back, sub_queries, multi_query, contextual, expand, simplify, decompose, rephrase)' },
      { name: 'count', type: 'integer', description: 'How many queries the multi_query strategy writes (default 5)' },
      MODEL_FLAG
    ]
  },
  'prompt-expand': {
    description: 'Expand prompts with more detail',
    args: [{ name: 'prompt', type: 'string', required: true, position: 0 }],
    flags: [
      { name: 'strategy', type: 'string', description: 'Expand strategy (detail, context, examples, constraints, auto)' },
      MODEL_FLAG
    ]
  },
  router: {
    description: 'Route requests to appropriate agents',
    subcommands: {
      analyze: { description: 'Analyze input and suggest routing', args: [{ name: 'input', type: 'string', required: true, position: 0 }] }
    }
  },
  context: {
    description: 'Manage conversation context',
    subcommands: {
      chat: { description: 'Chat with context management', args: [{ name: 'message', type: 'string', required: true, position: 0 }] },
      summarize: { description: 'Summarize context', args: [{ name: 'text', type: 'string', required: true, position: 0 }] },
      create: { description: 'Start a new saved context' },
      add: { description: 'Add content', args: [{ name: 'content', type: 'string', required: true, position: 0 }] },
      stats: { description: 'Show items and tokens' },
      budget: { description: 'Show or set the token budget' },
      optimize: { description: 'Remove or shorten items to fit the budget' },
      build: { description: 'Print the context' },
      clear: { description: 'Remove every item' }
    },
    flags: [
      { name: 'max-messages', type: 'integer', description: 'Maximum messages in context' },
      { name: 'budget', type: 'integer', description: 'Token budget' },
      { name: 'priority', type: 'string', description: 'Priority of added content, from 0 to 1' },
      { name: 'target', type: 'integer', description: 'Tokens to keep when optimizing' },
      { name: 'strategy', type: 'string', description: 'Optimization strategy' },
      { name: 'model', short: 'm', type: 'string', description: 'With chat and summarize: the model to use' }
    ]
  },
  handoff: {
    description: 'Agent handoff management',
    subcommands: {
      info: { description: 'Show handoff feature information' }
    }
  },
  vector: {
    description: 'Vector store management',
    subcommands: {
      info: { description: 'Show vector store information' },
      providers: { description: 'List available vector store providers' },
      add: { description: 'Add a text', args: [{ name: 'text', type: 'string', required: true, position: 0 }] },
      search: { description: 'Search the saved texts', args: [{ name: 'query', type: 'string', required: true, position: 0 }] },
      list: { description: 'List the saved texts' },
      stats: { description: 'Show how many texts are saved' },
      clear: { description: 'Remove every saved text' }
    },
    flags: [
      { name: 'store', type: 'string', description: 'memory, the only store that the CLI can use' }
    ]
  },
  observability: {
    description: 'Monitoring and tracing',
    subcommands: {
      info: { description: 'Show observability information' },
      providers: { description: 'List available observability providers' },
      list: { description: 'List available providers' },
      doctor: { description: 'Check configured providers' },
      test: { description: 'Test a provider' }
    },
    flags: [
      { name: 'tool', type: 'string', description: 'With doctor and test: the provider, the same as the argument' }
    ]
  },
  voice: {
    description: 'Text-to-speech and speech-to-text',
    subcommands: {
      info: { description: 'Show voice feature information' },
      providers: { description: 'List available voice providers' },
      speak: { description: 'Turn text into speech', args: [{ name: 'text', type: 'string', required: true, position: 0 }] },
      transcribe: { description: 'Turn a recording into text', args: [{ name: 'file', type: 'string', required: true, position: 0 }] },
      voices: { description: 'List voices' }
    },
    flags: [
      { name: 'voice', type: 'string', description: 'With speak: the voice, such as alloy' },
      { name: 'model', short: 'm', type: 'string', description: 'Speech or transcription model' },
      { name: 'file', type: 'string', description: 'With speak: where to save the speech' }
    ]
  },
  reranker: {
    description: 'Document reranking',
    subcommands: {
      info: { description: 'Show reranker information' },
      providers: { description: 'List available reranker providers' }
    }
  },
  'graph-rag': {
    description: 'Graph-based retrieval augmented generation',
    subcommands: {
      add: { description: 'Add a document to the graph', args: [{ name: 'id', type: 'string', required: true, position: 0 }, { name: 'text', type: 'string', required: true, position: 1 }] },
      relate: { description: 'Say how two documents relate', args: [{ name: 'source', type: 'string', required: true, position: 0 }, { name: 'type', type: 'string', required: true, position: 1 }, { name: 'target', type: 'string', required: true, position: 2 }] },
      search: { description: 'Find documents and those they lead to', args: [{ name: 'query', type: 'string', required: true, position: 0 }] },
      list: { description: 'Show the whole graph' },
      info: { description: 'Show Graph RAG information' }
    }
  },
  cache: {
    description: 'Caching management',
    subcommands: {
      info: { description: 'Show cache information' },
      providers: { description: 'List available cache providers' },
      set: { description: 'Cache a value', args: [{ name: 'key', type: 'string', required: true, position: 0 }, { name: 'value', type: 'string', required: true, position: 1 }] },
      get: { description: 'Get a cached value', args: [{ name: 'key', type: 'string', required: true, position: 0 }] },
      delete: { description: 'Delete a cached entry', args: [{ name: 'key', type: 'string', required: true, position: 0 }] },
      list: { description: 'List all cached entries' },
      stats: { description: 'Show cache statistics' },
      clear: { description: 'Clear all cache entries' }
    },
    flags: [
      { name: 'ttl', type: 'integer', description: 'Seconds to keep the entry' }
    ]
  },
  db: {
    description: 'Database adapter management',
    subcommands: {
      info: { description: 'Show database adapter information' },
      adapters: { description: 'List available database adapters' },
      connect: { description: 'Connect to a database', args: [{ name: 'url', type: 'string', required: true, position: 0 }] },
      test: { description: 'Test a database connection', args: [{ name: 'url', type: 'string', required: true, position: 0 }] }
    }
  },
  gateway: {
    description: 'Run the agents and chat bots of a gateway.yaml',
    subcommands: {
      start: {
        description: 'Run the gateway until it is stopped',
        flags: [{ name: 'no-watch', type: 'boolean', description: 'Do not look for changes of the file' }]
      },
      stop: {
        description: 'End the running gateway',
        flags: [{ name: 'force', type: 'boolean', description: 'End it at once if it does not end by itself within 10 seconds' }]
      },
      status: { description: 'Say whether the gateway answers, since when, and which bots run' },
      doctor: { description: 'Check the file, the address and the token of each bot' }
    },
    flags: [
      { name: 'config', type: 'string', description: 'The gateway.yaml' },
      { name: 'host', type: 'string', description: 'Address of the gateway. With start and doctor: in place of the one in the file' },
      { name: 'port', type: 'integer', description: 'Port of the gateway. With start and doctor: in place of the one in the file' }
    ]
  },
  scheduler: {
    description: 'Agent task scheduling',
    subcommands: {
      create: { description: 'Create a scheduled task', args: [{ name: 'name', type: 'string', required: true, position: 0 }] },
      list: { description: 'List all scheduled tasks' },
      start: { description: 'Run the saved tasks when they are due' },
      run: { description: 'Run a task immediately', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      remove: { description: 'Remove a scheduled task', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      enable: { description: 'Enable a task', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      disable: { description: 'Disable a task', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      patterns: { description: 'Show common cron patterns' }
    },
    flags: [
      { name: 'schedule', type: 'string', description: 'When to run, in words, such as "every day at 9am" or "in 20 minutes"' },
      { name: 'cron', type: 'string', description: 'Cron expression' },
      { name: 'timezone', type: 'string', description: 'Time zone of the cron expression, such as Europe/London' },
      { name: 'interval', type: 'integer', description: 'Interval in seconds' },
      { name: 'max-runs', type: 'integer', description: 'Remove the task after this many runs' },
      { name: 'until', type: 'string', description: 'ISO time from which the task no longer runs' },
      { name: 'once', type: 'boolean', description: 'With start: run what is due now, then end' },
      { name: 'model', short: 'm', type: 'string', description: 'With start and run: the model to use' }
    ]
  },
  jobs: {
    description: 'Manage local job queues and remote runs',
    subcommands: {
      add: { description: 'Add a new job', args: [{ name: 'name', type: 'string', required: true, position: 0 }] },
      list: { description: 'List all jobs' },
      get: { description: 'Get job details', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      start: { description: 'Work through the queue until it is stopped' },
      cancel: { description: 'Cancel a job, also one that runs', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      retry: { description: 'Retry a failed job', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      process: { description: 'Process a job immediately', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      stats: { description: 'Show queue statistics' },
      cleanup: { description: 'Clean up old jobs' },
      remote: { description: 'Manage remote runs (submit, list, status, result, cancel)' }
    },
    flags: [
      { name: 'storage', type: 'string', description: 'Path to job storage file' },
      { name: 'priority', type: 'string', description: 'Job priority (low, normal, high, critical)' },
      { name: 'status', type: 'string', description: 'Filter by status' },
      { name: 'once', type: 'boolean', description: 'With start: end when no job is left' },
      { name: 'concurrency', type: 'integer', description: 'With start: how many jobs run at the same time' },
      { name: 'days', type: 'integer', description: 'With cleanup: remove jobs that ended this many days ago' },
      { name: 'server-url', type: 'string', description: 'Remote Jobs server URL (PRAISONAI_JOBS_URL)' },
      { name: 'session-id', type: 'string', description: 'Filter remote runs by session ID' },
      { name: 'page', type: 'integer', description: 'Remote list page number, starting at 1' },
      { name: 'page-size', type: 'integer', description: 'Remote runs per page, from 1 to 100' },
      { name: 'idempotency-key', type: 'string', description: 'Idempotency key for remote submit' },
      { name: 'model', short: 'm', type: 'string', description: 'With start and process: the model to use' }
    ]
  },
  kanban: {
    description: 'The shared task board, the same as in Python',
    subcommands: {
      list: { description: 'List tasks, the most important first' },
      show: { description: 'Show a task with its comments and attempts', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      create: { description: 'Create a task', args: [{ name: 'title', type: 'string', required: true, position: 0 }] },
      move: {
        description: 'Move a task to another status',
        args: [{ name: 'id', type: 'string', required: true, position: 0 }, { name: 'status', type: 'string', required: true, position: 1 }]
      },
      complete: { description: 'Mark a task as done', args: [{ name: 'id', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'board', type: 'string', description: 'Name of the board (default: default)' },
      { name: 'status', short: 's', type: 'string', description: 'With list and create: triage, todo, ready, running, blocked, review, done or archived' },
      { name: 'assignee', short: 'a', type: 'string', description: 'With list and create: who does the task' },
      { name: 'limit', short: 'l', type: 'integer', description: 'With list: how many tasks to show (default: 50)' },
      { name: 'body', type: 'string', description: 'With create: the description' },
      { name: 'priority', type: 'integer', signed: true, description: 'With create: a higher number comes first' },
      { name: 'summary', type: 'string', description: 'With complete: what was done' },
      { name: 'comment', type: 'string', description: 'With complete: a comment to add' }
    ]
  },
  checkpoints: {
    description: 'Session state checkpointing',
    subcommands: {
      create: { description: 'Create a checkpoint', args: [{ name: 'name', type: 'string', required: false, position: 0 }] },
      list: { description: 'List all checkpoints' },
      get: { description: 'Get checkpoint details', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      restore: { description: 'Restore from checkpoint', args: [{ name: 'id', type: 'string', required: false, position: 0 }] },
      delete: { description: 'Delete a checkpoint', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      export: { description: 'Export checkpoint as JSON', args: [{ name: 'id', type: 'string', required: true, position: 0 }] },
      import: { description: 'Import checkpoint from JSON', args: [{ name: 'json', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'storage', type: 'string', description: 'Path to checkpoint storage' },
      { name: 'state', type: 'string', description: 'JSON state to save' },
      { name: 'session', type: 'string', description: 'With create: the session it belongs to' },
      { name: 'metadata', type: 'string', description: 'With create: more data, as JSON' }
    ]
  },
  'fast-context': {
    description: 'Fast context retrieval',
    subcommands: {
      query: { description: 'Query for relevant context', args: [{ name: 'query', type: 'string', required: true, position: 0 }] },
      stats: { description: 'Show cache statistics' },
      clear: { description: 'Clear cache and sources' }
    },
    flags: [
      { name: 'max-tokens', type: 'integer', description: 'Maximum tokens in context' },
      { name: 'sources', type: 'string', description: 'Comma-separated source texts' }
    ]
  },
  autonomy: {
    description: 'Autonomy mode management',
    subcommands: {
      status: { description: 'Show current autonomy status' },
      set: { description: 'Set autonomy mode', args: [{ name: 'mode', type: 'string', required: true, position: 0 }] },
      policies: { description: 'Show policies for a mode', args: [{ name: 'mode', type: 'string', required: false, position: 0 }] },
      reset: { description: 'Reset autonomy state' }
    }
  },
  sandbox: {
    description: 'Safe command execution',
    subcommands: {
      exec: { description: 'Execute a command in sandbox', args: [{ name: 'command', type: 'string', required: true, position: 0 }] },
      check: { description: 'Check if command is allowed', args: [{ name: 'command', type: 'string', required: true, position: 0 }] },
      mode: { description: 'List available sandbox modes' }
    },
    flags: [
      { name: 'mode', type: 'string', description: 'Sandbox mode (disabled, basic, strict, network-isolated)' },
      { name: 'timeout', type: 'integer', description: 'Execution timeout in ms' }
    ]
  },
  'repo-map': {
    description: 'Repository structure visualization',
    subcommands: {
      tree: { description: 'Show repository tree', args: [{ name: 'path', type: 'string', required: false, position: 0 }] },
      symbols: { description: 'Extract code symbols', args: [{ name: 'path', type: 'string', required: false, position: 0 }] }
    },
    flags: [
      { name: 'depth', type: 'integer', description: 'Maximum directory depth' },
      { name: 'symbols', type: 'boolean', description: 'Include symbols in tree' }
    ]
  },
  git: {
    description: 'Git integration (read-only)',
    subcommands: {
      status: { description: 'Show repository status' },
      diff: { description: 'Show changes' },
      log: { description: 'Show recent commits' },
      branches: { description: 'List branches' },
      stash: { description: 'List stashes' }
    },
    flags: [
      { name: 'cwd', type: 'string', description: 'Working directory' },
      { name: 'staged', type: 'boolean', description: 'Show staged changes only' },
      { name: 'limit', type: 'integer', description: 'Number of commits to show' },
      { name: 'full', type: 'boolean', description: 'With diff: show the whole change' }
    ]
  },
  n8n: {
    description: 'N8N workflow integration',
    subcommands: {
      trigger: { description: 'Trigger an N8N webhook', args: [{ name: 'webhookId', type: 'string', required: true, position: 0 }] },
      export: { description: 'Export workflow to N8N format', args: [{ name: 'name', type: 'string', required: false, position: 0 }] }
    },
    flags: [
      { name: 'base-url', type: 'string', description: 'N8N base URL' },
      { name: 'api-key', type: 'string', description: 'N8N API key' },
      { name: 'steps', type: 'string', description: 'Workflow steps' },
      { name: 'pretty', type: 'boolean', description: 'With export: show it for reading' }
    ]
  },
  'external-agents': {
    description: 'External AI CLI tool integration',
    subcommands: {
      list: { description: 'List all external agents' },
      check: { description: 'Check agent availability', args: [{ name: 'name', type: 'string', required: true, position: 0 }] },
      run: { description: 'Run with external agent', args: [{ name: 'name', type: 'string', required: true, position: 0 }] }
    },
    flags: [
      { name: 'cwd', type: 'string', description: 'Working directory' }
    ]
  },
  flow: {
    description: 'Workflow flow visualization',
    subcommands: {
      show: { description: 'Display workflow as text', args: [{ name: 'steps', type: 'string', required: false, position: 0, description: 'Step names, or a workflow YAML file' }] },
      dot: { description: 'Export as DOT format', args: [{ name: 'steps', type: 'string', required: false, position: 0, description: 'Step names, or a workflow YAML file' }] }
    },
    flags: [
      { name: 'steps', type: 'string', description: 'Steps as JSON or comma-separated' },
      { name: 'boxes', type: 'boolean', description: 'Display as ASCII boxes' },
      { name: 'compact', type: 'boolean', description: 'Compact display mode' },
      { name: 'status', type: 'boolean', description: 'Show the status of each step' }
    ]
  },
  cost: {
    description: 'Token usage and cost tracking',
    subcommands: {
      summary: { description: 'Show cost summary' },
      add: { description: 'Add token usage', args: [{ name: 'model', type: 'string', required: true, position: 0 }] },
      reset: { description: 'Reset cost tracker' },
      pricing: { description: 'Show model pricing', args: [{ name: 'model', type: 'string', required: false, position: 0 }] }
    }
  },
  interactive: {
    description: 'Interactive TUI mode',
    flags: [
      { name: 'model', short: 'm', type: 'string', description: 'Model to use' },
      { name: 'prompt', type: 'string', description: 'Custom prompt string' },
      { name: 'history', type: 'string', description: 'Path to history file' },
      { name: 'session', type: 'string', description: 'Session ID: continue and save this conversation' },
      { name: 'tools', short: 't', type: 'string', description: 'Comma-separated list of tools' },
      { name: 'memory', type: 'boolean', description: 'Use what was saved with "memory add"' },
      { name: 'knowledge', type: 'boolean', description: 'Use what was saved with "knowledge add"' },
      { name: 'mcp', type: 'string', description: 'Use the tools of these MCP servers (comma-separated names from "mcp add", or all)' },
      { name: 'user-id', type: 'string', description: 'Whose memories to use' }
    ]
  },
  version: {
    description: 'Show CLI version',
    flags: []
  },
  help: {
    description: 'Show help information',
    args: [
      { name: 'command', type: 'string', required: false, position: 0 }
    ]
  },
  embed: {
    description: 'Generate embeddings',
    args: [{ name: 'text', type: 'string', required: false, position: 0, description: 'Text to embed, the same as embed text' }],
    subcommands: {
      text: { description: 'Embed text(s)', args: [{ name: 'text', type: 'string', required: true, position: 0 }] },
      file: { description: 'Embed file contents', args: [{ name: 'path', type: 'string', required: true, position: 0 }] },
      query: { description: 'Query similar texts', args: [{ name: 'query', type: 'string', required: true, position: 0 }] },
      models: { description: 'List available embedding models' }
    },
    flags: [
      { name: 'model', short: 'm', type: 'string', description: 'Embedding model to use' },
      { name: 'provider', type: 'string', description: 'Provider (openai, google, cohere, mistral, voyage)' },
      { name: 'backend', type: 'string', description: 'Backend (ai-sdk, native, auto)' },
      { name: 'save', type: 'string', description: 'Save embeddings to file' },
      { name: 'file', type: 'string', description: 'Embeddings file for query' }
    ]
  },
  benchmark: {
    description: 'Run performance benchmarks',
    subcommands: {
      run: { description: 'Run all benchmarks' },
      import: { description: 'Benchmark import time' },
      memory: { description: 'Benchmark memory usage' },
      latency: { description: 'Benchmark first-call latency' },
      streaming: { description: 'Benchmark streaming throughput' },
      embedding: { description: 'Benchmark embedding throughput' }
    },
    flags: [
      { name: 'iterations', type: 'integer', description: 'Number of iterations' },
      { name: 'backend', type: 'string', description: 'Backend to test (ai-sdk, native, both)' },
      { name: 'real', type: 'boolean', description: 'Use real API calls (requires keys)' }
    ]
  },
  hooks: {
    description: 'Manage hooks and callbacks',
    subcommands: {
      list: { description: 'List all available hook events' },
      events: { description: 'List hook events (alias for list)' },
      'display-types': { description: 'List display callback types' },
      stats: { description: 'Show hooks statistics' },
      clear: { description: 'Clear all registered callbacks' }
    }
  },
  agent: {
    description: 'Create and run a single agent',
    args: [
      { name: 'task', type: 'string', required: false, position: 0, description: 'Task for the agent to complete' }
    ],
    flags: [
      { name: 'instructions', short: 'i', type: 'string', description: 'Agent instructions' },
      { name: 'stream', short: 's', type: 'boolean', default: false, description: 'Enable streaming output' },
      { name: 'session-id', type: 'string', description: 'Session ID: continue and save this conversation' },
      { name: 'model', short: 'm', type: 'string', description: 'Model to use' },
      { name: 'tools', short: 't', type: 'string', description: 'Comma-separated list of tools' }
    ]
  }
};

export const GLOBAL_FLAGS: CommandFlag[] = [
  { name: 'verbose', short: 'v', type: 'boolean', default: false, description: 'Enable verbose output' },
  { name: 'config', short: 'c', type: 'string', description: 'Path to config file' },
  { name: 'profile', short: 'p', type: 'string', description: 'Profile name to use' },
  { name: 'output', short: 'o', type: 'string', enum: ['json', 'text', 'pretty'], default: 'pretty', description: 'Output format' },
  { name: 'json', type: 'boolean', default: false, description: 'Shorthand for --output json' },
  { name: 'db', type: 'string', description: 'Database URL for persistence (sqlite:./data.db, postgres://, redis://)' }
];

export const EXIT_CODES = {
  SUCCESS: 0,
  RUNTIME_ERROR: 1,
  INVALID_ARGUMENTS: 2,
  CONFIG_ERROR: 3,
  NETWORK_ERROR: 4,
  AUTH_ERROR: 5
} as const;

export type ExitCode = typeof EXIT_CODES[keyof typeof EXIT_CODES];

export interface SuccessOutput<T = unknown> {
  success: true;
  data: T;
  meta?: {
    duration_ms?: number;
    model?: string;
    tokens?: {
      input?: number;
      output?: number;
    };
  };
}

export interface ErrorOutput {
  success: false;
  error: {
    code: string;
    message: string;
    details?: Record<string, unknown>;
  };
}

export type CLIOutput<T = unknown> = SuccessOutput<T> | ErrorOutput;

export const ENV_VARS = {
  PRAISONAI_MODEL: 'PRAISONAI_MODEL',
  PRAISONAI_PROFILE: 'PRAISONAI_PROFILE',
  PRAISONAI_VERBOSE: 'PRAISONAI_VERBOSE',
  PRAISONAI_CONFIG: 'PRAISONAI_CONFIG',
  PRAISONAI_DB: 'PRAISONAI_DB',
  OPENAI_API_KEY: 'OPENAI_API_KEY',
  ANTHROPIC_API_KEY: 'ANTHROPIC_API_KEY',
  GOOGLE_API_KEY: 'GOOGLE_API_KEY'
} as const;

export const CONFIG_FILES = ['.praisonai.yaml', '.praisonai.json'] as const;

export interface ConfigSchema {
  model?: string;
  verbose?: boolean;
  stream?: boolean;
  profiles?: Record<string, {
    model?: string;
    verbose?: boolean;
    stream?: boolean;
  }>;
}

export function validateCommand(command: string): command is keyof typeof COMMANDS {
  return Object.prototype.hasOwnProperty.call(COMMANDS, command);
}

export function getCommandSpec(command: string): Command | undefined {
  return validateCommand(command) ? COMMANDS[command] : undefined;
}

export function getAllFlags(command: string): CommandFlag[] {
  const cmdSpec = COMMANDS[command];
  const cmdFlags = cmdSpec?.flags || [];
  return [...GLOBAL_FLAGS, ...cmdFlags];
}
