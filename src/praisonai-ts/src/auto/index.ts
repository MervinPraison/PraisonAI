/**
 * AutoAgents - Automatic agent generation from task descriptions
 */

import { type LLMProvider, type Message } from '../llm/providers';
import { resolveBackend } from '../llm/backend-resolver';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import { cancelledOr } from '../llm/answer-outcome';
import { Logger } from '../utils/logger';
import { setHidden } from '../utils/hidden';
import type { SimpleAgentConfig } from '../agent/simple';
import type {
  AgentTeam, AgentTeamConfig, AgentTeamStartDictOptions, AgentTeamStartOptions, AgentTeamStartOptionsInput, AgentTeamStartResultOptions,
} from '../agent/team';
import type { TeamResult } from '../agent/team-run';

/** An agent as AutoAgents plans it. The options of `new Agent()` are `AgentOptions`. */
export interface AgentConfig {
  name: string;
  role: string;
  goal: string;
  backstory?: string;
  instructions?: string;
  tools?: string[];
}

export interface TaskConfig {
  description: string;
  expectedOutput?: string;
  agent?: string;
}

export interface TeamStructure {
  agents: AgentConfig[];
  tasks: TaskConfig[];
  pattern: 'sequential' | 'parallel' | 'hierarchical';
}

/** Options that every planned agent gets as they are. */
const AGENT_OPTIONS = ['apiKey', 'baseURL', 'knowledge', 'guardrails', 'web', 'reflection'] as const;
/** Options that the planned team gets as they are. */
const TEAM_OPTIONS = ['managerLlm', 'memory', 'hooks', 'execution', 'output', 'autonomy'] as const;

export interface AutoAgentsConfig
  extends Pick<SimpleAgentConfig, (typeof AGENT_OPTIONS)[number]>, Pick<AgentTeamConfig, (typeof TEAM_OPTIONS)[number]> {
  llm?: string;
  /**
   * How the agents work together. `sequential`, `parallel` and `orchestrator-workers`
   * (a manager hands out the tasks) decide how the team runs. `evaluator-optimizer`
   * is planned as steps in order: write, judge, improve. `routing` only guides the
   * plan: every planned task runs. Without it, the plan decides.
   */
  pattern?: 'sequential' | 'parallel' | 'routing' | 'orchestrator-workers' | 'evaluator-optimizer';
  /** Plan one agent only: `maxAgents: 1`. */
  singleAgent?: boolean;
  /** Most agents to plan, from 1 to 10. Default: 3. Python parity: max_agents. */
  maxAgents?: number;
  verbose?: boolean;
  /**
   * Tools the plan may give to its agents. An agent gets the ones the plan names
   * for it; when the plan names none at all, every agent gets them all. Python parity: tools.
   */
  tools?: any[];
}

/** The name a model calls a tool by: a function, a `tool({ ... })` or an OpenAI tool definition. */
const toolName = (tool: any): string | undefined => tool?.function?.name ?? tool?.name;

/** The options of `config` that are set, out of `names`. */
function pick<T extends object, K extends keyof T>(config: T, names: readonly K[]): Pick<T, K> {
  return Object.fromEntries(names.filter((name) => config[name] !== undefined).map((name) => [name, config[name]])) as Pick<T, K>;
}

/** What each pattern asks of the plan, and how its team runs when that is not up to the plan. */
const PATTERNS: Record<string, { guide: string; process?: TeamStructure['pattern'] }> = {
  sequential: { guide: 'The team works in sequence. Each agent passes its output to the next.', process: 'sequential' },
  parallel: { guide: 'The team works in parallel on independent subtasks.', process: 'parallel' },
  routing: { guide: 'A classifier agent routes the request to specialized agents based on input type.' },
  'orchestrator-workers': { guide: 'A manager delegates the tasks to specialized workers. Plan the workers only.', process: 'hierarchical' },
  'evaluator-optimizer': { guide: 'One agent writes, another evaluates it, and the first improves it with that feedback.', process: 'sequential' },
};

/** How often a plan is asked for, as in Python. */
const MAX_ATTEMPTS = 3;

/** The plan in a model's reply. Throws with the reason when no team can be built from it. */
function readPlan(reply: string): TeamStructure {
  const json = reply.match(/\{[\s\S]*\}/)?.[0];
  if (!json) throw new Error('there is no JSON object in it');
  const plan = JSON.parse(json);
  for (const [list, field] of [['agents', 'name'], ['tasks', 'description']]) {
    const items = plan[list];
    if (!Array.isArray(items) || items.length === 0) throw new Error(`"${list}" must be a list with at least one item`);
    if (!items.every((item) => typeof item?.[field] === 'string' && item[field].trim())) {
      throw new Error(`every item of "${list}" needs a "${field}"`);
    }
  }
  return plan;
}

/** `plan` with at most `max` agents. The last one takes over the tasks and tools of those left out, so that no work is lost. */
function limitAgents(plan: TeamStructure, max: number): TeamStructure {
  if (plan.agents.length <= max) return plan;
  const kept = plan.agents.slice(0, max);
  const dropped = plan.agents.slice(max);
  const names = new Set(dropped.map(({ name }) => name));
  const last = kept[max - 1];
  const tools = [...new Set([last, ...dropped].flatMap((agent) => agent.tools ?? []))];
  kept[max - 1] = { ...last, ...(tools.length > 0 && { tools }) };
  return { ...plan, agents: kept, tasks: plan.tasks.map((task) => (names.has(task.agent!) ? { ...task, agent: last.name } : task)) };
}

/**
 * AutoAgents - Generate agent configurations from task descriptions
 */
export class AutoAgents {
  private provider: LLMProvider | null = null;
  private providerPromise: Promise<LLMProvider> | null = null;
  private llmModel: string;
  private pattern?: string;
  private maxAgents: number;
  private verbose: boolean;
  private tools: any[];
  private config!: AutoAgentsConfig;

  constructor(config: AutoAgentsConfig = {}) {
    this.llmModel = config.llm || `openai/${FALLBACK_DEFAULT_MODEL}`;
    this.pattern = config.pattern;
    const { maxAgents = 3 } = config;
    if (!Number.isInteger(maxAgents) || maxAgents < 1 || maxAgents > 10) {
      throw new RangeError(`maxAgents must be a whole number from 1 to 10, got ${String(maxAgents)}.`);
    }
    this.maxAgents = config.singleAgent ? 1 : maxAgents;
    this.verbose = config.verbose ?? false;
    this.tools = config.tools ?? [];
    // It may hold an API key.
    setHidden(this, { config });
  }

  /**
   * Get the LLM provider (lazy initialization with AI SDK backend)
   */
  private async getProvider(): Promise<LLMProvider> {
    if (this.provider) {
      return this.provider;
    }

    if (!this.providerPromise) {
      this.providerPromise = (async () => {
        const result = await resolveBackend(this.llmModel, {
          config: { ...pick(this.config, ['apiKey']), ...(this.config.baseURL && { baseUrl: this.config.baseURL }) },
        });
        this.provider = result.provider;
        return result.provider;
      })();
    }

    return this.providerPromise;
  }

  /**
   * Plan a team for the task and run it (Python parity: start).
   *
   * @example
   * ```typescript
   * const [article] = await new AutoAgents().start('Write a short article about tea');
   * ```
   */
  async start(taskDescription: string, options?: AgentTeamStartOptions): Promise<string[]>;
  async start(taskDescription: string, options: AgentTeamStartDictOptions): Promise<Record<string, string>>;
  async start(taskDescription: string, options: AgentTeamStartResultOptions): Promise<TeamResult>;
  async start(taskDescription: string, options?: AgentTeamStartOptionsInput): Promise<string[] | Record<string, string> | TeamResult> {
    const team = await this.createTeam(await this.generate(taskDescription, options?.signal));
    return team.start(undefined, options);
  }

  /** The team a plan from {@link generate} describes, ready to `start()` or `streamEvents()`. */
  async createTeam(plan: TeamStructure): Promise<AgentTeam> {
    const [{ Agent }, { AgentTeam: Team }] = await Promise.all([import('../agent/simple'), import('../agent/team')]);
    const wants = (agent: AgentConfig, tool: any) => !!agent.tools?.includes(toolName(tool) as string);
    const chosen = this.tools.some((tool) => plan.agents.some((agent) => wants(agent, tool)));
    const agents = plan.agents.map((agent) => {
      // A plan cannot name a tool that has no name, such as a set of MCP tools.
      const tools = this.tools.filter((tool) => !chosen || !toolName(tool) || wants(agent, tool));
      return new Agent({
        ...pick(this.config, AGENT_OPTIONS),
        name: agent.name,
        role: agent.role,
        goal: agent.goal,
        backstory: agent.backstory,
        instructions: agent.instructions,
        llm: this.llmModel,
        verbose: this.verbose,
        ...(tools.length > 0 && { tools }),
      });
    });
    return new Team({
      agents,
      tasks: plan.tasks.map((task) => ({
        description: task.description,
        expected_output: task.expectedOutput,
        agent: agents.find((agent) => agent.name === task.agent),
      })),
      process: plan.pattern === 'parallel' || plan.pattern === 'hierarchical' ? plan.pattern : 'sequential',
      managerLlm: this.llmModel,
      verbose: this.verbose,
      ...pick(this.config, TEAM_OPTIONS),
    });
  }

  /**
   * Generate agent configuration from task description
   *
   * @param signal - cancels the request to the model.
   */
  async generate(taskDescription: string, signal?: AbortSignal): Promise<TeamStructure> {
    const provider = await this.getProvider();
    const messages: Message[] = [
      { role: 'system', content: this.getSystemPrompt() },
      { role: 'user', content: this.buildPrompt(taskDescription) },
    ];
    let plan: TeamStructure | undefined;
    for (let attempt = 1; !plan && attempt <= MAX_ATTEMPTS; attempt++) {
      const { text } = await provider.generateText({ messages, signal }).catch((error) => { throw cancelledOr(error, signal); });
      try {
        plan = readPlan(text);
      } catch (error) {
        messages.push(
          { role: 'assistant', content: text || '(empty)' },
          { role: 'user', content: `That plan cannot be used: ${(error as Error).message}. Answer with the corrected JSON object only.` },
        );
      }
    }
    if (!plan) {
      await Logger.warn('AutoAgents: the model did not answer with a usable plan, so one general agent gets the whole task.');
      return this.generalPlan(taskDescription);
    }
    if (plan.agents.length > this.maxAgents) {
      await Logger.debug(`AutoAgents: the plan had ${plan.agents.length} agents, and ${this.maxAgents} are allowed; the last one takes the remaining tasks.`);
    }
    return { ...limitAgents(plan, this.maxAgents), pattern: PATTERNS[this.pattern ?? '']?.process ?? plan.pattern };
  }

  /**
   * Recommend a pattern for the task
   */
  recommendPattern(taskDescription: string): string {
    const lower = taskDescription.toLowerCase();
    
    if (lower.includes('parallel') || lower.includes('concurrent') || lower.includes('simultaneously')) {
      return 'parallel';
    }
    if (lower.includes('route') || lower.includes('classify') || lower.includes('categorize')) {
      return 'routing';
    }
    if (lower.includes('orchestrat') || lower.includes('coordinat') || lower.includes('manage')) {
      return 'orchestrator-workers';
    }
    if (lower.includes('evaluat') || lower.includes('optimi') || lower.includes('improv')) {
      return 'evaluator-optimizer';
    }
    
    return 'sequential';
  }

  /**
   * Analyze task complexity
   */
  analyzeComplexity(taskDescription: string): 'simple' | 'moderate' | 'complex' {
    const words = taskDescription.split(/\s+/).length;
    const hasMultipleSteps = /step|then|after|before|first|second|third|finally/i.test(taskDescription);
    const hasMultipleAgents = /team|multiple|several|different|various/i.test(taskDescription);
    
    if (words < 20 && !hasMultipleSteps && !hasMultipleAgents) {
      return 'simple';
    }
    if (words > 100 || (hasMultipleSteps && hasMultipleAgents)) {
      return 'complex';
    }
    return 'moderate';
  }

  private getSystemPrompt(): string {
    return `You are an AI agent architect. Your job is to analyze task descriptions and generate optimal agent configurations.

Output a JSON object with the following structure:
{
  "agents": [
    {
      "name": "AgentName",
      "role": "Role description",
      "goal": "Agent's goal",
      "backstory": "Optional backstory",
      "instructions": "Specific instructions",
      "tools": ["tool1", "tool2"]
    }
  ],
  "tasks": [
    {
      "description": "Task description",
      "expectedOutput": "What the task should produce",
      "agent": "AgentName"
    }
  ],
  "pattern": "sequential|parallel|hierarchical"
}

Guidelines:
- For simple tasks, use 1 agent
- For moderate tasks, use 2-3 agents
- For complex tasks, use 3-5 agents
- Never use more agents than the maximum you are given
- Match the pattern to the task requirements
- Be specific about roles and goals`;
  }

  private buildPrompt(taskDescription: string): string {
    const complexity = this.analyzeComplexity(taskDescription);
    const pattern = this.pattern ?? 'sequential';
    
    return `Task Description: ${taskDescription}

Complexity: ${complexity}
Recommended Pattern: ${pattern}. ${PATTERNS[pattern]?.guide ?? ''}
Maximum number of agents: ${this.maxAgents}${this.tools.length > 0 ? `
Available tools (use only these names): ${this.tools.map(toolName).filter(Boolean).join(', ')}` : ''}

Generate an optimal agent configuration for this task.`;
  }

  private generalPlan(taskDescription: string): TeamStructure {
    return {
      agents: [{
        name: 'GeneralAgent',
        role: 'General purpose agent',
        goal: 'Complete the assigned task',
        instructions: 'Follow the task description carefully'
      }],
      tasks: [{
        description: taskDescription,
        agent: 'GeneralAgent'
      }],
      pattern: 'sequential'
    };
  }
}

/**
 * Create an AutoAgents instance
 */
export function createAutoAgents(config?: AutoAgentsConfig): AutoAgents {
  return new AutoAgents(config);
}
