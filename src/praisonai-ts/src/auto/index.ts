/**
 * AutoAgents - Automatic agent generation from task descriptions
 */

import { type LLMProvider, type Message } from '../llm/providers';
import { resolveBackend } from '../llm/backend-resolver';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import { cancelledOr } from '../llm/answer-outcome';
import { Logger } from '../utils/logger';
import type {
  AgentTeam, AgentTeamStartDictOptions, AgentTeamStartOptions, AgentTeamStartOptionsInput, AgentTeamStartResultOptions,
} from '../agent/team';
import type { TeamResult } from '../agent/team-run';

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

export interface AutoAgentsConfig {
  llm?: string;
  pattern?: 'sequential' | 'parallel' | 'routing' | 'orchestrator-workers' | 'evaluator-optimizer';
  singleAgent?: boolean;
  verbose?: boolean;
  /** Tools the plan may give to its agents. An agent gets the ones the plan names for it. Python parity: tools. */
  tools?: any[];
}

/** The name a model calls a tool by: a function, a `tool({ ... })` or an OpenAI tool definition. */
const toolName = (tool: any): string | undefined => tool?.function?.name ?? tool?.name;

/** True when a team can be built from `plan`. */
function isUsable(plan: any): plan is TeamStructure {
  const list = (items: unknown, field: string) =>
    Array.isArray(items) && items.length > 0 && items.every((item) => typeof item?.[field] === 'string' && item[field].trim());
  return list(plan?.agents, 'name') && list(plan?.tasks, 'description');
}

/**
 * AutoAgents - Generate agent configurations from task descriptions
 */
export class AutoAgents {
  private provider: LLMProvider | null = null;
  private providerPromise: Promise<LLMProvider> | null = null;
  private llmModel: string;
  private pattern: string;
  private singleAgent: boolean;
  private verbose: boolean;
  private tools: any[];

  constructor(config: AutoAgentsConfig = {}) {
    this.llmModel = config.llm || `openai/${FALLBACK_DEFAULT_MODEL}`;
    this.pattern = config.pattern || 'sequential';
    this.singleAgent = config.singleAgent ?? false;
    this.verbose = config.verbose ?? false;
    this.tools = config.tools ?? [];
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
          attribution: { agentId: 'AutoAgents' },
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
    const agents = plan.agents.map((agent) => {
      const tools = this.tools.filter((tool) => agent.tools?.includes(toolName(tool) as string));
      return new Agent({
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
    });
  }

  /**
   * Generate agent configuration from task description
   *
   * @param signal - cancels the request to the model.
   */
  async generate(taskDescription: string, signal?: AbortSignal): Promise<TeamStructure> {
    const prompt = this.buildPrompt(taskDescription);
    const provider = await this.getProvider();
    const result = await provider.generateText({
      messages: [
        { role: 'system', content: this.getSystemPrompt() },
        { role: 'user', content: prompt }
      ],
      signal,
    }).catch((error) => { throw cancelledOr(error, signal); });

    return this.parseResponse(result.text, taskDescription);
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
- Match the pattern to the task requirements
- Be specific about roles and goals`;
  }

  private buildPrompt(taskDescription: string): string {
    const complexity = this.analyzeComplexity(taskDescription);
    const recommendedPattern = this.recommendPattern(taskDescription);
    
    return `Task Description: ${taskDescription}

Complexity: ${complexity}
Recommended Pattern: ${this.pattern || recommendedPattern}
Single Agent Mode: ${this.singleAgent}${this.tools.length > 0 ? `
Available tools (use only these names): ${this.tools.map(toolName).join(', ')}` : ''}

Generate an optimal agent configuration for this task.`;
  }

  private async parseResponse(response: string, taskDescription: string): Promise<TeamStructure> {
    try {
      // Extract JSON from response
      const jsonMatch = response.match(/\{[\s\S]*\}/);
      if (jsonMatch) {
        const plan = JSON.parse(jsonMatch[0]);
        if (isUsable(plan)) return plan;
      }
    } catch (error) {
      // Not JSON: told below.
    }

    await Logger.warn('AutoAgents: the model did not answer with a usable plan, so one general agent gets the whole task.');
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
