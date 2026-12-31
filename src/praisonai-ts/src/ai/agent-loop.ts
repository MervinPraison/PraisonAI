/**
 * Agent Loop - Manual Agent Loop Control
 * 
 * Provides utilities for manual control of agent execution loops.
 *
 * Not on the shared loop of `agent/loop/`: the caller decides between two steps
 * whether and how it goes on, and the AI SDK runs the tools of a step.
 */

import type { Message, ToolCallPart, ToolResultPart } from './types';
import { throwIfCancelled } from '../agent/cancelled';

export interface AgentLoopConfig {
  /** Model to use */
  model: string;
  /** System prompt */
  system?: string;
  /** Available tools */
  tools?: Record<string, AgentTool>;
  /** Maximum steps (default: 10) */
  maxSteps?: number;
  /** Stop condition */
  stopWhen?: StopCondition;
  /** On step finish callback */
  onStepFinish?: (step: AgentStep) => void | Promise<void>;
  /** On tool call callback (for approval) */
  onToolCall?: (toolCall: ToolCallInfo) => Promise<boolean>;
  /** Cancels: no further step begins, and the model and the tools of the current one are told. */
  abortSignal?: AbortSignal;
}

export interface AgentTool {
  description: string;
  parameters: any;
  execute: (args: any, options?: { toolCallId?: string; abortSignal?: AbortSignal }) => unknown;
}

export interface AgentStep {
  stepNumber: number;
  text: string;
  toolCalls: ToolCallInfo[];
  toolResults: ToolResultInfo[];
  usage: { promptTokens: number; completionTokens: number; totalTokens: number };
  finishReason: string;
}

export interface ToolCallInfo {
  toolCallId: string;
  toolName: string;
  args: any;
}

export interface ToolResultInfo {
  toolCallId: string;
  toolName: string;
  result: any;
  isError?: boolean;
}

export type StopCondition = 
  | { type: 'stepCount'; count: number }
  | { type: 'noToolCalls' }
  | { type: 'custom'; check: (step: AgentStep) => boolean };

export interface AgentLoopResult {
  text: string;
  steps: AgentStep[];
  totalUsage: { promptTokens: number; completionTokens: number; totalTokens: number };
  finishReason: string;
}

/**
 * Create a manual agent loop for fine-grained control.
 * 
 * @example Basic usage
 * ```typescript
 * const loop = createAgentLoop({
 *   model: 'gpt-6-luna',
 *   system: 'You are a helpful assistant',
 *   tools: {
 *     search: {
 *       description: 'Search the web',
 *       parameters: z.object({ query: z.string() }),
 *       execute: async ({ query }) => searchWeb(query)
 *     }
 *   },
 *   maxSteps: 5
 * });
 * 
 * const result = await loop.run('Find information about AI');
 * ```
 * 
 * @example With approval
 * ```typescript
 * const loop = createAgentLoop({
 *   model: 'gpt-6-luna',
 *   tools: { ... },
 *   onToolCall: async (toolCall) => {
 *     const approved = await askUserForApproval(toolCall);
 *     return approved;
 *   }
 * });
 * ```
 * 
 * @example Step-by-step control
 * ```typescript
 * const loop = createAgentLoop({ model: 'gpt-6-luna', tools: { ... } });
 * 
 * // Initialize with a prompt
 * loop.addMessage({ role: 'user', content: 'Hello' });
 * 
 * // Run one step at a time
 * while (!loop.isComplete()) {
 *   const step = await loop.step();
 *   console.log('Step:', step);
 *   
 *   // Optionally modify messages or tools between steps
 *   if (needsMoreContext) {
 *     loop.addMessage({ role: 'user', content: 'Additional context...' });
 *   }
 * }
 * 
 * const result = loop.getResult();
 * ```
 */
export function createAgentLoop(config: AgentLoopConfig): AgentLoop {
  return new AgentLoop(config);
}

export class AgentLoop {
  private config: AgentLoopConfig;
  private messages: Message[] = [];
  private steps: AgentStep[] = [];
  private currentStep = 0;
  private complete = false;
  private running = false;
  private totalUsage = { promptTokens: 0, completionTokens: 0, totalTokens: 0 };

  constructor(config: AgentLoopConfig) {
    this.config = {
      maxSteps: 10,
      ...config,
    };

    if (this.config.onToolCall && this.config.tools) {
      this.config.tools = this.wrapToolsWithApproval(this.config.tools);
    }

    // Add system message if provided
    if (config.system) {
      this.messages.push({ role: 'system', content: config.system });
    }
  }

  /**
   * Add a message to the conversation.
   */
  addMessage(message: Message): void {
    this.messages.push(message);
  }

  /**
   * Get all messages in the conversation.
   */
  getMessages(): Message[] {
    return [...this.messages];
  }

  /**
   * Check if the loop is complete.
   */
  isComplete(): boolean {
    return this.complete;
  }

  /**
   * Run a single step of the agent loop.
   */
  async step(): Promise<AgentStep> {
    if (this.complete) {
      throw new Error('Agent loop is already complete');
    }
    throwIfCancelled(this.config.abortSignal);

    this.currentStep++;

    // Check max steps
    if (this.currentStep > (this.config.maxSteps || 10)) {
      this.complete = true;
      throw new Error(`Maximum steps (${this.config.maxSteps}) reached`);
    }

    // Import and call generateText
    const { generateText } = await import('./generate-text');

    const result = await generateText({
      model: this.config.model,
      messages: this.messages as any,
      tools: this.config.tools,
      maxSteps: 1, // Single step
      abortSignal: this.config.abortSignal,
    });

    // Build step result
    const step: AgentStep = {
      stepNumber: this.currentStep,
      text: result.text,
      toolCalls: result.toolCalls.map(tc => ({
        toolCallId: tc.toolCallId,
        toolName: tc.toolName,
        args: tc.args,
      })),
      toolResults: result.toolResults.map(tr => ({
        toolCallId: tr.toolCallId,
        toolName: tr.toolName,
        result: tr.result,
      })).concat(failedToolCalls(result.steps)),
      usage: result.usage,
      finishReason: result.finishReason,
    };

    // Update total usage
    this.totalUsage.promptTokens += result.usage.promptTokens;
    this.totalUsage.completionTokens += result.usage.completionTokens;
    this.totalUsage.totalTokens += result.usage.totalTokens;

    // Add assistant message (with tool calls, text and calls form one message)
    if (result.text && step.toolCalls.length === 0) {
      this.messages.push({ role: 'assistant', content: result.text });
    }

    // Handle tool calls
    if (step.toolCalls.length > 0) {
      // Rejection is handled in wrapped tool execute before execution
      if (step.finishReason === 'tool_rejected') {
        this.complete = true;
      }

      // Add tool call message
      const toolCallParts: ToolCallPart[] = step.toolCalls.map(tc => ({
        type: 'tool-call',
        toolCallId: tc.toolCallId,
        toolName: tc.toolName,
        args: tc.args,
      }));
      this.messages.push({ role: 'assistant', content: result.text, toolCalls: toolCallParts });

      // Add tool results
      for (const tr of step.toolResults) {
        const toolResultPart: ToolResultPart = {
          type: 'tool-result',
          toolCallId: tr.toolCallId,
          toolName: tr.toolName,
          result: tr.result,
          ...(tr.isError ? { isError: true } : {}),
        };
        this.messages.push({ 
          role: 'tool', 
          content: [toolResultPart],
          toolCallId: tr.toolCallId,
        });
      }
    }

    // Store step
    this.steps.push(step);

    // Call step finish callback
    if (this.config.onStepFinish) {
      await this.config.onStepFinish(step);
    }

    // Check stop conditions
    if (this.shouldStop(step)) {
      this.complete = true;
    }

    return step;
  }

  /**
   * Run the full agent loop until completion. A second prompt goes on with the
   * conversation: its steps and usage are its own, and `maxSteps` counts anew.
   */
  async run(prompt: string): Promise<AgentLoopResult> {
    if (this.running) throw new Error('This loop is running. Wait for it, or make a second loop.');
    this.running = true;
    try {
      return await this.runPrompt(prompt);
    } finally {
      this.running = false;
    }
  }

  private async runPrompt(prompt: string): Promise<AgentLoopResult> {
    this.complete = false;
    this.currentStep = 0;
    this.steps = [];
    this.totalUsage = { promptTokens: 0, completionTokens: 0, totalTokens: 0 };
    this.dropOpenCalls();
    this.addMessage({ role: 'user', content: prompt });

    // Run steps until complete
    while (!this.isComplete()) {
      try {
        const step = await this.step();
        // A call without a result (a tool with no execute, or an answer cut
        // short) cannot be sent back to the model, so the run ends here.
        if (step.toolCalls.some(call => !step.toolResults.some(r => r.toolCallId === call.toolCallId))) break;
      } catch (error: any) {
        if (error.message.includes('Maximum steps')) {
          break;
        }
        throw error;
      }
    }

    return this.getResult();
  }

  /** Providers refuse a conversation in which a tool call has no result: the last run may have ended with one. */
  private dropOpenCalls(): void {
    const at = this.messages.map(({ role }) => role).lastIndexOf('assistant');
    const calls = this.messages[at]?.toolCalls;
    const after = this.messages.slice(at + 1);
    if (!calls?.length || after.some(({ role }) => role !== 'tool')) return;
    const answered = new Set(after.map(({ toolCallId }) => toolCallId));
    if (calls.some(({ toolCallId }) => !answered.has(toolCallId))) this.messages.length = at;
  }

  /**
   * Get the final result.
   */
  getResult(): AgentLoopResult {
    const lastStep = this.steps[this.steps.length - 1];
    return {
      text: lastStep?.text || '',
      steps: this.steps,
      totalUsage: this.totalUsage,
      finishReason: lastStep?.finishReason || 'unknown',
    };
  }

  /**
   * Wrap tools so onToolCall approval runs before execution.
   */
  private wrapToolsWithApproval(tools: Record<string, AgentTool>): Record<string, AgentTool> {
    const onToolCall = this.config.onToolCall;
    if (!onToolCall) {
      return tools;
    }

    const wrapped: Record<string, AgentTool> = {};
    for (const [name, tool] of Object.entries(tools)) {
      wrapped[name] = {
        ...tool,
        execute: async (args: any, options) => {
          const approved = await onToolCall({
            toolCallId: options?.toolCallId ?? `pending-${name}`,
            toolName: name,
            args,
          });
          if (!approved) {
            throw new Error(`Tool call rejected: ${name}`);
          }
          return tool.execute(args, options);
        },
      };
    }
    return wrapped;
  }

  /**
   * Check if the loop should stop.
   */
  private shouldStop(step: AgentStep): boolean {
    // Check custom stop condition
    if (this.config.stopWhen) {
      switch (this.config.stopWhen.type) {
        case 'stepCount':
          return this.currentStep >= this.config.stopWhen.count;
        case 'noToolCalls':
          return step.toolCalls.length === 0;
        case 'custom':
          return this.config.stopWhen.check(step);
      }
    }

    // Default: stop when no tool calls
    return step.toolCalls.length === 0;
  }

  /**
   * Reset the agent loop.
   */
  reset(): void {
    this.messages = [];
    this.steps = [];
    this.currentStep = 0;
    this.complete = false;
    this.totalUsage = { promptTokens: 0, completionTokens: 0, totalTokens: 0 };

    if (this.config.system) {
      this.messages.push({ role: 'system', content: this.config.system });
    }
  }
}

/**
 * Tool calls that threw, were rejected or had invalid arguments. The AI SDK
 * lists them only in the step's `content`; the model must still hear about
 * them, because a call without a result makes the next request invalid.
 */
function failedToolCalls(steps: any[] | undefined): ToolResultInfo[] {
  const content: any[] = steps?.[steps.length - 1]?.content ?? [];
  return content.filter(part => part.type === 'tool-error').map(part => ({
    toolCallId: part.toolCallId,
    toolName: part.toolName,
    result: `Error: ${part.error instanceof Error ? part.error.message : String(part.error)}`,
    isError: true,
  }));
}

/**
 * Create a stop condition that stops after N steps.
 */
export function stopAfterSteps(count: number): StopCondition {
  return { type: 'stepCount', count };
}

/**
 * Create a stop condition that stops when no tool calls are made.
 */
export function stopWhenNoToolCalls(): StopCondition {
  return { type: 'noToolCalls' };
}

/**
 * Create a custom stop condition.
 */
export function stopWhen(check: (step: AgentStep) => boolean): StopCondition {
  return { type: 'custom', check };
}
