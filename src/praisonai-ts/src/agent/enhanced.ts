/**
 * Enhanced Agent - Agent with session management, provider abstraction, and tool support
 */

import { askWhenNeeded } from './features/approval-gate';
import { type LLMProvider, type ToolCall } from '../llm/providers';
import { cancelledOr, invalidOutputError } from '../llm/answer-outcome';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import { connectionOf } from '../llm/openaiClientOptions';
import { backendFor, type ConnectionOptions } from '../llm/provider-for';
import { setHidden } from '../utils/hidden';
import { Session, getSessionManager, type Trace } from '../session';
import { completeToolRounds, replayedMessages } from './features/conversation-window';
import { RepeatGuard } from './features/step-limit';
import { planToolRound, runToolRound } from './features/tool-round';
import { providerPort } from './loop/model-port';
import { runLoop } from './loop/run-loop';
import type { LoopMessage, LoopToolCall, ModelReply } from './loop/types';
import { parseToolArguments } from '../tools/agent-tools';
import { FunctionTool, ToolRegistry, tool } from '../tools/decorator';
import { Logger } from '../utils/logger';

export interface EnhancedAgentConfig extends ConnectionOptions {
  name?: string;
  instructions: string;
  llm?: string;
  tools?: Array<FunctionTool | Function | { name: string; description?: string; parameters?: any; execute: Function }>;
  session?: Session;
  sessionId?: string;
  verbose?: boolean;
  /** Whether `chat()` gives its text to `onToken` as it arrives. Default: true. */
  stream?: boolean;
  maxToolCalls?: number;
  temperature?: number;
  maxTokens?: number;
  outputSchema?: any;
}

export interface ChatOptions {
  stream?: boolean;
  temperature?: number;
  maxTokens?: number;
  outputSchema?: any;
  onToken?: (token: string) => void;
  /** Cancels the chat: the model and the tools are told, and the promise rejects. */
  signal?: AbortSignal;
}

export interface ChatResult {
  text: string;
  structured?: any;
  toolCalls?: ToolCall[];
  /** Of every request of this chat together. */
  usage: {
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
  };
  runId: string;
  sessionId: string;
}

/**
 * Enhanced Agent with full feature support
 */
export class EnhancedAgent {
  readonly name: string;
  readonly instructions: string;
  readonly sessionId: string;
  
  private provider: LLMProvider | null = null;
  private providerPromise: Promise<LLMProvider> | null = null;
  /** The provider is the AI SDK, which checks an answer against a schema object itself. */
  private checksSchemas = false;
  private llmModel: string;
  private readonly connection!: ConnectionOptions;
  private session: Session;
  private toolRegistry: ToolRegistry;
  private verbose: boolean;
  private stream: boolean;
  private maxToolCalls: number;
  private temperature?: number;
  private maxTokens?: number;
  private outputSchema?: any;

  constructor(config: EnhancedAgentConfig) {
    this.name = config.name || `Agent_${Math.random().toString(36).substr(2, 9)}`;
    this.instructions = config.instructions;
    this.verbose = config.verbose ?? true;
    this.stream = config.stream ?? true;
    this.maxToolCalls = config.maxToolCalls ?? 10;
    this.temperature = config.temperature;
    this.maxTokens = config.maxTokens;
    this.outputSchema = config.outputSchema;

    // Store model string for lazy provider initialization
    this.llmModel = config.llm || `openai/${FALLBACK_DEFAULT_MODEL}`;
    setHidden(this, { connection: connectionOf(config) });

    // Initialize session
    if (config.session) {
      this.session = config.session;
    } else if (config.sessionId) {
      this.session = getSessionManager().getOrCreate(config.sessionId);
    } else {
      this.session = getSessionManager().create();
    }
    this.sessionId = this.session.id;

    // Initialize tool registry
    this.toolRegistry = new ToolRegistry();
    if (config.tools) {
      this.registerTools(config.tools);
    }

    Logger.setVerbose(this.verbose);
  }

  /** The provider with the `maxTokens` of this chat. What each request used is added to `usage`. */
  private metered(provider: LLMProvider, maxTokens: number | undefined, usage: ChatResult['usage']): LLMProvider {
    const add = (used: Partial<ChatResult['usage']> | undefined) => {
      usage.promptTokens += used?.promptTokens ?? 0;
      usage.completionTokens += used?.completionTokens ?? 0;
      usage.totalTokens += used?.totalTokens ?? 0;
    };
    return {
      providerId: provider.providerId,
      modelId: provider.modelId,
      async generateText(options) {
        const result = await provider.generateText({ ...options, maxTokens });
        add(result.usage);
        return result;
      },
      async generateObject(options) {
        const result = await provider.generateObject({ ...options, maxTokens });
        add(result.usage);
        return result as any;
      },
      async streamText(options) {
        const stream = await provider.streamText({ ...options, maxTokens });
        return (async function* () {
          // The parts of a report may come in several chunks; the last word on each counts.
          let used: Partial<ChatResult['usage']> = {};
          for await (const chunk of stream) {
            if (chunk.usage) used = { ...used, ...chunk.usage };
            yield chunk;
          }
          add(used);
        })();
      },
    };
  }

  /** Run the tool calls of one reply, together where that is safe. */
  private async runTools(
    calls: LoopToolCall[], repeats: RepeatGuard, trace: Trace, runId: string, signal?: AbortSignal,
  ): Promise<LoopMessage[]> {
    const answers: Array<LoopMessage & { content: string }> = [];
    const runsAlone = (name: string): boolean => {
      const found = this.toolRegistry.get(name);
      return found?.parallel === false || Boolean(found?.needsApproval);
    };
    await runToolRound(calls.length, planToolRound(calls, runsAlone), async (at) => {
      const { id, function: { name, arguments: json } } = calls[at];
      const toolTrace = trace.createChild({ name: `tool:${name}` }).start();
      const answer = (content: string) => { answers[at] = { role: 'tool', tool_call_id: id, name, content }; };
      const refusal = repeats.refuse(calls[at]);
      if (refusal) {
        answer(refusal);
        toolTrace.fail(new Error(refusal));
        return undefined;
      }
      return async () => {
        try {
          const found = this.toolRegistry.get(name);
          if (!found) throw new Error(`Tool '${name}' not found`);
          const result = await found.execute(parseToolArguments(json), {
            agentName: this.name, sessionId: this.sessionId, runId, signal, toolCallId: id,
          });
          const content = typeof result === 'string' ? result : JSON.stringify(result) ?? '';
          answer(content);
          toolTrace.complete({ result: content });
        } catch (error: any) {
          answer(`Error: ${error?.message ?? error}`);
          toolTrace.fail(error);
        }
      };
    }, signal);
    repeats.record(calls, answers);
    return answers;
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
        const { provider, source } = await backendFor(this.llmModel, this.connection);
        this.checksSchemas = source === 'ai-sdk';
        return (this.provider = provider);
      })();
    }

    return this.providerPromise;
  }

  private registerTools(tools: EnhancedAgentConfig['tools']): void {
    if (!tools) return;

    for (const t of tools) {
      if (typeof t === 'function') {
        // Convert function to tool
        const funcName = t.name || `function_${Math.random().toString(36).substr(2, 9)}`;
        this.addTool({ name: funcName, description: `Function ${funcName}`, execute: t });
      } else if (typeof (t as any)?.asTool === 'function') {
        this.addTool((t as any).asTool()); // an Agent
      } else if (t && 'execute' in t) {
        this.addTool(t);
      }
    }
  }

  /**
   * Add a tool to the agent
   */
  addTool(t: FunctionTool | { name: string; description?: string; parameters?: any; execute: Function }): this {
    if (t instanceof FunctionTool) {
      this.toolRegistry.register(t);
    } else {
      this.toolRegistry.register(tool({
        name: t.name,
        description: t.description,
        parameters: t.parameters,
        // Called on its own object: a tool may be an instance of a class.
        execute: async (args: any, context: any) => t.execute(await askWhenNeeded(t.name, t, args, context), context),
      }));
    }
    return this;
  }

  /**
   * Get all registered tools
   */
  getTools(): FunctionTool[] {
    return this.toolRegistry.list();
  }

  /**
   * Chat with the agent
   */
  async chat(prompt: string, options: ChatOptions = {}): Promise<ChatResult> {
    const run = this.session.createRun().start();
    const trace = run.createTrace({ name: 'chat' }).start();

    try {
      // Add user message to session
      this.session.addMessage({ role: 'user', content: prompt });

      // The session keeps the calls of an answer, not their results; providers refuse the one without the other.
      const messages: LoopMessage[] = [
        { role: 'system', content: this.instructions },
        ...completeToolRounds(replayedMessages(this.session.getMessagesForLLM())),
      ];
      const { signal } = options;
      const onToken = (options.stream ?? this.stream) ? options.onToken : undefined;
      const schema = options.outputSchema ?? this.outputSchema;
      const usage = { promptTokens: 0, completionTokens: 0, totalTokens: 0 };
      const allToolCalls: ToolCall[] = [];
      const repeats = new RepeatGuard();

      const provider = this.metered(await this.getProvider(), options.maxTokens ?? this.maxTokens, usage);
      const reply = await runLoop({
        port: providerPort(provider, { checksSchemas: this.checksSchemas }),
        messages,
        tools: this.toolRegistry.list().length > 0 ? this.toolRegistry.getDefinitions() : undefined,
        schema,
        temperature: options.temperature ?? this.temperature,
        signal,
        onToken: schema ? undefined : onToken,
        maxRounds: this.maxToolCalls,
        repeats,
        runTools: (calls) => {
          allToolCalls.push(...(calls as ToolCall[]));
          return this.runTools(calls, repeats, trace, run.id, signal);
        },
      }).catch((error) => { throw cancelledOr(error, signal); });
      const { text, structured } = schema ? await readStructured(schema, reply) : { text: reply.text, structured: undefined };
      // In one piece, once it is known to fit; with tools the text before it was only a draft.
      if (schema) onToken?.(text);

      // Add assistant message to session
      this.session.addMessage({
        role: 'assistant',
        content: text,
        tool_calls: allToolCalls.length > 0 ? allToolCalls : undefined,
      });

      trace.complete({ responseLength: text.length });
      run.complete();

      return {
        text,
        structured,
        toolCalls: allToolCalls.length > 0 ? allToolCalls : undefined,
        usage,
        runId: run.id,
        sessionId: this.sessionId,
      };
    } catch (error: any) {
      trace.fail(error);
      run.fail(error);
      throw error;
    }
  }

  /**
   * Start method for compatibility
   */
  async start(prompt: string, options?: ChatOptions): Promise<string> {
    const result = await this.chat(prompt, options);
    return result.text;
  }

  /**
   * Get the session
   */
  getSession(): Session {
    return this.session;
  }

  /**
   * Clear conversation history
   */
  clearHistory(): void {
    this.session.clearMessages();
  }
}

/** A structured answer as JSON text and as a value. Throws when it does not fit. */
async function readStructured(schema: any, { text, decoded, fits }: ModelReply): Promise<{ text: string; structured: any }> {
  // The provider took the quotes off a single string.
  const json = decoded ? JSON.stringify(text) : text;
  // What the AI SDK has checked it also transformed: that need not fit again.
  if (fits) return { text: json, structured: JSON.parse(json) };
  const { checkAnswer } = await import('../schema/check-answer');
  const checked = await checkAnswer(schema, json);
  if ('problem' in checked) throw invalidOutputError(checked.problem, json);
  return { text: checked.text, structured: checked.value };
}
