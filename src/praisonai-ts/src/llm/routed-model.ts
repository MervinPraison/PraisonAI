/**
 * The model behind `new RouterAgent({ models })`: chooses a model for each
 * turn, from the user's last message, and passes the call on. Loaded on first use.
 */
import { resolveBackend } from './backend-resolver';
import { connectionOf, getEnv } from './openaiClientOptions';
import { PROVIDER_DEFAULT_MODELS, resolveDefaultModel } from './default-model';
import { ModelRouter, type ModelRouterOptions } from './model-router';
import { withUsage } from './answer-outcome';
import { isPictureNote } from './providers/image-parts';
import { Logger } from '../utils/logger';
import type {
  GenerateObjectOptions, GenerateObjectResult, GenerateTextOptions, GenerateTextResult, LLMProvider, StreamChunk, StreamTextOptions, TokenUsage,
} from './providers/types';

export type RoutingStrategy = 'auto' | 'manual' | 'cost-optimized' | 'performance-optimized';

/** What one model needs that the others do not. */
export interface RoutedModelSettings {
  apiKey?: string;
  baseUrl?: string;
  temperature?: number;
  maxTokens?: number;
}

export interface ModelRoutingConfig {
  /** Names, or names with their own settings. Default: the built-in table, as far as you have keys for it. */
  models?: string[] | Record<string, RoutedModelSettings>;
  /** Your own table of models and limits, or a `ModelRouter` */
  modelRouter?: ModelRouterOptions | ModelRouter;
  /**
   * - `auto`, `cost-optimized`: the cheapest model that fits the task
   * - `performance-optimized`: the most capable one
   * - `manual`: always `primaryModel`
   */
  routingStrategy?: RoutingStrategy;
  /** The model for `manual`. Default: the cheapest */
  primaryModel?: string;
  /** Takes over when the chosen model fails. Default: the primary model */
  fallbackModel?: string;
  apiKey?: string;
  baseUrl?: string;
}

export interface ModelUsage {
  calls: number;
  tokens: number;
  /** USD, estimated from the table of models */
  cost: number;
}

const GEMINI = ['google', 'gemini'];

export class RoutedModel {
  readonly router: ModelRouter;
  private readonly settings: Record<string, RoutedModelSettings>;
  private readonly primary: string;
  private readonly fallback: string;
  private readonly clients = new Map<string, Promise<LLMProvider>>();

  constructor(private readonly config: ModelRoutingConfig, private readonly name: string, private readonly usage: Map<string, ModelUsage>) {
    const { models, modelRouter } = config;
    this.router = typeof (modelRouter as ModelRouter)?.selectModel === 'function'
      ? modelRouter as ModelRouter
      : new ModelRouter(modelRouter as ModelRouterOptions);
    this.settings = Array.isArray(models) ? Object.fromEntries(models.map((each) => [each, {}])) : models ?? {};
    const names = Object.keys(this.settings);
    if (names.length === 0) {
      for (const each of this.usable()) this.settings[each] = {};
    } else if (names.length > 1) {
      const unknown = names.filter((each) => !this.router.getModelInfo(each));
      if (unknown.length > 0) {
        Logger.warn(`RouterAgent: ${unknown.join(', ')} will not be chosen, as nothing is known about it. Add a profile to \`modelRouter.models\`.`);
      }
    }
    const cost = (each: string) => this.router.getModelInfo(each)?.costPer1kTokens ?? Infinity;
    this.primary = config.primaryModel ?? Object.keys(this.settings).sort((a, b) => cost(a) - cost(b))[0];
    this.fallback = config.fallbackModel ?? (names.length > 0 ? this.primary : resolveDefaultModel());
  }

  /** Models of the table whose vendor has a key here; all of them when there is none. */
  private usable(): string[] {
    const auto = this.router.models.filter((model) => model.autoSelect !== false);
    const all = auto.length > 0 ? auto : this.router.models;
    if (this.config.modelRouter || this.config.baseUrl) return all.map(({ name }) => name);
    const hasKey = (vendor: string) => vendor === 'deepseek'
      ? Boolean(getEnv('DEEPSEEK_API_KEY'))
      : PROVIDER_DEFAULT_MODELS.some(([variable, model]) => getEnv(variable) && this.sameVendor(vendor, model.includes('/') ? model.split('/')[0] : 'openai'));
    const usable = all.filter(({ provider }) => hasKey(provider));
    return (usable.length > 0 ? usable : all).map(({ name }) => name);
  }

  private sameVendor(a: string, b: string): boolean {
    return a === b || (GEMINI.includes(a) && GEMINI.includes(b));
  }

  /** The model for a prompt. */
  select(prompt: string, tools: string[] = []): string {
    const { routingStrategy = 'auto', primaryModel } = this.config;
    const names = Object.keys(this.settings);
    if (routingStrategy === 'manual') return this.primary;
    if (names.length === 1 && this.router.costThreshold === undefined && !this.router.getModelInfo(names[0])) return names[0];
    const chosen = this.router.selectModel(prompt, {
      requiredCapabilities: tools.length > 0 ? ['function-calling'] : [],
      toolsRequired: tools,
      contextSize: Math.ceil(prompt.length / 4),
      budgetConscious: routingStrategy !== 'performance-optimized',
      allowedModels: names,
    });
    if (names.includes(chosen)) return chosen;
    Logger.warn(`RouterAgent: ${chosen} is not one of the models. Using ${primaryModel ?? this.fallback}.`);
    return this.fallback;
  }

  private vendorOf(model: string): string {
    return (model.includes('/') ? model.split('/')[0] : this.router.getModelInfo(model)?.provider ?? 'openai').toLowerCase();
  }

  private client(model: string, maxRetries?: number): Promise<LLMProvider> {
    const key = `${maxRetries ?? ''} ${model}`;
    let client = this.clients.get(key);
    if (!client) {
      const own = connectionOf(this.settings[model] ?? {});
      const baseUrl = own.baseURL ?? this.config.baseUrl;
      // A key goes only to the vendor it was given for, or to the server that all models share.
      const shared = this.config.baseUrl ? baseUrl === this.config.baseUrl : !own.baseURL && this.sameVendor(this.vendorOf(model), this.vendorOf(this.primary));
      const apiKey = own.apiKey ?? (shared ? this.config.apiKey : undefined);
      // A server of your own is taken to speak OpenAI's protocol, as in Agent.
      const fullName = model.includes('/') ? model : `${baseUrl ? 'openai' : this.vendorOf(model)}/${model}`;
      client = resolveBackend(fullName, {
        config: {
          ...(apiKey ? { apiKey } : {}),
          ...(baseUrl ? { baseUrl } : {}),
          ...(maxRetries === undefined ? {} : { maxRetries }),
        },
      }).then(({ provider }) => provider);
      this.clients.set(key, client);
      client.catch(() => this.clients.delete(key));
    }
    return client;
  }

  /** Run `call` with the chosen model, and with the fallback model if that fails. */
  private async withModel<O extends GenerateTextOptions | GenerateObjectOptions, R>(
    options: O, maxRetries: number | undefined, call: (client: LLMProvider, options: O, model: string) => Promise<R>
  ): Promise<R> {
    const run = async (model: string) => {
      const { temperature, maxTokens } = this.settings[model] ?? {};
      return call(await this.client(model, maxRetries), {
        ...options,
        ...(temperature === undefined ? {} : { temperature }),
        ...(maxTokens === undefined ? {} : { maxTokens }),
      }, model);
    };
    const chosen = this.select(lastQuestion(options.messages), ('tools' in options ? options.tools ?? [] : []).map(({ name }) => name));
    Logger.debug(`[Router] ${this.name} uses ${chosen}`);
    try {
      return await run(chosen);
    } catch (error: any) {
      if (chosen === this.fallback || options.signal?.aborted) throw error;
      Logger.warn(`RouterAgent: ${chosen} failed (${error?.message ?? error}). Using ${this.fallback}.`);
      return run(this.fallback);
    }
  }

  private count(model: string, usage?: Partial<TokenUsage>): void {
    const tokens = usage?.totalTokens ?? (usage?.promptTokens ?? 0) + (usage?.completionTokens ?? 0);
    const sofar = this.usage.get(model) ?? { calls: 0, tokens: 0, cost: 0 };
    this.usage.set(model, { calls: sofar.calls + 1, tokens: sofar.tokens + tokens, cost: sofar.cost + this.router.estimateCost(model, tokens) });
  }

  generateText(options: GenerateTextOptions, maxRetries?: number): Promise<GenerateTextResult> {
    return this.withModel(options, maxRetries, async (client, own, model) => {
      const result = await client.generateText(own);
      this.count(model, result.usage);
      return answeredBy(model, result);
    });
  }

  generateObject<T>(options: GenerateObjectOptions<T>, maxRetries?: number): Promise<GenerateObjectResult<T>> {
    // What the models before cost whose answers did not fit.
    const alsoPaid: object[] = [];
    return this.withModel(options, maxRetries, async (client, own, model) => {
      try {
        const result = await client.generateObject<T>(own);
        this.count(model, result.usage);
        const answer = answeredBy(model, result);
        return alsoPaid.length ? { ...answer, usage: { ...answer.usage, alsoPaid } } : answer;
      } catch (error: any) {
        if (error?.usage) {
          this.count(model, error.usage);
          const paid = { ...error.usage, model };
          withUsage(error, { ...paid, alsoPaid: [...alsoPaid] });
          alsoPaid.push(paid);
        }
        throw error;
      }
    }).catch((error) => {
      // The model that took over failed without saying a cost: the error still carries what was paid before it.
      throw error?.usage ? error : withUsage(error, alsoPaid[0]);
    });
  }

  streamText(options: StreamTextOptions, maxRetries?: number): Promise<AsyncIterable<StreamChunk>> {
    return this.withModel(options, maxRetries, async (client, own, model) => {
      const chunks = (await client.streamText(own))[Symbol.asyncIterator]();
      // Some clients connect only here. After the first piece another model could only repeat it.
      let next = await chunks.next();
      const count = (usage?: Partial<TokenUsage>) => this.count(model, usage);
      return (async function* () {
        let usage: Partial<TokenUsage> | undefined;
        try {
          for (; !next.done; next = await chunks.next()) {
            if (next.value.usage) usage = next.value.usage;
            yield answeredBy(model, next.value);
          }
        } finally {
          count(usage);
          if (!next.done) await chunks.return?.();
        }
      })();
    });
  }
}

/** `result`, whose tokens are to be paid at the price of `model`, not of the first one of the table. */
function answeredBy<R extends { usage?: Partial<TokenUsage> }>(model: string, result: R): R {
  return result.usage ? { ...result, usage: { ...result.usage, model } } : result;
}

/** The text of the last message that the user wrote. */
function lastQuestion(messages: GenerateTextOptions['messages']): string {
  const textOf = (content: any): string => (typeof content === 'string' ? content
    : Array.isArray(content) ? content.map((part) => part?.text ?? '').join(' ') : '');
  // Right after a tool result, the agent's own picture message is not a question.
  const asked = messages.filter(({ role, content }, i) => role === 'user' && !(messages[i - 1]?.role === 'tool' && isPictureNote(textOf(content))));
  return textOf(asked.pop()?.content);
}
