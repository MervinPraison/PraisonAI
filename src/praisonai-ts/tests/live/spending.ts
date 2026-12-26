/**
 * The limit on what a run of the live tests may cost.
 *
 * It sits in `fetch`, below the SDK, and does not trust the SDK's own count:
 * before a request is sent, the most that it can cost is written to a file. When
 * the answer says what was used, the real cost takes its place. A request that
 * could cross the limit is not sent. So the limit holds
 *
 * - when a client, or jest, tries again: each try is a request of its own;
 * - when a request fails, is cancelled, or says nothing of its cost: the most counts;
 * - for all test files together: they share the file, and jest runs them one by one.
 *
 * A provider that fails again and again would use up the money of the others, as
 * each failed request counts with the most. After FAILURES_IN_A_ROW nothing more is
 * asked of it, and the others go on.
 */
import * as fs from 'node:fs';
import providers from './providers.json';

export type ProviderId = 'openai' | 'anthropic' | 'google';
export const PROVIDERS = { openai: providers.openai, anthropic: providers.anthropic, google: providers.google };

/** A model that no provider has. The only other name that may be asked. */
export const NO_SUCH_MODEL = 'no-such-model-of-praisonai';

/** US dollars for one run. `LIVE_TEST_BUDGET` can only lower it. */
export const MOST_PER_RUN = 0.25;
export function runBudget(wanted = process.env.LIVE_TEST_BUDGET): number {
  if (!wanted) return MOST_PER_RUN;
  const budget = Number(wanted);
  if (!(budget > 0)) throw new Error('LIVE_TEST_BUDGET has to be a number of US dollars above 0.');
  return Math.min(budget, MOST_PER_RUN);
}

/** Bytes of a request. Less than 100,000 tokens, from where on Claude Haiku costs more. */
const LONGEST_REQUEST = 90_000;
/** Tokens that a provider may add to what we send: its own words about tools, and a picture. */
const ADDED_TOKENS = 3000;

/** Failures of one provider (429 or 5xx), one after the other, after which it is left alone. */
export const FAILURES_IN_A_ROW = 5;
/** What a dearer service costs at most, in usual prices. A project of OpenAI can have one set for all its requests. */
const DEARER = 2;

export interface Tokens { input: number; output: number; cacheWrite: number; dearer?: boolean }

/** The lines of the file. `most` is replaced by the `paid` of the same id. */
type Line =
  | { type: 'asked'; id: string; provider: ProviderId; test: string; client: string; most: number }
  | { type: 'paid'; id: string; usd: number; input: number; output: number; dearer?: ProviderId }
  | { type: 'answered'; provider: ProviderId; status: number }
  /** What the SDK counted beyond the lines above. */
  | { type: 'more'; provider: ProviderId; test: string; usd: number }
  /** For all providers, or for the one that is named. */
  | { type: 'stopped'; test: string; reason: string; provider?: ProviderId };

/** What a run has cost so far, in a file that all test files and the reporter read. */
export class Ledger {
  private made = 0;
  constructor(readonly file: string, readonly budget = runBudget()) {}

  lines(): Line[] {
    if (!fs.existsSync(this.file)) return [];
    return fs.readFileSync(this.file, 'utf8').split('\n').filter(Boolean).map((line) => JSON.parse(line));
  }

  write(line: Line): void {
    fs.appendFileSync(this.file, `${JSON.stringify(line)}\n`);
  }

  /** US dollars, with the most for each request whose cost is not known. */
  total(lines = this.lines()): number {
    const paid = new Map(lines.flatMap((line) => (line.type === 'paid' ? [[line.id, line.usd]] : [])));
    return lines.reduce((sum, line) => sum + (line.type === 'asked' ? paid.get(line.id) ?? line.most : line.type === 'more' ? line.usd : 0), 0);
  }

  /** Why no more requests are sent, to any provider or to this one. */
  stopped(provider?: ProviderId): string | undefined {
    return this.lines().flatMap((line) => (line.type === 'stopped' && (!line.provider || line.provider === provider) ? [line.reason] : []))[0];
  }

  /** The id for a request, or undefined when it might cross the limit. From then on nothing is sent. */
  reserve({ most, ...line }: Omit<Extract<Line, { type: 'asked' }>, 'type' | 'id'>): string | undefined {
    if (this.stopped(line.provider)) return undefined;
    const total = this.total();
    // Who has answered at a dearer price will do so again.
    if (this.lines().some((each) => each.type === 'paid' && each.dearer === line.provider)) most *= DEARER;
    if (total + most > this.budget) {
      this.write({
        type: 'stopped', test: line.test,
        reason: `The live tests stopped at their limit of $${this.budget}: $${total.toFixed(4)} is counted, and the next request could cost $${most.toFixed(4)}.`,
      });
      return undefined;
    }
    const id = `${process.pid}-${Date.now().toString(36)}-${++this.made}-${Math.random().toString(36).slice(2, 8)}`;
    this.write({ type: 'asked', id, most, ...line });
    return id;
  }

  /** Notes how a provider answered, and leaves it alone when it only fails. `limits` tells which limit it named. */
  answered(provider: ProviderId, status: number, test: string, limits = ''): void {
    this.write({ type: 'answered', provider, status });
    const last = this.lines().flatMap((line) => (line.type === 'answered' && line.provider === provider ? [line.status] : [])).slice(-FAILURES_IN_A_ROW);
    if (last.length < FAILURES_IN_A_ROW || !last.every((each) => each === 429 || each >= 500) || this.stopped(provider)) return;
    this.write({
      type: 'stopped', test, provider,
      reason: `${PROVIDERS[provider].label} failed ${FAILURES_IN_A_ROW} times in a row (${last.join(', ')}), so nothing more was asked of it.${limits && ` It named: ${limits}.`}`,
    });
  }
}

/** What an answer says about waiting, and which limits are used up. The log is public: no number tells how much the account may use. */
const limitsIn = (headers: Headers): string =>
  [...headers].flatMap(([name, value]) => (/^(retry-after|x-should-retry)/.test(name) ? [`${name} ${value}`]
    : /^(anthropic-|x-)ratelimit-.*remaining/.test(name) && value.trim() === '0' ? [`${name} 0`] : [])).join(', ') || 'no limit that is used up';

const usd = ({ input, output, cacheWrite, dearer }: Tokens, { price }: { price: { input: number; output: number; cacheWrite: number } }): number =>
  ((input * price.input + output * price.output + cacheWrite * price.cacheWrite) / 1e6) * (dearer ? DEARER : 1);

/** The most tokens that the answer may have, under each name that the providers use. Undefined when none limits it. */
function limitOf(body: any): number | undefined {
  const given = [body.max_completion_tokens, body.max_output_tokens, body.max_tokens, body.generationConfig?.maxOutputTokens].filter((value) => value !== undefined);
  return given.length > 0 && given.every((value) => Number.isInteger(value) && value >= 1) ? Math.max(...given) : undefined;
}

/** The most that a request can cost: a token has at least one byte, and the answer ends at its limit. */
export function mostOf(provider: ProviderId, rawBody: string, limit: number): number {
  const input = Buffer.byteLength(rawBody) + ADDED_TOKENS;
  const { price } = PROVIDERS[provider];
  return usd({ input: 0, output: limit, cacheWrite: input }, { price: { ...price, cacheWrite: Math.max(price.input, price.cacheWrite) } });
}

const isDearer = (service: unknown): boolean => /priority|fast/i.test(String(service));
const count = (value: unknown): number => (typeof value === 'number' && value > 0 ? value : 0);

/**
 * The billed tokens in an answer, as JSON or as events; undefined while the last
 * count has not come. What came from a cache is counted at the full price.
 */
export function tokensIn(text: string): Tokens | undefined {
  const events: any[] = [];
  const whole = !/^(data|event):/m.test(text);
  for (const part of whole ? [text] : text.split('\n').flatMap((line) => (line.startsWith('data:') ? [line.slice(5)] : []))) {
    try {
      events.push(JSON.parse(part));
    } catch {
      // `[DONE]`, or a line that has not come to its end.
    }
  }
  const tokens: Tokens = { input: 0, output: 0, cacheWrite: 0 };
  let final = false;
  for (const event of events) {
    const said = event?.usage ?? event?.message?.usage;
    tokens.dearer ||= [event?.service_tier, event?.response?.service_tier, said?.service_tier, said?.speed, event?.usageMetadata?.serviceTier].some(isDearer);
    const google = event?.usageMetadata;
    const usage = google ?? event?.usage ?? event?.response?.usage ?? event?.message?.usage;
    if (!usage) continue;
    if (google) {
      tokens.input = count(google.promptTokenCount) + count(google.toolUsePromptTokenCount);
      tokens.output = Math.max(count(google.candidatesTokenCount) + count(google.thoughtsTokenCount), count(google.totalTokenCount) - tokens.input);
      final ||= Boolean(event.candidates?.[0]?.finishReason || event.promptFeedback?.blockReason);
      continue;
    }
    // Claude repeats its counts as they grow, and counts what went through its cache apart.
    const claudeRead = count(usage.cache_read_input_tokens);
    tokens.input = Math.max(tokens.input, count(usage.prompt_tokens) || count(usage.input_tokens) + claudeRead);
    tokens.output = Math.max(tokens.output, count(usage.completion_tokens) || count(usage.output_tokens));
    tokens.cacheWrite = Math.max(tokens.cacheWrite, count(usage.cache_creation_input_tokens)
      || count((usage.prompt_tokens_details ?? usage.input_tokens_details)?.cache_write_tokens));
    final ||= whole || event.type !== 'message_start';
  }
  return final && tokens.input + tokens.output > 0 ? tokens : undefined;
}

/** `response`, with what it cost written down as soon as it says so. */
function counted(response: Response, paid: (tokens: Tokens) => void): Response {
  if (!response.body) return response;
  const decoder = new TextDecoder();
  let text = '';
  const read = (more: string) => {
    text += more;
    const tokens = tokensIn(text);
    if (tokens) paid({ ...tokens, dearer: tokens.dearer || isDearer(response.headers.get('x-gemini-service-tier')) });
  };
  const body = response.body.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      read(decoder.decode(chunk, { stream: true }));
      controller.enqueue(chunk);
    },
    flush() {
      read(decoder.decode());
    },
  }));
  const copy = new Response(body, { status: response.status, statusText: response.statusText, headers: response.headers });
  // A response that is made by hand has no address, and errors name it.
  return Object.defineProperty(copy, 'url', { value: response.url });
}

/** Refused here and not sent. No client tries again after a 403. */
const refusal = (message: string): Response =>
  new Response(JSON.stringify({ type: 'error', error: { type: 'permission_error', code: 403, message } }), {
    status: 403, headers: { 'content-type': 'application/json' },
  });

export interface CapOptions {
  ledger: Ledger;
  /** Name of the test that runs. */
  test?: () => string;
  /** Hosts that cost nothing here, such as NVIDIA's with its own key. */
  uncounted?: readonly string[];
}

/** `send` for live tests: only to the providers, only their cheap models, and never above the limit. */
export function cappedFetch(send: typeof fetch, { ledger, test = () => '', uncounted = [] }: CapOptions): typeof fetch {
  return async (input, init) => {
    const url = new URL(typeof input === 'string' || input instanceof URL ? String(input) : input.url);
    if (uncounted.includes(url.hostname)) return send(input, init);
    const provider = (Object.keys(PROVIDERS) as ProviderId[]).find((id) => PROVIDERS[id].host === url.hostname);
    if (!provider || url.protocol !== 'https:') throw new Error(`A live test may not ask ${url.hostname}.`);
    if (typeof init?.body !== 'string') return refusal('A live test sends its request as text, so that its cost can be told.');

    const body = JSON.parse(init.body);
    const model = provider === 'google' ? /\/models\/([^/:]+):(?:stream)?generateContent$/i.exec(url.pathname)?.[1] : body.model;
    const known = provider === 'google' || /\/(chat\/completions|responses|messages)$/.test(url.pathname);
    if (!known || (model !== PROVIDERS[provider].model && model !== NO_SUCH_MODEL)) {
      return refusal(`A live test may not ask ${provider} for ${model ?? url.pathname}: its price is not in providers.json.`);
    }
    const limit = limitOf(body);
    if (limit === undefined) return refusal('A live test has to set maxTokens, a whole number of at least 1: without it, the cost of an answer has no limit.');
    if (Buffer.byteLength(init.body) > LONGEST_REQUEST) return refusal(`A live test may send ${LONGEST_REQUEST} bytes at most.`);
    // Anything else would cost more than is counted here.
    if ((body.n ?? 1) > 1 || (body.generationConfig?.candidateCount ?? 1) > 1 || costsMore(body)) {
      return refusal('A live test asks for one answer at the usual price, and only offers tools of its own.');
    }
    const elsewhere = notInBody(body);
    if (elsewhere) return refusal(`A live test may not send ${elsewhere}: what it stands for is not in the request, so its cost cannot be told.`);

    const client = /ai-sdk\//.test(new Headers(init.headers).get('user-agent') ?? '') ? 'ai-sdk' : 'own';
    const id = ledger.reserve({ provider, test: test(), client, most: mostOf(provider, init.body, limit) });
    if (!id) return refusal(ledger.stopped(provider) ?? 'The live tests stopped at their limit.');
    const response = await send(input, init);
    ledger.answered(provider, response.status, test(), limitsIn(response.headers));
    return counted(response, (tokens) => ledger.write({
      type: 'paid', id, usd: usd(tokens, PROVIDERS[provider]), input: tokens.input, output: tokens.output,
      ...(tokens.dearer ? { dearer: provider } : {}),
    }));
  };
}

/** Whether a tool is one that the provider runs, such as a web search, or the request asks for a dearer service. */
function costsMore({ tools = [], web_search_options: search, service_tier: tier, serviceTier = tier, speed }: any): boolean {
  // Claude's own tools have a `type`, and can have an `input_schema` as well.
  const ours = (tool: any) => (tool.functionDeclarations ? Object.keys(tool).length === 1
    : tool.type === 'function' || (Boolean(tool.input_schema) && ['custom', undefined].includes(tool.type)));
  return Boolean(search ?? serviceTier ?? speed) || !tools.every(ours);
}

/** Settings that bring in text from elsewhere, or have another model answer. */
const FROM_ELSEWHERE = ['previous_response_id', 'conversation', 'prompt', 'mcp_servers', 'fallbacks', 'cachedContent', 'cached_content'];

/**
 * The first field that stands for something the provider gets from elsewhere, which
 * no byte of the request counts. The AI SDK's `item_reference` may stay: it names
 * thoughts and calls of the same test, for which ADDED_TOKENS has room.
 */
function notInBody({ tools: _tools, ...body }: any): string | undefined {
  return FROM_ELSEWHERE.find((name) => body[name] != null) ?? partNotInBody(body);
}

function partNotInBody(value: any): string | undefined {
  if (!value || typeof value !== 'object') return undefined;
  if (typeof value.file_url === 'string') return 'file_url';
  if (typeof value.file_id === 'string') return 'file_id';
  // In Gemini an address; OpenAI's `file_data` is the file itself.
  if (value.fileData || (value.file_data && typeof value.file_data === 'object')) return 'fileData';
  const address = value.image_url?.url ?? value.image_url ?? (value.type === 'url' ? value.url : undefined);
  if (typeof address === 'string' && !/^data:/i.test(address)) return 'the address of a picture or document';
  for (const [name, part] of Object.entries(value)) {
    // What a model or a tool of ours has said is only text, whatever its names are.
    if (name === 'args' || name === 'response' || (name === 'input' && value.type === 'tool_use') || /schema|format/i.test(name)) continue;
    const found = partNotInBody(part);
    if (found) return found;
  }
  return undefined;
}
