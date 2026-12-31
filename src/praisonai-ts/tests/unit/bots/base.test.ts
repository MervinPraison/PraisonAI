/**
 * Parity tests for src/bots/base.ts against praisonaiagents/bots/base.py
 * (and the format helpers from praisonaiagents/bots/format.py).
 */

import { describe, it, expect, jest } from '@jest/globals';
import {
  Agent, AgentTeam, ApprovalManager, BaseTool, Bot, BotOS, Router, RouterAgent, createDelegator, createSlackBot, createSubagentTool, tool,
} from '../../../src/index';
import { Task } from '../../../src/agent/types';
import { BotConfig } from '../../../src/bots/config';
import { DiscordBot } from '../../../src/bots/discord';
import { SlackChatBot } from '../../../src/bots/slack';
import { TelegramBot } from '../../../src/bots/telegram';
import { WhatsAppBot } from '../../../src/bots/whatsapp';
import { pluginTools } from '../../../src/tools/agent-tools';
import {
  BasePlatformAdapter,
  SendResult,
  SendErrorKind,
  classifySendError,
  chunkText,
  formatForDialect,
  escapeMarkdownV2,
  markdownToSlack,
  stripMarkdown,
  retryableForKind,
  type ChatId,
  type MessageContent,
  type SendOptions,
} from '../../../src/bots/base';
import { PlatformCapabilities } from '../../../src/bots/protocols';

/** Minimal adapter whose `send` is scripted per attempt; `sleep` is a no-op so retries are instant. */
class ScriptedAdapter extends BasePlatformAdapter {
  sends: Array<{ chatId: ChatId; content: MessageContent; options?: SendOptions }> = [];
  sleeps: number[] = [];
  typingCalls = 0;
  constructor(
    private readonly script: Array<SendResult | Error>,
    caps: PlatformCapabilities = new PlatformCapabilities(),
  ) {
    super();
    this.capabilities = caps;
  }
  async connect(): Promise<boolean> {
    return true;
  }
  async disconnect(): Promise<void> {}
  async getChatInfo(chatId: ChatId): Promise<Record<string, unknown>> {
    return { id: chatId };
  }
  async sendTyping(): Promise<void> {
    this.typingCalls += 1;
  }
  async send(chatId: ChatId, content: MessageContent, options?: SendOptions): Promise<SendResult> {
    this.sends.push({ chatId, content, options });
    const next = this.script.shift();
    if (next === undefined) return new SendResult({ ok: true, chatId, messageId: `m${this.sends.length}` });
    if (next instanceof Error) throw next;
    return next;
  }
  protected async sleep(seconds: number): Promise<void> {
    this.sleeps.push(seconds);
  }
}

function httpError(status: number, message = `HTTP ${status}`): Error & { status: number } {
  return Object.assign(new Error(message), { status });
}

describe('chunkText', () => {
  it('returns [] for empty text and the whole text when it fits or the limit is unlimited', () => {
    expect(chunkText('', 10)).toEqual([]);
    expect(chunkText('short', 10)).toEqual(['short']);
    expect(chunkText('x'.repeat(50), 0)).toEqual(['x'.repeat(50)]);
  });

  it('every chunk respects the max length and text is preserved', () => {
    const text = ['para one is here', 'para two is a bit longer than the first', 'p3'].join('\n\n');
    const chunks = chunkText(text, 20);
    expect(chunks.every((c) => c.length <= 20)).toBe(true);
    expect(chunks.length).toBeGreaterThan(1);
    // Joining the pieces back (dropping the separators that were consumed) reproduces the text.
    expect(chunks.join('').replace(/\s+/g, '')).toBe(text.replace(/\s+/g, ''));
  });

  it('prefers paragraph boundaries, then lines, then hard splits', () => {
    expect(chunkText('aaa\n\nbbb', 7)).toEqual(['aaa', 'bbb']);
    expect(chunkText('aaa\nbbb\nccc', 7)).toEqual(['aaa\nbbb', 'ccc']);
    expect(chunkText('abcdefghij', 4)).toEqual(['abcd', 'efgh', 'ij']);
  });

  it('splits a long line at a space, and a long word between two whole characters', () => {
    expect(chunkText('one two three four', 9)).toEqual(['one two', 'three', 'four']);
    expect(chunkText('one two three', 7)).toEqual(['one two', 'three']);
    // Never a blank message: the platforms refuse one.
    expect(chunkText('  abcdefgh', 5)).toEqual(['  abc', 'defgh']);
    expect(chunkText('one two   ', 7)).toEqual(['one two']);
    const family = '👨‍👩‍👧‍👦';
    for (const emoji of ['😀', '👍🏽', '🇬🇧', family, 'e\u0301']) {
      const chunks = chunkText('a' + emoji.repeat(300), 100);
      expect(chunks.join('')).toBe('a' + emoji.repeat(300));
      expect(chunks.every((c) => c.length <= 100 && c.replace(/^a/, '').split(emoji).join('') === '')).toBe(true);
    }
    expect(chunkText('x'.repeat(5) + family, 4).join('')).toBe('x'.repeat(5) + family);
  });

  it('control: a chunk longer than the limit never appears', () => {
    const chunks = chunkText('word '.repeat(200), 13);
    expect(chunks.some((c) => c.length > 13)).toBe(false);
  });
});

describe('classifySendError (Python classify_send_error)', () => {
  it('maps status codes to the SendErrorKind taxonomy and derives retryable', () => {
    const cases: Array<[number, SendErrorKind, boolean]> = [
      [429, SendErrorKind.RATE_LIMITED, true],
      [401, SendErrorKind.AUTH_FATAL, false],
      [403, SendErrorKind.FORBIDDEN, false],
      [404, SendErrorKind.TARGET_NOT_FOUND, false],
      [410, SendErrorKind.TARGET_NOT_FOUND, false],
      [400, SendErrorKind.INVALID_REQUEST, false],
      [408, SendErrorKind.TRANSIENT, true],
      [503, SendErrorKind.TRANSIENT, true],
      [418, SendErrorKind.UNKNOWN, true],
    ];
    for (const [status, kind, retryable] of cases) {
      const result = classifySendError(httpError(status));
      expect(result.ok).toBe(false);
      expect(result.errorKind).toBe(kind);
      expect(result.retryable).toBe(retryable);
    }
  });

  it('reads statusCode/status_code/error_code but ignores booleans', () => {
    expect(classifySendError(Object.assign(new Error('x'), { statusCode: 403 })).errorKind).toBe(SendErrorKind.FORBIDDEN);
    expect(classifySendError(Object.assign(new Error('x'), { status_code: 404 })).errorKind).toBe(SendErrorKind.TARGET_NOT_FOUND);
    expect(classifySendError(Object.assign(new Error('x'), { error_code: 429 })).errorKind).toBe(SendErrorKind.RATE_LIMITED);
    expect(classifySendError(Object.assign(new Error('plain'), { status: true })).errorKind).toBe(SendErrorKind.UNKNOWN);
  });

  it('treats Node network errors as transient (Python ConnectionError/OSError/TimeoutError)', () => {
    expect(classifySendError(Object.assign(new Error('reset'), { code: 'ECONNRESET' })).errorKind).toBe(SendErrorKind.TRANSIENT);
    const abort = new Error('aborted');
    abort.name = 'AbortError';
    expect(classifySendError(abort).errorKind).toBe(SendErrorKind.TRANSIENT);
  });

  it('falls back to the Python substring tables, in Python order', () => {
    expect(classifySendError(new Error('Too Many Requests: retry later')).errorKind).toBe(SendErrorKind.RATE_LIMITED);
    expect(classifySendError(new Error('Bad Request: chat not found')).errorKind).toBe(SendErrorKind.TARGET_NOT_FOUND);
    expect(classifySendError(new Error('Unauthorized')).errorKind).toBe(SendErrorKind.AUTH_FATAL);
    expect(classifySendError(new Error('bot was blocked by the user')).errorKind).toBe(SendErrorKind.FORBIDDEN);
    expect(classifySendError(new Error('Read timed out')).errorKind).toBe(SendErrorKind.TRANSIENT);
    expect(classifySendError(new Error('something odd')).errorKind).toBe(SendErrorKind.UNKNOWN);
    expect(classifySendError('string error').error).toBe('string error');
  });

  it('retryableForKind: null and non-permanent kinds retry, permanent kinds do not', () => {
    expect(retryableForKind(null)).toBe(true);
    expect(retryableForKind(SendErrorKind.UNKNOWN)).toBe(true);
    expect(retryableForKind(SendErrorKind.TRANSIENT)).toBe(true);
    expect(retryableForKind(SendErrorKind.RATE_LIMITED)).toBe(true);
    expect(retryableForKind(SendErrorKind.FORBIDDEN)).toBe(false);
    expect(retryableForKind(SendErrorKind.INVALID_REQUEST)).toBe(false);
  });
});

describe('SendResult', () => {
  it('defaults and toDict match the Python dataclass', () => {
    expect(new SendResult().toDict()).toEqual({
      ok: true,
      message_id: null,
      chat_id: null,
      message_ids: [],
      error: null,
      error_kind: null,
      retryable: true,
      retry_after: null,
      metadata: {},
    });
    expect(new SendResult({ ok: false, errorKind: SendErrorKind.FORBIDDEN }).toDict().error_kind).toBe('forbidden');
  });
});

describe('BasePlatformAdapter retry (Python _send_with_retry)', () => {
  it('retries a transient failure with exponential backoff and succeeds', async () => {
    const adapter = new ScriptedAdapter([httpError(503), httpError(502), new SendResult({ ok: true, messageId: 'ok' })]);
    const result = await adapter.deliver('chat', 'hello');
    expect(result.ok).toBe(true);
    expect(result.messageId).toBe('ok');
    expect(adapter.sends).toHaveLength(3);
    expect(adapter.sleeps).toEqual([0.5, 1.0]);
  });

  it('sends no more once its stop signal has fired', async () => {
    const stop = new AbortController();
    class Stoppable extends ScriptedAdapter {
      protected get stopSignal() {
        return stop.signal;
      }
      protected async sleep(seconds: number): Promise<void> {
        await super.sleep(seconds);
        stop.abort();
      }
    }
    const adapter = new Stoppable([httpError(503), httpError(503)]);
    const result = await adapter.deliver('chat', 'hello');
    expect(result.ok).toBe(false);
    expect(adapter.sends).toHaveLength(1);
    expect(adapter.sleeps).toEqual([0.5]);
    // Stopped already: it does not wait either.
    await adapter.deliver('chat', 'again');
    expect(adapter.sends).toHaveLength(2);
    expect(adapter.sleeps).toEqual([0.5]);
  });

  it('lets an adapter hand its wait on to the built-in one, typed as Promise<void>', async () => {
    class Longer extends BasePlatformAdapter {
      tries = 0;
      async connect(): Promise<boolean> {
        return true;
      }
      async disconnect(): Promise<void> {}
      async getChatInfo(): Promise<Record<string, unknown>> {
        return {};
      }
      async send(chatId: ChatId): Promise<SendResult> {
        if (this.tries++ === 0) throw httpError(503);
        return new SendResult({ ok: true, chatId });
      }
      // The type check of the tests fails here when `sleep` resolves with anything else.
      protected sleep(seconds: number): Promise<void> {
        return super.sleep(seconds / 100);
      }
    }
    const adapter = new Longer();
    expect((await adapter.deliver('chat', 'hello')).ok).toBe(true);
    expect(adapter.tries).toBe(2);
  });

  it('short-circuits a permanent failure after one attempt and reports the kind', async () => {
    const adapter = new ScriptedAdapter([httpError(403, 'Forbidden: bot was kicked')]);
    const result = await adapter.deliver('chat', 'hello');
    expect(result.ok).toBe(false);
    expect(result.errorKind).toBe(SendErrorKind.FORBIDDEN);
    expect(result.retryable).toBe(false);
    expect(result.chatId).toBe('chat');
    expect(adapter.sends).toHaveLength(1);
    expect(adapter.sleeps).toEqual([]);
  });

  it('exhausts maxRetries on persistent transient errors and returns the last failure', async () => {
    const adapter = new ScriptedAdapter([httpError(500), httpError(500), httpError(500), httpError(500)]);
    const result = await adapter.deliver('chat', 'hello');
    expect(result.ok).toBe(false);
    expect(result.errorKind).toBe(SendErrorKind.TRANSIENT);
    expect(adapter.sends).toHaveLength(3);
  });

  it('honours retryAfter from an adapter-returned SendResult over the backoff', async () => {
    const adapter = new ScriptedAdapter([
      new SendResult({ ok: false, error: 'flood', errorKind: SendErrorKind.RATE_LIMITED, retryAfter: 7 }),
      new SendResult({ ok: true, messageId: 'later' }),
    ]);
    const result = await adapter.deliver('chat', 'hello');
    expect(result.ok).toBe(true);
    expect(adapter.sleeps).toEqual([7]);
  });

  it('uses the adapter classifyError seam for thrown errors', async () => {
    class Native extends ScriptedAdapter {
      classifyError(): SendResult {
        return new SendResult({ ok: false, error: 'native', errorKind: SendErrorKind.AUTH_FATAL, retryable: false });
      }
    }
    const adapter = new Native([new Error('weird sdk error')]);
    const result = await adapter.deliver('chat', 'x');
    expect(result.errorKind).toBe(SendErrorKind.AUTH_FATAL);
    expect(adapter.sends).toHaveLength(1);
  });
});

describe('BasePlatformAdapter deliver', () => {
  it('chunks long text, only replies on the first chunk, and aggregates message ids', async () => {
    const adapter = new ScriptedAdapter([], new PlatformCapabilities({ maxMessageLength: 5, supportsTyping: true }));
    const result = await adapter.deliver('c', 'aaaa\n\nbbbb\n\ncccc', { replyTo: 'r1' });
    expect(result.ok).toBe(true);
    expect(adapter.sends.map((s) => s.content)).toEqual(['aaaa', 'bbbb', 'cccc']);
    expect(adapter.sends.map((s) => s.options?.replyTo)).toEqual(['r1', null, null]);
    expect(result.messageIds).toEqual(['m1', 'm2', 'm3']);
    expect(result.messageId).toBe('m3');
    expect(result.metadata).toEqual({ chunks: 3 });
    expect(adapter.typingCalls).toBe(1);
  });

  it('skips typing when disabled or unsupported, and passes object content through unchanged', async () => {
    const noTyping = new ScriptedAdapter([], new PlatformCapabilities({ supportsTyping: false }));
    await noTyping.deliver('c', 'hi');
    expect(noTyping.typingCalls).toBe(0);
    const optOut = new ScriptedAdapter([], new PlatformCapabilities({ supportsTyping: true }));
    await optOut.deliver('c', 'hi', { typing: false });
    expect(optOut.typingCalls).toBe(0);
    const payload = { blocks: [1, 2, 3] };
    await optOut.deliver('c', payload);
    expect(optOut.sends[1].content).toBe(payload);
  });

  it('a failed chunk carries the ids already delivered', async () => {
    const adapter = new ScriptedAdapter(
      [new SendResult({ ok: true, messageId: 'first' }), httpError(404)],
      new PlatformCapabilities({ maxMessageLength: 3 }),
    );
    const result = await adapter.deliver('c', 'aaa\n\nbbb');
    expect(result.ok).toBe(false);
    expect(result.messageIds).toEqual(['first']);
  });

  it('formats through the declared markdown dialect before chunking', async () => {
    const slack = new ScriptedAdapter([], new PlatformCapabilities({ markdownDialect: 'slack' }));
    await slack.deliver('c', '**bold** [link](https://x.y)');
    expect(slack.sends[0].content).toBe('*bold* <https://x.y|link>');
  });
});

describe('BasePlatformAdapter defaults', () => {
  it('capability getters, editMessage/deleteMessage fallbacks, canonicalize and stop', async () => {
    const adapter = new ScriptedAdapter([]);
    expect(adapter.maxMessageLength).toBe(4096);
    expect(adapter.supportsEdit).toBe(false);
    expect(adapter.supportsTyping).toBe(true);
    expect(adapter.maxRetries).toBe(3);
    expect(adapter.retryBaseDelay).toBe(0.5);
    expect(adapter.supervisedInbound).toBe(true);
    const edit = await adapter.editMessage('c', 'm1', 'new');
    expect(edit.ok).toBe(false);
    expect(edit.error).toBe('edit_not_supported');
    expect(edit.metadata).toEqual({ message_id: 'm1' });
    expect(await adapter.deleteMessage('c', 'm1')).toBe(false);
    expect(adapter.canonicalize('whatsapp', '123@lid')).toBe('123@lid');
    await expect(adapter.start()).rejects.toThrow('must implement start()');
    await expect(adapter.stop()).resolves.toBeUndefined();
  });

  it('editMessage throws when supportsEdit is declared but not implemented', async () => {
    const adapter = new ScriptedAdapter([], new PlatformCapabilities({ supportsEdit: true }));
    await expect(adapter.editMessage('c', 'm', 'x')).rejects.toThrow('override editMessage');
  });
});

describe('format helpers (Python bots/format.py)', () => {
  it('escapeMarkdownV2 escapes every reserved character', () => {
    expect(escapeMarkdownV2('a_b*c[d]e(f)g~h`i>j#k+l-m=n|o{p}q.r!s\\t')).toBe(
      'a\\_b\\*c\\[d\\]e\\(f\\)g\\~h\\`i\\>j\\#k\\+l\\-m\\=n\\|o\\{p\\}q\\.r\\!s\\\\t',
    );
    expect(escapeMarkdownV2('')).toBe('');
  });

  it('markdownToSlack converts links, bold and headings', () => {
    expect(markdownToSlack('# Title\n**b** [l](https://u.v)')).toBe('*Title*\n*b* <https://u.v|l>');
  });

  it('stripMarkdown unwraps paired delimiters but keeps literal identifiers', () => {
    expect(stripMarkdown('## Head\n**bold** _it_ `code` [l](https://u.v) svc_1 *.py a*b')).toBe(
      'Head\nbold it code l svc_1 *.py a*b',
    );
  });

  it('formatForDialect returns the Python (text, parse_mode) pairs', () => {
    expect(formatForDialect('a.b', 'telegram_markdown_v2')).toEqual(['a\\.b', 'MarkdownV2']);
    expect(formatForDialect('**x**', 'slack')).toEqual(['*x*', null]);
    expect(formatForDialect('**x**', 'discord_markdown')).toEqual(['**x**', null]);
    expect(formatForDialect('**x**', 'markdown')).toEqual(['x', null]);
    expect(formatForDialect(null, 'slack')).toEqual(['', null]);
  });
});

describe('autoApproveTools: false', () => {
  const clock = (approval?: boolean, name = 'clock') => tool({ name, description: 'The time', approval, execute: async () => 'noon' });
  const agent = (more: object = {}) => new Agent({ name: 'Helper', instructions: 'Help.', llm: 'openai/gpt-6-luna', apiKey: 'dummy', verbose: false, ...more } as any);
  const needsApproval = /autoApproveTools: false needs an agent that asks .*approval.*remove autoApproveTools/;
  const off = { token: 'T', apiUrl: 'http://127.0.0.1:1', autoApproveTools: false };
  const make = (given: any) => () => new TelegramBot({ ...off, agent: given });

  it('is refused by every bot whose agent runs a tool without asking', () => {
    for (const Adapter of [TelegramBot, DiscordBot, SlackChatBot, WhatsAppBot]) {
      const build = (options: object) => () => new (Adapter as any)({ ...off, ...options });
      expect(build({ agent: agent({ tools: [clock()] }) })).toThrow(needsApproval);
      expect(build({ agent: agent(), routes: { group: agent({ tools: [clock()] }) } })).toThrow(needsApproval);
      expect(build({ agent: agent(), routes: { dm: agent({ tools: [clock()] }) } })).toThrow(needsApproval);
      expect(build({ agent: agent() })).not.toThrow();
      expect(() => (build({})() as any).setAgent(agent({ tools: [clock()] }))).toThrow(needsApproval);
    }
    expect(make(agent({ tools: [clock()] }))).toThrow(/agent 'Helper' runs the tool 'clock' without asking/);
  });

  it('is refused by Bot, BotOS and createSlackBot too, and in a config', async () => {
    const helper = agent({ tools: [clock()] });
    expect(() => new Bot('telegram', { ...off, agent: helper })).toThrow(needsApproval);
    expect(() => new Bot('telegram', { ...off, routes: { dm: helper } })).toThrow(needsApproval);
    expect(() => new Bot('telegram', { ...off, routes: { group: helper } })).toThrow(needsApproval);
    for (const config of [{ autoApproveTools: false }, new BotConfig({ autoApproveTools: false })]) {
      expect(() => new Bot('telegram', { token: 'T', config, agent: helper })).toThrow(needsApproval);
      expect(() => new TelegramBot({ token: 'T', config, agent: helper })).toThrow(needsApproval);
      for (const Made of [TelegramBot, Bot.bind(null, 'telegram')] as any[]) expect(() => new Made({ token: 'T', config, autoApproveTools: true, agent: helper })).not.toThrow();
    }
    // Text, as from the environment, is shown as text.
    expect(() => new TelegramBot({ token: 'T', autoApproveTools: 'true' as any, agent: helper })).toThrow(/^autoApproveTools: "true" needs/);
    const bot = new Bot('telegram', off);
    expect(() => bot.setAgent(helper)).toThrow(needsApproval);
    expect(bot.hasAgent).toBe(false);
    expect(() => new BotOS({ agent: helper, bots: [bot] })).toThrow(needsApproval);
    await expect(createSlackBot({ botToken: 'T', signingSecret: 'S', apiUrl: off.apiUrl, autoApproveTools: false, agent: helper }).start()).rejects.toThrow(needsApproval);
  });

  it('is fine with an agent that asks, by itself or in its tools', () => {
    for (const approval of [true, new ApprovalManager()]) expect(make(agent({ tools: [clock()], approval }))).not.toThrow();
    expect(make(agent({ tools: [clock(true)] }))).not.toThrow();
    expect(make(agent({ tools: [clock(true), clock(undefined, 'date')] }))).toThrow(/runs the tool 'date' without asking\. Use/);
    // The AI SDK's function decides for each call, and nothing asks for a tool that describes itself without a question.
    expect(make(agent({ tools: [{ name: 'clock', needsApproval: () => false, execute: async () => 'noon' }] }))).toThrow(needsApproval);
    class Own extends BaseTool { name = 'clock'; description = 'The time'; needsApproval = true; async run() { return 'noon'; } }
    expect(make(agent({ tools: [new Own()] }))).toThrow(needsApproval);
  });

  it.each([
    ['suggest', 'write_file', false], [true, 'write_file', false],
    ['auto_edit', 'write_file', true], ['auto_edit', 'delete_file', false], ['full_auto', 'delete_file', true],
    [{ enabled: false, level: 'full_auto' }, 'write_file', false],
  ])('with autonomy %j and the tool %s: refused %s', (autonomy, name, refused) => {
    const level = new RegExp(`runs (the tool '${name}'|it) without asking, because its autonomy is '${autonomy}'. Set it to 'suggest'`);
    const helper = agent({ approval: true, autonomy });
    for (const given of [
      agent({ tools: [clock(true, name)], approval: true, autonomy }),
      new AgentTeam({ agents: [helper], tasks: [new Task({ name: 'time', description: 'Do it', tools: [{ [name]: { execute: async () => 'x' } }] } as any)] }),
    ]) refused ? expect(make(given)).toThrow(level) : expect(make(given)).not.toThrow();
  });

  it('counts tools from anywhere', () => {
    const runtime = {
      runtimeVersion: '1', capabilities: () => ({}), supports: () => true, runTurn: async () => ({ content: 'x', metadata: {}, error: null }), async *streamTurn() {},
      executeAgent: async () => ({}), async *streamAgent() {}, validateConfig: async () => [], healthCheck: async () => ({}),
    };
    const connection = Object.assign([{ name: 'remote', inputSchema: { type: 'object' }, execute: async () => 'x' }], { isConnected: true });
    for (const more of [
      { tools: connection }, { toolFunctions: { clock: () => 'noon' } }, { toolsets: ['web'] }, { web: true }, { skills: ['./skills'] },
      { toolConfig: { allowGlobalTools: true } }, { tools: [{ type: 'web_search' }] },
      { tools: [{ type: 'web_search' }], approval: true }, // the provider runs it, so nothing here can ask
      { backend: { execute: async () => 'x' }, approval: true }, { runtime: { ...runtime, runtimeName: 'elsewhere' }, approval: true },
    ]) expect(make(agent(more))).toThrow(needsApproval);
    expect(make(agent({ web: true }))).toThrow(/gets the tools of `web` when it runs/);
    for (const more of [{ runtime: true, tools: [clock()], approval: true }, { skills: [] }, { web: { search: false } },
      { tools: [{ type: 'function', function: { name: 'later', parameters: {} } }], toolConfig: { allowGlobalTools: true }, approval: true },
      { tools: [clock()], autonomy: 'auto_edit' }]) expect(make(agent(more))).not.toThrow();
    const late = agent();
    late.registerToolFunction('clock', () => 'noon');
    expect(make(late)).toThrow(needsApproval);
    const pair = [agent({ approval: true }), agent({ approval: true })];
    pair[0].handoffs.push({ targetAgent: pair[1] } as any);
    pair[1].handoffs.push({ targetAgent: pair[0] } as any);
    expect(make(pair[0])).not.toThrow();
  });

  it.each<[string, (one: Agent) => object]>([
    ['a handoff', (one) => ({ handoffs: [one] })],
    ['asTool()', (one) => ({ tools: [one.asTool()] })],
    ['the agent in tools', (one) => ({ tools: [one] })],
    ['createSubagentTool()', (one) => ({ tools: [createSubagentTool(one)] })],
    ['toAISDKTool()', (one) => ({ tools: { ask: createSubagentTool(one).toAISDKTool() } })],
    ['toFunctionTool()', (one) => ({ tools: [createSubagentTool(one).toFunctionTool()] })],
    ['toolFunctions', (one) => ({ toolFunctions: { ask: createSubagentTool(one).toFunctionTool() } })],
    ['createDelegator()', (one) => ({ tools: createDelegator({ subagents: [one] }).tools })],
  ])('looks at the agent behind %s, and not at the passing on', (_, passOn) => {
    expect(make(agent({ ...passOn(agent({ name: 'Second', tools: [clock()] })), approval: true }))).toThrow(/agent 'Second' runs the tool 'clock'/);
    expect(make(agent(passOn(agent({ name: 'Second', tools: [clock()], approval: true }))))).not.toThrow();
    expect(make(agent(passOn(agent({ name: 'Second' }))))).not.toThrow();
  });

  it('knows the tools of a second copy of the package', () => {
    // `require('praisonai')` and `import 'praisonai'` each load their own.
    jest.isolateModules(() => {
      const other = require('../../../src/index');
      const given = { name: 'Second', instructions: 'Help.', llm: 'openai/gpt-6-luna', apiKey: 'dummy', verbose: false };
      expect(make(new other.Agent({ ...given, tools: [other.tool({ name: 'clock', description: 'The time', approval: true, execute: async () => 'noon' })] }))).not.toThrow();
      expect(make(agent({ tools: [new other.Agent({ ...given, tools: [clock()] }).asTool()], approval: true }))).toThrow(/agent 'Second'/);
    });
  });

  it('looks into teams and routers, and refuses what it cannot look into', () => {
    const plain = agent();
    const helper = agent({ name: 'Second', tools: [clock()] });
    const asks = agent({ tools: [clock()], approval: true });
    const task = (more: object) => new Task({ name: 'time', description: 'Say the time', ...more } as any);
    expect(make(new AgentTeam([plain, asks]))).not.toThrow();
    expect(make(new Router({ a: { agent: plain, keywords: ['a'] }, b: { agent: asks } }))).not.toThrow();
    expect(make(new AgentTeam([plain, helper]))).toThrow(/agent 'Second'/);
    expect(make(new Router({ a: { agent: plain, keywords: ['a'] }, b: { agent: helper } }))).toThrow(/agent 'Second'/);
    expect(make(new AgentTeam({ agents: [plain], tasks: [task({ agent: helper })] }))).toThrow(/agent 'Second'/);
    const changed = task({ agent: asks });
    const later = new AgentTeam({ agents: [asks], tasks: [changed] });
    changed.agent = helper; // the team runs the agent that the task has now
    expect(make(later)).toThrow(/agent 'Second'/);
    expect(make(new RouterAgent({ routes: [{ agent: plain, condition: () => false }], defaultAgent: helper } as any))).toThrow(/agent 'Second'/);
    const team = (agents: Agent[], given: object, more = {}) => make(new AgentTeam({ agents, tasks: [task(given)], ...more } as any));
    expect(team([asks, plain], { tools: [clock()] })).toThrow(/the task 'time' has the tool 'clock', and agent 'Helper' runs it without asking/);
    expect(team([asks], { tools: [clock()] })).not.toThrow();
    expect(team([plain], { tools: [clock(true)] })).not.toThrow();
    expect(team([asks], { tools: [helper.asTool()] })).toThrow(/agent 'Second'/);
    // The task's own agent runs it, unless a manager gives it to another one.
    expect(team([plain, asks], { agent: asks, tools: [clock()] })).not.toThrow();
    expect(team([plain, asks], { agent: asks, tools: [clock()] }, { process: 'hierarchical' })).toThrow(/the task 'time'/);
    expect(team([plain], { agent: plain, agentConfig: { name: 'Third' } })).not.toThrow();
    expect(team([asks], {}, { planning: { tools: [clock()] } })).toThrow(/the planner of the team runs the tool 'clock'/);
    expect(team([asks], {}, { planning: { tools: [helper] } })).toThrow(/agent 'Second'/);
    for (const planning of [true, { tools: [clock(true)] }]) expect(team([asks], {}, { planning })).not.toThrow();
    pluginTools.push({ name: 'plugged', execute: async () => 'x' });
    try {
      expect(team([asks], {}, { planning: true })).toThrow(/the planner of the team runs the tool 'plugged'/);
      expect(team([asks], {}, { process: 'hierarchical' })).toThrow(/the manager of the team runs the tool 'plugged'/);
      expect(team([asks], {})).not.toThrow();
    } finally { pluginTools.length = 0; }
    expect(make(new AgentTeam({ agents: [plain], tasks: [task({ agentConfig: { name: 'Third' } })] }))).toThrow(needsApproval);
    expect(make({ name: 'own', chat: async () => 'hi' })).toThrow(/cannot see which tools agent 'own' runs/);
    for (const routes of [[], [{ path: '/' }]]) expect(make({ name: 'own', chat: async () => 'hi', routes })).toThrow(/cannot see which tools/);
  });

  it('Bot takes another agent after one that got tools', async () => {
    const late = agent();
    const bot = new Bot('telegram', { ...off, agent: late });
    late.registerToolFunction('clock', () => 'noon');
    await expect(bot.adapter()).rejects.toThrow(needsApproval);
    await expect(bot.setAgent(agent()).adapter()).resolves.toBeInstanceOf(TelegramBot);
  });

  it('true and the default print nothing; a setting without effect is named, also from a BotConfig', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const helper = agent({ tools: [clock()] });
    new TelegramBot({ token: 'T', agent: helper });
    new TelegramBot({ token: 'T', agent: helper, autoApproveTools: true });
    new TelegramBot({ token: 'T', agent: helper, config: new BotConfig({ allowedUsers: ['1'] }) });
    new TelegramBot({ ...off, agent: agent() });
    expect(warn).not.toHaveBeenCalled();
    new TelegramBot({ token: 'T', config: new BotConfig({ workspaceAccess: 'ro', workspaceDir: '/srv' }) });
    expect(warn.mock.calls.flat().join(' ')).toContain('no effect in JavaScript yet: workspaceDir, workspaceAccess.');
    warn.mockClear();
    new TelegramBot({ token: 'T', streaming: false, debounceMs: 0, workspaceAccess: 'ro' });
    expect(warn.mock.calls.flat().join(' ')).toContain('no effect in JavaScript yet: workspaceAccess.');
    warn.mockRestore();
  });
});
