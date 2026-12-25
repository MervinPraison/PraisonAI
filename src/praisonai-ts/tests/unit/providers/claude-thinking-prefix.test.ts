/**
 * Claude 5.1 and later refuse a thinking block when anything before it has
 * changed: instructions, tools or messages. This Claude checks that as the API
 * does (https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks):
 * the signature of each block is what came before it.
 */
import { createAnthropic } from '@ai-sdk/anthropic';
import { Agent } from '../../../src/agent/simple';

interface Reply { text?: string; call?: boolean }
const CALL: Reply = { call: true };

function claude(replies: Reply[]) {
  /** The number of thinking blocks in each request. */
  const kept: number[] = [];
  const fetch = async (_url: unknown, init?: RequestInit): Promise<Response> => {
    const { system, tools, messages, stream } = JSON.parse(String(init!.body));
    const before: unknown[] = [system, tools];
    let last = '';
    const sign = () => `${JSON.stringify(before)}|after ${last.length}`;
    const json = (body: object, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
    kept.push(0);
    for (const [index, { role, content }] of messages.entries()) {
      const blocks: any[] = Array.isArray(content) ? content : [{ type: 'text', text: content }];
      for (const block of blocks.filter(({ type }) => type === 'thinking')) {
        if (block.signature !== sign()) {
          return json({ type: 'error', error: { type: 'invalid_request_error', message: `messages.${index}.content.0: The block is bound to a different conversation.` } }, 400);
        }
        last = block.signature;
        kept[kept.length - 1]++;
      }
      before.push([role, blocks.filter(({ type }) => type !== 'thinking')]);
    }
    const { text, call } = replies[kept.length - 1] ?? { text: 'too many requests' };
    const usage = { input_tokens: 1, output_tokens: 1 };
    const said = call ? { type: 'tool_use', id: `t${kept.length}`, name: 'add', input: {} } : { type: 'text', text };
    const stop_reason = call ? 'tool_use' : 'end_turn';
    if (!stream) return json({ type: 'message', id: 'm', model: 'claude', role: 'assistant', content: [{ type: 'thinking', thinking: '', signature: sign() }, said], stop_reason, usage });
    const events = [
      { type: 'message_start', message: { id: 'm', model: 'claude', role: 'assistant', content: [], usage } },
      { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '', signature: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: sign() } },
      { type: 'content_block_stop', index: 0 },
      { type: 'content_block_start', index: 1, content_block: call ? said : { type: 'text', text: '' } },
      ...(call ? [] : [{ type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text } }]),
      { type: 'content_block_stop', index: 1 },
      { type: 'message_delta', delta: { stop_reason }, usage },
      { type: 'message_stop' },
    ];
    return new Response(events.map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream' } });
  };
  return { fetch: fetch as typeof globalThis.fetch, kept };
}

const tool = (name: string) => ({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {} } } });
const schema = { type: 'object', properties: { x: { type: 'number' } }, required: ['x'], additionalProperties: false };

describe.each(['AnthropicProvider', 'AI SDK object'])('%s', (way) => {
  describe.each([false, true])('stream: %s', (stream) => {
    const make = (fetch: typeof globalThis.fetch, more: object = {}, model = 'claude-opus-5-6') => new Agent({
      instructions: 'Be kind.', verbose: false, stream, tools: [tool('add')], toolFunctions: { add: () => 'x'.repeat(5000) },
      ...(way === 'AI SDK object' ? { llm: createAnthropic({ apiKey: 'k', fetch })(model) } : { llm: `anthropic/${model}`, apiKey: 'k', fetch }),
      ...more,
    } as any);

    it('keeps the thinking while nothing before it changes, also in the next chat', async () => {
      const { fetch, kept } = claude([CALL, CALL, { text: 'one' }, CALL, { text: 'two' }]);
      const agent = make(fetch);
      await agent.chat('q');
      expect(await agent.chat('again')).toBe('two');
      expect(kept).toEqual([0, 1, 2, 2, 3]);
    });

    it('works with a tool that is forced in the first round', async () => {
      const { fetch, kept } = claude([CALL, CALL, { text: 'done' }]);
      expect(await make(fetch).start('q', { toolChoice: 'required' })).toBe('done');
      expect(kept).toEqual([0, 0, 1]);
    });

    it('works with a structured answer after tools', async () => {
      const { fetch } = claude([CALL, { text: 'done' }, { text: '{"x":1}' }]);
      expect(await make(fetch).start('q', { output: schema })).toEqual({ x: 1 });
    });

    it('works with knowledge that differs for each prompt', async () => {
      const { fetch, kept } = claude([CALL, { text: 'one' }, CALL, { text: 'two' }]);
      let fact = 0;
      const agent = make(fetch, { knowledge: { search: async () => [{ content: `fact ${++fact}`, score: 1 }] } });
      await agent.chat('q');
      expect(await agent.chat('again')).toBe('two');
      expect(kept).toEqual([0, 1, 0, 1]);
    });

    it('works with other tools in the next chat', async () => {
      const { fetch } = claude([CALL, { text: 'one' }, CALL, { text: 'two' }]);
      const agent = make(fetch);
      await agent.chat('q');
      expect(await agent.start('again', { tools: [tool('add'), tool('other')] as any })).toBe('two');
    });

    it('works with a conversation that is shortened between rounds', async () => {
      const { fetch } = claude([CALL, CALL, CALL, CALL, { text: 'done' }]);
      expect(await make(fetch, { context: { maxTokens: 4500 } }).chat('q')).toBe('done');
    });
  });
});
