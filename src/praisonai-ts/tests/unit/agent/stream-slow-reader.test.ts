/** A reader slower than the model: events wait in a queue and must keep their order. */
jest.unmock('openai');

import { Agent } from '../../../src/agent/simple';

const pause = () => new Promise((resolve) => setImmediate(resolve));

describe('streaming to a slow reader', () => {
  const words = Array.from({ length: 300 }, (_, i) => `w${i}`);
  const fetchWords = (async () => {
    const line = (delta: object, finish: string | null) =>
      `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
    const body = words.map((w) => line({ content: `${w} ` }, null)).join('') + line({}, 'stop') + 'data: [DONE]\n\n';
    return new Response(body, { headers: { 'content-type': 'text/event-stream' } });
  }) as typeof fetch;
  const agent = () => new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', fetch: fetchWords, verbose: false });

  it('delivers every token once, in order, and then the finish event', async () => {
    const seen: string[] = [];
    let finish: string | undefined;
    for await (const event of agent().streamEvents('hi')) {
      if (seen.length % 50 === 0) await pause();
      if (event.type === 'text') seen.push(event.delta.trim());
      else if (event.type === 'finish') finish = event.text;
    }
    expect(seen).toEqual(words);
    expect(finish?.trim()).toBe(words.join(' '));
  });

  it('stops at once when the reader leaves with events still waiting', async () => {
    const seen: string[] = [];
    for await (const token of agent().stream('hi')) {
      await pause();
      seen.push(token.trim());
      if (seen.length === 3) break;
    }
    expect(seen).toEqual(words.slice(0, 3));
  });
});
