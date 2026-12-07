import { describe, it, expect, jest } from '@jest/globals';
import { OpenAIProvider } from '../../../src/llm/providers/openai';
import type { StreamChunk } from '../../../src/llm/providers/types';

jest.unmock('openai');

async function streamToolCalls(chunks: unknown[]): Promise<StreamChunk[]> {
  const body =
    chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('') +
    'data: [DONE]\n\n';
  const fetch = jest.fn<typeof globalThis.fetch>().mockResolvedValue(
    new Response(body, { headers: { 'Content-Type': 'text/event-stream' } }),
  );
  const provider = new OpenAIProvider('gpt-4o-mini', {
    apiKey: 'test-key',
    baseUrl: 'https://provider.example/v1',
    fetch,
  });
  const stream = await provider.streamText({
    messages: [{ role: 'user', content: 'run tools' }],
  });
  const output: StreamChunk[] = [];
  for await (const chunk of stream) output.push(chunk);
  return output;
}

describe('OpenAIProvider.streamText tool calls', () => {
  it('keeps one call when its first fragment has no index and a later fragment gains one', async () => {
    const chunks = [
      { id: 'call_1', function: { name: 'get_weather', arguments: '{"city":' } },
      { index: 0, function: { arguments: '"Madrid"' } },
      { index: null, id: 'call_1', function: { arguments: '}' } },
    ].map(toolCall => ({ choices: [{ delta: { tool_calls: [toolCall] }, finish_reason: null }] }));
    const output = await streamToolCalls([
      ...chunks,
      { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
    ]);

    expect(output[0].toolCalls).toEqual([{
      id: 'call_1',
      type: 'function',
      function: { name: 'get_weather', arguments: '{"city":"Madrid"}' },
    }]);
  });

  it('does not emit a second call when the same ID appears at another index', async () => {
    const chunks = [
      { index: 1, id: 'call_1', function: { name: 'get_weather', arguments: '{"city":' } },
      { index: 0, id: 'call_1', function: { arguments: '"Madrid"}' } },
    ].map(toolCall => ({ choices: [{ delta: { tool_calls: [toolCall] }, finish_reason: null }] }));
    const output = await streamToolCalls([
      ...chunks,
      { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
    ]);

    expect(output[0].toolCalls).toEqual([{
      id: 'call_1',
      type: 'function',
      function: { name: 'get_weather', arguments: '{"city":"Madrid"}' },
    }]);
  });

  it('accumulates streamed tool calls when deltas omit index', async () => {
    const output = await streamToolCalls([
      {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  id: 'call_1',
                  type: 'function',
                  function: { name: 'get_weather', arguments: '{"city":' },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  function: { arguments: '"Madrid"}' },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  id: 'call_2',
                  type: 'function',
                  function: { name: 'get_time', arguments: '{"tz":"UTC"}' },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [{ delta: {}, finish_reason: 'tool_calls' }],
      },
    ]);

    expect(output).toEqual([
      {
        finishReason: 'tool_calls',
        toolCalls: [
          {
            id: 'call_1',
            type: 'function',
            function: { name: 'get_weather', arguments: '{"city":"Madrid"}' },
          },
          {
            id: 'call_2',
            type: 'function',
            function: { name: 'get_time', arguments: '{"tz":"UTC"}' },
          },
        ],
      },
    ]);
  });

  it('keeps distinct tool calls when a server reuses index 0 with a new id', async () => {
    const output = await streamToolCalls([
      {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'call_a',
                  type: 'function',
                  function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'call_b',
                  type: 'function',
                  function: { name: 'get_time', arguments: '{"tz":' },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  function: { arguments: '"CET"}' },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [{ delta: {}, finish_reason: 'tool_calls' }],
      },
    ]);

    expect(output).toEqual([
      {
        finishReason: 'tool_calls',
        toolCalls: [
          {
            id: 'call_a',
            type: 'function',
            function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
          },
          {
            id: 'call_b',
            type: 'function',
            function: { name: 'get_time', arguments: '{"tz":"CET"}' },
          },
        ],
      },
    ]);
  });

  it('accumulates standard interleaved indexed tool-call fragments', async () => {
    const output = await streamToolCalls([
      {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 1,
                  id: 'call_1',
                  type: 'function',
                  function: { name: 'second', arguments: '{"b":' },
                },
                {
                  index: 0,
                  id: 'call_0',
                  type: 'function',
                  function: { name: 'first', arguments: '{"a":' },
                },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [
          {
            delta: {
              tool_calls: [
                { index: 0, function: { arguments: '1}' } },
                { index: 1, function: { arguments: '2}' } },
              ],
            },
            finish_reason: null,
          },
        ],
      },
      {
        choices: [{ delta: {}, finish_reason: 'tool_calls' }],
      },
    ]);

    expect(output).toEqual([
      {
        finishReason: 'tool_calls',
        toolCalls: [
          {
            id: 'call_0',
            type: 'function',
            function: { name: 'first', arguments: '{"a":1}' },
          },
          {
            id: 'call_1',
            type: 'function',
            function: { name: 'second', arguments: '{"b":2}' },
          },
        ],
      },
    ]);
  });
});
