/** Options people set on an agent must arrive at the model. */
import { contractCase, outcome } from './support';

const bothModes = [true, false];

contractCase('maxTokens reaches the model', async ({ serve, agent }) => {
  for (const stream of bothModes) {
    const server = await serve(() => ({ text: 'ok' }));
    const result = await outcome(agent(server, { stream, llm: { model: 'gpt-4o-mini', maxTokens: 50 } }).chat('hi'));
    expect({ stream, status: result.status, value: result.value }).toEqual({ stream, status: 'resolved', value: 'ok' });
    const { max_tokens, max_completion_tokens } = server.requests[0].body;
    expect(max_tokens ?? max_completion_tokens).toBe(50);
  }
});

contractCase('reasoningEffort reaches the model', async ({ serve, agent }) => {
  for (const stream of bothModes) {
    const server = await serve(() => ({ text: 'ok' }));
    const result = await outcome(agent(server, { stream, llm: 'gpt-5-mini', reasoningEffort: 'high' }).chat('hi'));
    expect({ stream, status: result.status, value: result.value }).toEqual({ stream, status: 'resolved', value: 'ok' });
    expect(server.requests[0].body.reasoning_effort).toBe('high');
  }
});

contractCase('A seed given for one call reaches the model', async ({ serve, agent }) => {
  for (const stream of bothModes) {
    const server = await serve(() => ({ text: 'ok' }));
    const result = await outcome(agent(server, { stream }).chat('hi', undefined, undefined, { seed: 7 }));
    expect({ stream, status: result.status, value: result.value }).toEqual({ stream, status: 'resolved', value: 'ok' });
    expect(server.requests[0].body.seed).toBe(7);
  }
});

contractCase('toolConfig.parallel reaches the model', async ({ serve, agent }) => {
  for (const stream of bothModes) {
    const server = await serve(() => ({ text: 'ok' }));
    const tools = [function look(q: string) { return q; }];
    const result = await outcome(agent(server, { stream, tools, toolConfig: { parallel: true } }).chat('hi'));
    expect({ stream, status: result.status, value: result.value }).toEqual({ stream, status: 'resolved', value: 'ok' });
    expect(server.requests[0].body.parallel_tool_calls).toBe(true);
  }
});

contractCase('The same options reach another provider', async ({ serve, agent }) => {
  const llm = 'nvidia-nim/meta/llama-3';
  for (const stream of bothModes) {
    const server = await serve(() => ({ text: 'ok' }));
    const config = { stream, llm: { model: llm, maxTokens: 50 }, reasoningEffort: 'high' };
    const result = await outcome(agent(server, config).chat('hi', undefined, undefined, { seed: 3 }));
    expect({ stream, status: result.status, value: result.value }).toEqual({ stream, status: 'resolved', value: 'ok' });
    expect(server.requests[0].body).toMatchObject({ max_tokens: 50, seed: 3, reasoning_effort: 'high' });
  }
});
