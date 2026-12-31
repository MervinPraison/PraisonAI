/**
 * DeepResearchAgent against a local server that speaks the documented
 * protocols: OpenAI's Responses API and Google's Interactions API, both in the
 * background, and plain chat completions for the SDK's own search loop.
 */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { DeepResearchAgent } from '../../../src/agent/research';

let server: ModelServer;
const saved = { ...process.env };
beforeEach(async () => {
  for (const name of ['OPENAI_BASE_URL', 'PRAISONAI_BACKEND', 'GEMINI_API_KEY', 'GOOGLE_API_KEY']) delete process.env[name];
  server = await startModelServer([]);
});
afterEach(async () => {
  process.env = { ...saved };
  await server.close();
});

const REPORT = 'Heat pumps work at -20 °C [1].';
const OPENAI_DONE = {
  id: 'resp_1', status: 'completed', output: [
    { type: 'reasoning', summary: [{ type: 'summary_text', text: 'Look for field trials.' }] },
    { type: 'web_search_call', status: 'completed', action: { type: 'search', queries: ['heat pump cold', 'cop -20'], sources: [{ type: 'url', url: 'https://a.example/1' }] } },
    { type: 'web_search_call', status: 'completed', action: { type: 'open_page', url: 'https://a.example/1' } },
    { type: 'code_interpreter_call', status: 'completed', code: 'print(2)', outputs: [{ type: 'logs', logs: '2\n' }] },
    { type: 'mcp_call', server_label: 'docs', name: 'find', arguments: '{"q":"cop"}', output: 'ok', error: null },
    { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'I will start now.', annotations: [] }] },
    { type: 'message', role: 'assistant', content: [{
      type: 'output_text', text: REPORT,
      annotations: [{ type: 'url_citation', start_index: 26, end_index: 29, url: 'https://a.example/1', title: 'Field trial' }],
    }] },
  ],
};

describe('OpenAI', () => {
  const agentWith = (more = {}) => new DeepResearchAgent({ apiKey: 'k', baseUrl: server.url, pollInterval: 0.005, ...more });

  it('starts the research in the background, waits for it and reports what was done', async () => {
    server.setScript([
      { body: { id: 'resp_1', status: 'queued', output: [] } },
      { body: { id: 'resp_1', status: 'in_progress', output: [] } },
      { body: OPENAI_DONE },
    ]);
    const agent = agentWith({ instructions: 'Be brief.', maxIterations: 8, codeInterpreter: true, mcpServers: [{ label: 'docs', url: 'https://mcp.example' }] });
    const result = await agent.research('Heat pumps in the cold?');

    expect(server.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['POST /v1/responses', 'GET /v1/responses/resp_1', 'GET /v1/responses/resp_1']);
    expect(server.requests[0].headers.authorization).toBe('Bearer k');
    expect(server.requests[0].body).toEqual({
      model: 'gpt-6-luna', instructions: 'Be brief.', input: 'Heat pumps in the cold?', background: true, max_tool_calls: 8,
      reasoning: { summary: 'auto' }, include: ['web_search_call.action.sources'],
      tools: [
        { type: 'web_search' },
        { type: 'code_interpreter', container: { type: 'auto', file_ids: [] } },
        { type: 'mcp', server_label: 'docs', server_url: 'https://mcp.example', require_approval: 'never' },
      ],
    });
    expect(result).toMatchObject({
      answer: REPORT, report: REPORT, provider: 'openai', interactionId: 'resp_1', model: 'gpt-6-luna', confidence: 0.6,
      citations: [{ title: 'Field trial', url: 'https://a.example/1', startIndex: 26, endIndex: 29 }],
      webSearches: [{ query: 'heat pump cold; cop -20', count: 1 }],
      codeExecutions: [{ code: 'print(2)', output: '2\n', success: true }],
      mcpCalls: [{ server: 'docs', tool: 'find', arguments: { q: 'cop' }, result: 'ok' }],
    });
    expect(result.reasoning[0].thought).toBe('Look for field trials.');
    expect(result.answer.slice(result.citations[0].startIndex, result.citations[0].endIndex)).toBe('[1]');
    expect(result.rawResponse.id).toBe('resp_1');
    expect(JSON.stringify(agent)).not.toContain('"k"');
  });

  it.each(['gpt-6-luna', 'gemini/deep-research-preview-04-2026'])('starts paid work once, also when the answer got lost: %s', async (model) => {
    server.setScript([{ reset: true }, { body: OPENAI_DONE }]);
    await expect(agentWith({ model, baseUrl: model.startsWith('gem') ? server.geminiUrl : server.url }).research('q')).rejects.toThrow(/may have begun/);
    expect(server.requests).toHaveLength(1);
  });

  it('asks again without summaries when the model or the account does not have them', async () => {
    server.setScript([
      { status: 400, error: { message: "Unsupported parameter: 'reasoning.summary'" } },
      { body: OPENAI_DONE },
    ]);
    expect((await agentWith().research('q')).answer).toBe(REPORT);
    expect(server.requests[1].body).not.toHaveProperty('reasoning');
  });

  it('continues an earlier research', async () => {
    server.setScript([{ body: OPENAI_DONE }]);
    await agentWith().followUp('And at -30?', 'resp_0');
    expect(server.requests[0].body).toMatchObject({ input: 'And at -30?', previous_response_id: 'resp_0' });
  });

  it('says why the research failed', async () => {
    server.setScript([{ body: { id: 'resp_1', status: 'failed', error: { message: 'Too many tools' }, output: [] } }]);
    await expect(agentWith().research('q')).rejects.toThrow("OpenAI deep research ended as 'failed': Too many tools");
  });

  it('cancels work that takes too long', async () => {
    server.setScript(() => ({ body: { id: 'resp_1', status: 'in_progress' } }));
    await expect(agentWith({ maxWaitTime: 0.03 }).research('q')).rejects.toThrow('not finished after 0.03 s');
    expect(server.requests.at(-1)!.path).toBe('/v1/responses/resp_1/cancel');
  });
});

describe('Gemini', () => {
  it('runs the research agent and reads its steps', async () => {
    server.setScript([
      { body: { id: 'int_1', status: 'in_progress' } },
      { body: { id: 'int_1', status: 'completed', steps: [
        { type: 'thought', summary: [{ type: 'text', text: 'Plan the search.' }] },
        { type: 'google_search_call', id: 's', arguments: { queries: ['cop -20'] } },
        { type: 'code_execution_call', id: 'c', arguments: { code: '1/0', language: 'python' } },
        { type: 'code_execution_result', call_id: 'c', result: 'ZeroDivisionError', is_error: true },
        // 27 and 30 are bytes: ° takes two of them.
        { type: 'model_output', content: [{ type: 'text', text: REPORT, annotations: [{ type: 'url_citation', url: 'https://b.example', title: 'B', start_index: 27, end_index: 30 }] }] },
      ] } },
    ]);
    process.env.GEMINI_API_KEY = 'g';
    const agent = new DeepResearchAgent({ model: 'deep-research-pro', baseUrl: server.geminiUrl, pollInterval: 0.005 });
    const result = await agent.research('q', { instructions: 'Short.' });

    expect(server.requests.map((r) => `${r.method} ${r.path}`)).toEqual(['POST /v1beta/interactions', 'GET /v1beta/interactions/int_1']);
    expect(server.requests[0].headers['x-goog-api-key']).toBe('g');
    expect(server.requests[0].body).toEqual({
      agent: 'deep-research-preview-04-2026', agent_config: { type: 'deep-research', thinking_summaries: 'auto' },
      input: 'Short.\n\nq', background: true, store: true,
    });
    expect(result).toMatchObject({
      answer: REPORT, provider: 'gemini', interactionId: 'int_1',
      citations: [{ url: 'https://b.example', startIndex: 26, endIndex: 29 }],
      webSearches: [{ query: 'cop -20' }],
      codeExecutions: [{ code: '1/0', error: 'ZeroDivisionError', success: false }],
    });
  });

  it('needs a key and says which', async () => {
    await expect(new DeepResearchAgent({ model: 'gemini/deep-research-preview-04-2026' }).research('q'))
      .rejects.toThrow('GEMINI_API_KEY or GOOGLE_API_KEY');
  });
});

describe('own search loop', () => {
  const chat = (...replies: string[]): ScriptedReply[] => replies.map((text) => ({ text }));
  const useServer = () => { process.env.OPENAI_BASE_URL = server.url; process.env.OPENAI_API_KEY = 'k'; };

  it('searches until the model has enough and gives it the sources', async () => {
    useServer();
    server.setScript(chat('1. cop -20\n2. broken', 'cop -20\nfield trials', 'DONE', 'Answer [1]'));
    const asked: string[] = [];
    const agent = new DeepResearchAgent({
      searchTool: async (query) => {
        asked.push(query);
        if (query === 'broken') throw new Error('no network');
        return [{ title: query, url: 'https://same.example' }];
      },
    });
    const result = await agent.research('q');
    expect(asked).toEqual(['cop -20', 'broken', 'field trials']);
    expect(result).toMatchObject({ answer: 'Answer [1]', provider: 'litellm', iterations: 2, citations: [{ url: 'https://same.example' }] });
    expect(result.citations).toHaveLength(1);
    expect(result.reasoning.map((step) => step.result)).toContain('Search failed: no network');
    expect(JSON.stringify(server.requests.at(-1)!.messages)).toContain('[1] cop -20 (https://same.example)');
  });

  it('stops after maxIterations', async () => {
    useServer();
    server.setScript((request, i) => ({ text: `query ${i}` }));
    const result = await new DeepResearchAgent({ maxIterations: 2, searchTool: async () => [] }).research('q');
    expect(result.iterations).toBe(2);
    expect(server.requests).toHaveLength(3);
  });

  it('says so when nothing can be looked up', async () => {
    useServer();
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    server.setScript(chat('From memory'));
    const result = await new DeepResearchAgent().research('q');
    expect(result.reasoning.map((step) => step.action)).toContain('no_search');
    expect(warn.mock.calls.join()).toContain('answers from memory');
    warn.mockRestore();
  });

  it('answers with a model that has no hosted web search, as before', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const refused: ScriptedReply = { status: 400, error: { message: "Hosted tool 'web_search' is not supported with gpt-4.1-nano" } };
    const config = { llm: 'gpt-4.1-nano', apiKey: 'k', baseUrl: server.url };
    server.setScript([refused, ...chat('From memory')]);
    expect((await new DeepResearchAgent(config).research('q')).answer).toBe('From memory');
    expect(warn.mock.calls.join()).toContain('web_search');
    server.setScript([refused]);
    await expect(new DeepResearchAgent({ ...config, provider: 'openai' }).research('q')).rejects.toThrow('web_search');
    warn.mockRestore();
  });

  it('clarifies and rewrites a query', async () => {
    useServer();
    server.setScript(chat('- Which climate?', 'I want to know ...'));
    const agent = new DeepResearchAgent();
    expect(await agent.clarify('heat pumps')).toBe('- Which climate?');
    expect(await agent.rewriteQuery('heat pumps')).toBe('I want to know ...');
    expect(server.requests[0].messages[0].content).toContain('clarifying questions');
  });
});
