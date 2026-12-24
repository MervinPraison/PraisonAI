/**
 * What must work in a project that installed `praisonai` from npm. The same
 * cases run as ESM (esm.mjs) and as CommonJS (commonjs.cjs), on every Node
 * version the package supports. Copied into that project by
 * scripts/check-package.mjs, with only Node's own test runner.
 */
const assert = require('node:assert/strict');
const http = require('node:http');
const { after, before, test } = require('node:test');

module.exports = ({ Agent, AgentTeam, tool }, { mockModel, toolCall, expectToolCalled, expectToolNotCalled }) => {
  /** An OpenAI-compatible model: calls the tool it is offered once, otherwise repeats the question. */
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (part) => { raw += part; });
    req.on('end', () => {
      const { messages, tools, stream } = JSON.parse(raw);
      const last = messages[messages.length - 1];
      const call = tools && last.role !== 'tool'
        && [{ index: 0, id: 'c1', type: 'function', function: { name: tools[0].function.name, arguments: '{"city":"Paris"}' } }];
      const message = { role: 'assistant', content: call ? null : `heard: ${last.content}`, ...(call ? { tool_calls: call } : {}) };
      const finish_reason = call ? 'tool_calls' : 'stop';
      if (!stream) {
        res.writeHead(200, { 'content-type': 'application/json' });
        return res.end(JSON.stringify({ choices: [{ index: 0, message, finish_reason }] }));
      }
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta: message }] })}\n\n`);
      res.end(`data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason }] })}\n\ndata: [DONE]\n\n`);
    });
  });
  let baseURL;
  before(() => new Promise((ready) => server.listen(0, '127.0.0.1', () => {
    baseURL = `http://127.0.0.1:${server.address().port}/v1`;
    ready();
  })));
  after(() => new Promise((closed) => { server.close(closed); server.closeAllConnections(); }));

  const agent = (config) =>
    new Agent({ instructions: 'Be brief.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL, verbose: false, ...config });
  const weather = tool({
    name: 'weather',
    description: 'Weather for a city',
    parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    execute: async ({ city }) => `sunny in ${city}`,
  });

  test('an agent answers', async () => {
    assert.equal(await agent().chat('hi'), 'heard: hi');
  });

  test('an agent streams', async () => {
    let text = '';
    for await (const piece of agent().stream('hi')) text += piece;
    assert.equal(text, 'heard: hi');
  });

  test('an agent uses a tool', async () => {
    for (const stream of [true, false]) {
      assert.equal(await agent({ tools: [weather], stream }).chat('Paris?'), 'heard: sunny in Paris');
    }
  });

  test('a team passes its work on', async () => {
    const team = new AgentTeam({
      agents: [agent({ name: 'One' }), agent({ name: 'Two' })],
      tasks: ['first', 'second'],
      verbose: false,
    });
    const answers = await team.start();
    assert.equal(answers.length, 2);
    assert.match(answers[0], /first/);
    assert.match(answers[1], /second/);
    assert.match(answers[1], /heard: .*first/s);
  });

  test('praisonai/testing scripts a model and checks tool calls', async () => {
    const model = mockModel([toolCall('weather', { city: 'Oslo' }), 'Sunny.']);
    assert.equal(await agent({ llm: model, tools: [weather] }).chat('Oslo?'), 'Sunny.');
    assert.equal(expectToolCalled(model, 'weather', { city: 'Oslo' }).result, 'sunny in Oslo');
    assert.throws(() => expectToolCalled(model, 'weather', { city: 'Rome' }), /but not with/);
    assert.throws(() => expectToolNotCalled(model, 'weather'), /ran/);
    model.assertComplete();
  });
};
