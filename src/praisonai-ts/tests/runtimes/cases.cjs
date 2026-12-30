/**
 * What must work in a project that installed `praisonai` from npm. The same
 * cases run as ESM (esm.mjs) and as CommonJS (commonjs.cjs), on every Node
 * version the package supports. Copied into that project by
 * scripts/check-package.mjs, with only Node's own test runner.
 */
const assert = require('node:assert/strict');
const http = require('node:http');
const { after, before, test } = require('node:test');

/** `otherFormat` gives the package as the other module format has it. */
module.exports = (praisonai, testing, otherFormat) => {
  const { Agent, AgentTeam, tool, Logger, StructuredFormatter, getLogger } = praisonai;
  const { mockModel, toolCall, expectToolCalled, expectToolNotCalled, allowModelRequests, noModelRequests } = testing;

  /** An OpenAI-compatible model: calls the tool it is offered once, otherwise repeats the question. */
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (part) => { raw += part; });
    req.on('end', () => {
      const { model, messages, tools, stream } = JSON.parse(raw);
      if (model === 'no-such-model') {
        res.writeHead(404, { 'content-type': 'application/json' });
        return res.end(JSON.stringify({ error: { message: 'The model does not exist', type: 'invalid_request_error', code: 'model_not_found' } }));
      }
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

  test('a scripted answer that is no JSON fails as that of a real model does', async () => {
    const output = { type: 'object', properties: { a: { type: 'number' } }, required: ['a'], additionalProperties: false };
    for (const config of [{ llm: mockModel('Sorry, no.') }, {}]) {
      await assert.rejects(agent(config).run('q', { output }), { name: 'ModelAnswerError', code: 'INVALID_OUTPUT' });
    }
  });

  test('a blocked model request names the line that made it', async () => {
    allowModelRequests(false);
    try {
      for (const llm of ['gpt-4o-mini', 'anthropic/claude-x', 'google/gemini-x']) {
        for (const how of ['chat', 'start', 'run']) {
          async function refund() { await agent({ llm })[how]('hi'); }
          await assert.rejects(refund(), (error) => {
            assert.equal(error.name, 'ModelRequestBlocked');
            assert.match(error.callSite ?? 'no call site', /^async refund \(.*cases\.cjs:\d+:\d+\)$/, `${llm} ${how}`);
            return true;
          });
        }
      }
    } finally {
      allowModelRequests(true);
    }
  });

  test('model requests are blocked in both module formats at once', async () => {
    const other = new (await otherFormat()).Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL, verbose: false });
    await assert.rejects(noModelRequests(() => other.chat('hi')), { name: 'ModelRequestBlocked', callSite: /cases\.cjs/ });
    assert.equal(await other.chat('hi'), 'heard: hi');
  });

  /** What `work` prints on stderr, a text for each call. */
  const errorsOf = async (work) => {
    const { error } = console;
    const lines = [];
    console.error = (line) => { lines.push(line); };
    try {
      await work();
    } finally {
      console.error = error;
    }
    return lines;
  };

  test('a log line names the code that logged', async () => {
    Logger.setFormatter(new StructuredFormatter());
    try {
      function placeOrder() { return Logger.error('no stock'); }
      function payOrder() { return getLogger('shop').error('no money'); }
      const lines = (await errorsOf(async () => { await placeOrder(); await payOrder(); })).map((line) => JSON.parse(line));
      assert.deepEqual(lines.map((line) => [line.module, line.function]), [['cases', 'placeOrder'], ['cases', 'payOrder']]);
    } finally {
      Logger.setFormatter(null);
    }
    assert.equal(getLogger().name, 'praisonaiagents.cases');
    assert.equal(praisonai.getLogger().name, 'praisonaiagents.cases');
  });

  test('a failed model call prints one line, and its details at debug level', async () => {
    const fail = () => agent({ llm: 'no-such-model' }).run('hi', { returnOutcome: true });
    const lines = await errorsOf(fail);
    assert.equal(lines.length, 1);
    assert.match(lines[0], /^\[ERROR\] .*The model does not exist.*$/);
    const { log } = console;
    console.log = () => {};
    Logger.setLevel('debug');
    try {
      assert.match((await errorsOf(fail)).join('\n'), /"stack"/);
    } finally {
      Logger.setLevel('info');
      console.log = log;
    }
  });

  test('an agent hands over to a handoff that the other module format made', async () => {
    const other = await otherFormat();
    const settings = { instructions: 'Be brief.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL, verbose: false };
    const theirs = other.handoff({ agent: new other.Agent({ ...settings, name: 'Expert' }) });
    const own = praisonai.handoff({ agent: agent({ name: 'Expert' }) });
    for (const one of [agent({ handoffs: [theirs] }), new other.Agent({ ...settings, handoffs: [own] })]) {
      const said = [];
      one.onToolCall((name) => said.push(name));
      assert.match(await one.chat('hi'), /^heard: .*heard: /s);
      assert.deepEqual(said, ['transfer_to_expert']);
    }
  });

  test("'praisonai/core' and 'praisonai/mobile' have the errors that a run throws", async () => {
    for (const small of [await import('praisonai/core'), require('praisonai/core')]) {
      const whole = small === require('praisonai/core') ? require('praisonai') : await import('praisonai');
      for (const name of ['PraisonAIError', 'LLMError', 'ModelAnswerError', 'BudgetExceededError']) {
        assert.equal(typeof small[name], 'function', name);
        assert.equal(small[name], whole[name]);
      }
      const one = new small.Agent({ instructions: 'Be brief.', llm: 'no-such-model', apiKey: 'test', baseURL, verbose: false });
      await assert.rejects(one.chat('hi'), (error) => error instanceof small.LLMError && error instanceof small.PraisonAIError);
    }
    assert.equal(require('praisonai/mobile').LLMError, require('praisonai').LLMError);
  });

  test("'praisonai/index' is 'praisonai'", async () => {
    assert.equal((await import('praisonai/index')).Agent, (await import('praisonai')).Agent);
    assert.equal(require('praisonai/index').Agent, require('praisonai').Agent);
  });
};
