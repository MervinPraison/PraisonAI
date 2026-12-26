/** A written-rule guardrail only passes on a clear "yes" from its judge. */
import * as http from 'http';
import type { AddressInfo } from 'net';
import { Agent } from '../../../src/agent';
import { Guardrail } from '../../../src/guardrails';
import { LLMGuardrail } from '../../../src/guardrails/llm-guardrail';
import { Logger } from '../../../src/utils/logger';

// The repo-wide openai mock would answer without a request being made.
jest.unmock('openai');

const judge = (answer: string | Error, extra: object = {}) => new LLMGuardrail({
  name: 'g', criteria: 'Be polite', ...extra,
  complete: async () => { if (answer instanceof Error) throw answer; return answer; },
});

describe('LLMGuardrail verdicts', () => {
  it('says what is missing when there is no rule to judge by', () => {
    expect(() => new LLMGuardrail({ name: 'mod', check: async () => true } as any)).toThrow(/"mod" needs `criteria`/);
  });

  it.each([
    ['{"passed": true, "score": 0.9, "reasoning": "fine"}'],
    ['```json\n{"passed": true, "score": 0.9}\n```'],
    ['{"passed": true}'],
    ['{"score": 0.8}'],
    ['PASS'],
    ['Passed.'],
    ['PASS: no issues found'],
    ['PASS - meets the rule'],
    ['**PASS** - meets the rule'],
    ['Pass: no issue was found'],
    ['score: 0.9\npassed: true\nreasoning: fine'],
    ['{"score": 1, "passed": true, "reasoning": "the word "please" is polite"}'],
    ['{"score": 1, "passed": true, "reasoning": "cut at the token lim'],
    ['<think>{hm}</think>{"passed": true, "score": 1}'],
  ])('passes on %j', async (answer) => {
    expect((await judge(answer).check('hi')).status).toBe('passed');
  });

  it.each([
    ['{"passed": false, "score": 0.9}'],
    ['{"passed": true, "score": 0.2}'],
    ['{"passed": "false"}'],
    ['{"reasoning": "looks good"}'],
    ['{"passed": true'],
    ['This is invalid and not acceptable.'],
    ['It does not meet the criteria, so it is not valid.'],
    ['PASS: false'],
    ['passed: false\nreasoning: rude'],
    ['- passed: false\n- score: 0.1'],
    ['**Passed:** No, it is rude'],
    ['score: 0.2\npassed: true'],
    ['{"passed": true, "score": "0.1"}'],
    ['{"passed": "no", "score": 0.9}'],
    ['{"passed": "partly", "score": 0.9}'],
    ['FAIL: rude'],
    [''],
  ])('fails on %j', async (answer) => {
    expect((await judge(answer).check('hi')).status).toBe('failed');
  });

  it('fails when the judge cannot be reached, and says why', async () => {
    const result = await judge(new Error('connection refused')).check('hi');
    expect(result).toMatchObject({ status: 'failed', score: 0, message: expect.stringContaining('connection refused') });
  });

  it("reports a warning instead with onError: 'warn', but keeps clear failures", async () => {
    expect((await judge(new Error('down'), { onError: 'warn' }).check('hi')).status).toBe('warning');
    expect((await judge('hmm', { onError: 'warn' }).check('hi')).status).toBe('warning');
    expect((await judge('{"passed": false}', { onError: 'warn' }).check('hi')).status).toBe('failed');
  });

  it('says that a policy name is only a written rule', () => {
    const warn = jest.spyOn(Logger, 'warn').mockResolvedValue(undefined);
    judge('PASS', { criteria: 'pii:redact' });
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('not a built-in policy'));
    warn.mockClear();
    judge('PASS', { criteria: 'Tone: be polite' });
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });
});

describe('over HTTP', () => {
  let server: http.Server;
  let baseURL: string;
  let requests: Array<{ key?: string; model: string }> = [];
  let judgeStatus = 200;

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let body = '';
      req.on('data', (c) => { body += c; });
      req.on('end', () => {
        requests.push({ key: req.headers.authorization, model: JSON.parse(body).model });
        const isJudge = body.includes('against this criteria');
        res.statusCode = isJudge ? judgeStatus : 200;
        res.setHeader('content-type', 'application/json');
        const content = isJudge ? '{"passed": true, "score": 1}' : 'the answer';
        res.end(JSON.stringify(res.statusCode === 200
          ? { id: 'x', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }] }
          : { error: { message: 'bad key' } }));
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    baseURL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  });
  afterAll(() => new Promise((resolve) => server.close(resolve)));
  beforeEach(() => { requests = []; judgeStatus = 200; });

  it("an agent's written rule is judged with the agent's own model, key and base URL", async () => {
    const agent = new Agent({
      instructions: 'x', llm: 'my-model', apiKey: 'agent-key', baseURL, stream: false, verbose: false, guardrails: 'Be polite',
    });
    expect(await agent.chat('hi')).toBe('the answer');
    expect(requests).toEqual([
      { key: 'Bearer agent-key', model: 'my-model' },
      { key: 'Bearer agent-key', model: 'my-model' },
    ]);
    judgeStatus = 401;
    await expect(agent.chat('hi')).rejects.toThrow(/could not be completed/);
  });

  it('a judge on a server of your own is asked for a chat completion, also with the ai package', async () => {
    const guard = new LLMGuardrail({ name: 'g', criteria: 'Be polite', llm: 'gpt-4o-mini', apiKey: 'k', baseURL });
    expect((await guard.check('hi')).status).toBe('passed');
  });

  it('an agent does not return an answer its judge could not check', async () => {
    judgeStatus = 401;
    const guard = new LLMGuardrail({ name: 'g', criteria: 'Be polite', llm: 'gpt-4o-mini', apiKey: 'k', baseURL });
    const agent = new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL, stream: false, verbose: false,
      guardrails: new Guardrail({ name: 'g', check: (content) => guard.run(content) }),
    });
    await expect(agent.chat('hi')).rejects.toThrow(/could not be completed/);
  });

  it('an LLMGuardrail given to an agent as it is asks its judge', async () => {
    let verdict = '{"passed": true}';
    const guard = new LLMGuardrail({ name: 'g', criteria: 'Be polite', complete: async () => verdict });
    const agent = new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL, stream: false, verbose: false, guardrails: guard,
    });
    expect(await agent.chat('hi')).toBe('the answer');
    verdict = '{"passed": false, "reasoning": "rude"}';
    await expect(agent.chat('hi')).rejects.toThrow(/rude/);
  });
});
