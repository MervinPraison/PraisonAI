/**
 * Tools on top of a vendor's package. Firecrawl's own package runs against a local
 * server. The others are for ES modules only, which jest cannot load, so functions
 * of the same shape as theirs stand in.
 */
import { startModelServer } from '../../helpers/http-model-server';
import { alarm, until } from '../../helpers/wait';
import { startService, type ServiceRequest } from '../../helpers/reroute-fetch';
import { registerBuiltinTools, tools } from '../../../src/tools/tools';
import { validateToolInstall } from '../../../src/tools/registry';
import { resetParityNotices, unhonouredOptions } from '../../../src/utils/parity-notice';
import { runCli } from '../../helpers/run-cli';

const calls: Array<[string, any]> = [];
const superagent: Record<string, any> = {};
jest.mock('@superagent-ai/ai-sdk', () => superagent, { virtual: true });
/** Which sections of a company report Valyu answers. As the package does, the others are left out without a word. */
let answered: Record<string, string>;
jest.mock('@valyu/ai-sdk', () => ({
  companyResearch: () => ({
    execute: async (input: any) => {
      calls.push(['company', input]);
      const parts = input.sections.filter((id: string) => answered[id]).map((id: string) => `## ${answered[id]}\n\ntext\n\n`);
      return { company: input.company, report: `# Company Research Report: ${input.company}\n\n${parts.join('')}`, sections: input.sections, sources: [] };
    },
  }),
}), { virtual: true });
jest.mock('bedrock-agentcore/code-interpreter', () => ({
  CodeInterpreter: class {
    async startSession(options: any) { calls.push(['start', options]); }
    async executeCode(params: any) { calls.push(['code', params]); return params.code === 'bad' ? 'Error: no access' : '42\n'; }
    async stopSession() { calls.push(['stop', null]); }
  },
}), { virtual: true });
let opened = 0;
jest.mock('bedrock-agentcore/browser/playwright', () => ({
  PlaywrightBrowser: class {
    id = ++opened;
    async navigate({ url }: any) {
      if (process.env.NO_LOGIN) throw new Error('No credentials');
      if (url === 'no-playwright') throw new Error("Cannot find package 'playwright' imported from /x/client.js");
      calls.push([`navigate ${this.id}`, url]);
    }
    async click(params: any) { calls.push([`click ${this.id}`, params]); }
    async fill(params: any) { if (params.value === 'bad') throw new Error('No such field'); calls.push([`fill ${this.id}`, params]); }
    async stopSession() { calls.push([`close ${this.id}`, null]); }
  },
}), { virtual: true });

const ENV = { FIRECRAWL_API_KEY: 'fk', CRW_API_KEY: 'ck', SUPERAGENT_API_KEY: 'sk', VALYU_API_KEY: 'vk', OPENAI_API_KEY: 'ok' };
const saved = { ...process.env };
beforeEach(() => {
  calls.length = opened = 0;
  answered = { news: 'Recent News & Developments', summary: 'Business Overview' };
  for (const name of ['OPENAI_MODEL_NAME', 'PRAISONAI_MODEL']) delete process.env[name];
  Object.assign(process.env, ENV);
});
afterEach(() => { process.env = { ...saved }; });

describe.each([
  ['Firecrawl', 'FIRECRAWL_API_URL', 'fk', tools.firecrawl, tools.firecrawlCrawl],
  ['fastCRW', 'CRW_API_URL', 'ck', tools.crw, tools.crwCrawl],
] as const)('%s', (_name, address, key, scrape, crawl) => {
  const page = { markdown: '# Hello', links: ['https://a.example/b'], metadata: { title: 'Hello', sourceURL: 'https://a.example/' } };
  let service: Awaited<ReturnType<typeof startService>>;
  const serve = async (answer: (request: ServiceRequest) => object) => {
    service = await startService((request) => ({ body: answer(request) }));
    process.env[address] = service.url;
  };
  afterEach(() => service.close());

  it('reads a page', async () => {
    await serve(() => ({ success: true, data: page }));
    expect(await scrape({ onlyMainContent: true }).execute({ url: 'https://a.example/' }))
      .toMatchObject({ content: '# Hello', markdown: '# Hello', links: page.links, metadata: { title: 'Hello' } });
    expect(service.requests[0]).toMatchObject({ method: 'POST', headers: { authorization: `Bearer ${key}` } });
    expect(JSON.parse(service.requests[0].body)).toMatchObject({ url: 'https://a.example/', onlyMainContent: true });
  });

  it('returns every format that was asked for, and takes the key as an option', async () => {
    delete process.env.FIRECRAWL_API_KEY;
    delete process.env.CRW_API_KEY;
    await serve(() => ({ success: true, data: { rawHtml: '<html>', screenshot: 'https://a.example/x.png' } }));
    expect(await scrape({ apiKey: 'own', formats: ['rawHtml', 'screenshot'] }).execute({ url: 'https://a.example/' }))
      .toMatchObject({ rawHtml: '<html>', screenshot: 'https://a.example/x.png' });
    expect(service.requests[0].headers.authorization).toBe('Bearer own');
    expect(service.requests[0].body).not.toContain('own');
  });

  it('names the address of each page of a crawl', async () => {
    await serve(({ method }) => (method === 'POST'
      ? { success: true, id: 'job', url: 'x' }
      : { success: true, status: 'completed', total: 1, completed: 1, data: [page] }));
    expect(await crawl({ limit: 1, maxDepth: 2, allowBackwardLinks: true, apiKey: 'own' }).execute({ url: 'https://a.example/' }))
      .toEqual({ pages: [{ url: 'https://a.example/', content: '# Hello', markdown: '# Hello' }] });
    expect(JSON.parse(service.requests[0].body)).toMatchObject({ limit: 1, maxDiscoveryDepth: 2, crawlEntireDomain: true });
    expect(service.requests[0].headers.authorization).toBe('Bearer own');
  });
});

it('fastCRW without a key names a docs page that exists', async () => {
  delete process.env.CRW_API_KEY;
  await expect(tools.crw().execute({ url: 'x' })).rejects.toThrow('https://docs.praison.ai/js/tools/firecrawl');
});

describe('Superagent', () => {
  it('guard gives the verdict of each version of the package in one form, and never without one', async () => {
    const guard = tools.guard();
    delete superagent.guard;
    await expect(guard.execute({ text: 'x' })).rejects.toThrow(/has no "guard" function/);
    let answer: unknown;
    superagent.guard = () => ({ execute: async (input: any) => { calls.push(['guard', input]); return answer; } });
    const block = { classification: 'block', violation_types: ['prompt_injection'], cwe_codes: [] };
    const blocked = { safe: false, threats: ['prompt_injection'], decision: { status: 'block', violationTypes: ['prompt_injection'] } };
    const first = (content: object) => ({ choices: [{ message: { role: 'assistant', content } }] }); // 0.0.1 and 0.0.2
    for (const [given, expected] of [
      [block, { ...blocked, classification: 'block' }],
      [first(block), blocked],
      [{ classification: 'pass', violation_types: [] }, { safe: true, threats: [], decision: { status: 'allow' } }],
      [first({ classification: 'allow', violation_types: [] }), { safe: true }],
    ] as const) {
      answer = given;
      expect(await guard.execute({ text: 'x' })).toMatchObject(expected);
    }
    for (answer of [undefined, {}, first({}), { classification: 'unsure' }]) {
      await expect(guard.execute({ text: 'x' })).rejects.toThrow('without a verdict');
    }
    expect(calls[0]).toEqual(['guard', { text: 'x' }]);
    // The package would open the address and check what it finds there.
    answer = block;
    await guard.execute({ text: 'https://a.example/ is where I live' });
    expect(calls[calls.length - 1][1].text).toBe(' https://a.example/ is where I live');
  });

  it('guard and verify say that strictMode has no effect', () => {
    resetParityNotices();
    tools.guard({ strictMode: false });
    expect(unhonouredOptions()).toEqual([]);
    tools.guard({ strictMode: true });
    tools.verify({ strictMode: true });
    expect(unhonouredOptions()).toEqual(['tools.guard().strictMode', 'tools.verify().strictMode']);
  });

  it('redact gives the package a model and returns the text', async () => {
    superagent.redact = (config: any) => ({
      execute: async (input: any) => { calls.push(['redact', { config, input }]); return { redacted: 'Write to <EMAIL_REDACTED>', findings: ['Email address redacted'] }; },
    });
    expect(await tools.redact({ entities: ['email'] }).execute({ text: 'Write to a@b.c' }))
      .toEqual({ redactedText: 'Write to <EMAIL_REDACTED>', entities: [{ type: 'Email address redacted' }] });
    expect(calls[0][1]).toEqual({ config: { entities: ['email'], model: expect.stringMatching(/^openai\/gpt-/) }, input: { text: 'Write to a@b.c' } });
    process.env.PRAISONAI_MODEL = 'gemini/gemini-x';
    await tools.redact().execute({ text: 'x' });
    await tools.redact({ model: 'groq/m' }).execute({ text: 'x' });
    expect(calls.slice(1).map(([, { config }]) => config.model)).toEqual(['google/gemini-x', 'groq/m']);
    // The package knows only OpenAI's own address, so the text and the key would leave this server.
    delete process.env.PRAISONAI_MODEL;
    process.env.OPENAI_BASE_URL = 'http://127.0.0.1:11434/v1';
    await expect(tools.redact().execute({ text: 'x' })).rejects.toThrow(/cannot use the server of OPENAI_BASE_URL/);
    expect(calls).toHaveLength(3);
    await tools.redact({ model: 'openai/m' }).execute({ text: 'x' });
    process.env.OPENAI_BASE_URL = 'https://api.openai.com/v1';
    await tools.redact().execute({ text: 'x' });
    expect(calls).toHaveLength(5);
  });

  it('verify says so when the package has no such function, and works when it has', async () => {
    const input = { claim: 'Water is wet', sources: ['It is wet.'] };
    await expect(tools.verify().execute(input)).rejects.toThrow(/@superagent-ai\/ai-sdk has no "verify" function/);
    superagent.verify = () => ({
      execute: async (given: any) => {
        calls.push(['verify', given]);
        return { choices: [{ message: { content: { claims: [{ verdict: true, evidence: 'wet' }] } } }] };
      },
    });
    expect(await tools.verify().execute(input)).toEqual({ verified: true, confidence: 1, evidence: ['wet'] });
    expect(calls[0][1]).toEqual({ text: 'Water is wet', sources: [{ name: 'Source 1', content: 'It is wet.' }] });
  });
});

it('valyuCompanyResearch asks about the company it is given', async () => {
  const research = tools.valyuCompanyResearch();
  expect(research.parameters.required).toEqual(['company']);
  expect(await research.execute({ company: 'Apple', sections: ['news'] })).toMatchObject({ sections: ['news'], missing: [] });
  await research.execute({ query: 'Tesla' });
  await expect(research.execute({})).rejects.toThrow(/name of a company/);
  expect(calls).toEqual([
    ['company', { company: 'Apple', sections: ['news'] }],
    ['company', { company: 'Tesla', sections: expect.arrayContaining(['summary', 'insiders']) }],
  ]);
});

it('valyuCompanyResearch names the sections without an answer, and fails when there is none', async () => {
  const research = tools.valyuCompanyResearch();
  expect(await research.execute({ company: 'Apple', sections: ['news', 'filings'] })).toMatchObject({ sections: ['news'], missing: ['filings'] });
  answered = {};
  await expect(research.execute({ company: 'Apple', sections: ['news', 'filings'] })).rejects.toThrow(/no answer about Apple for news, filings/);
});

describe('Bedrock AgentCore', () => {
  it('runs code in a session of its own, and ends it', async () => {
    expect(await tools.bedrockCodeInterpreter({ language: 'javascript', timeout: 60_000 }).execute({ code: '42' })).toEqual({ output: '42\n', success: true });
    expect(calls).toEqual([['start', { timeout: 60 }], ['code', { code: '42', language: 'javascript' }], ['stop', null]]);
    expect(await tools.bedrockCodeInterpreter().execute({ code: 'bad' })).toEqual({ output: '', success: false, error: 'no access' });
    expect(calls[calls.length - 1][0]).toBe('stop');
  });

  it('clicks and fills on the page that navigate opened, one browser for each conversation', async () => {
    const [ann, bob] = [{ agentName: 'a', sessionId: 'ann' }, { agentName: 'a', sessionId: 'bob' }] as any[];
    const config = { timeout: 100 };
    const time = alarm(config.timeout);
    const click = tools.bedrockBrowserClick(config);
    expect(await click.execute({ selector: '#x' }, ann)).toMatchObject({ success: false, error: expect.stringContaining('bedrockBrowserNavigate') });
    await tools.bedrockBrowserNavigate(config).execute({ url: 'https://a.example' }, ann);
    await tools.bedrockBrowserNavigate(config).execute({ url: 'https://b.example' }, bob);
    expect(await click.execute({ selector: '#x' }, ann)).toEqual({ success: true });
    expect(await tools.bedrockBrowserFill(config).execute({ selector: '#f', value: 'v' }, bob)).toEqual({ success: true });
    expect(await tools.bedrockBrowserFill(config).execute({ selector: '#f', value: 'bad' }, bob)).toEqual({ success: false, error: 'No such field' });
    expect(calls.map(([name]) => name)).toEqual(['navigate 1', 'navigate 2', 'click 1', 'fill 2']);
    await time.ring();
    time.restore();
    await until(() => calls.length > 5);
    expect(calls.slice(4).map(([name]) => name).sort()).toEqual(['close 1', 'close 2']);
  });

  it('close() closes the browsers that the tool opened, and no others', async () => {
    const [own, other] = [tools.bedrockBrowserNavigate(), tools.bedrockBrowserNavigate()];
    await own.execute({ url: 'https://a.example' }, { agentName: 'own' } as any);
    await other.execute({ url: 'https://b.example' }, { agentName: 'other' } as any);
    await own.close!();
    expect(calls.map(([name]) => name)).toEqual(['navigate 1', 'navigate 2', 'close 1']);
    await other.close!();
    expect(calls[3][0]).toBe('close 2');
  });

  it.each([['run', 'Open it'], ['chat', 'Open it'], ['agent', 'chat', 'Open it']])('the command `%s` closes the browser before it ends', async (...command) => {
    const model = await startModelServer([{ tools: [{ name: 'bedrockBrowserNavigate', args: { url: 'https://a.example' } }] }, { text: 'Opened.' }]);
    process.env.OPENAI_BASE_URL = model.url;
    try {
      expect(await runCli(...command, '--tools', 'bedrock-browser-navigate', '--json')).toMatchObject({ code: 0 });
      expect(calls.map(([name]) => name)).toEqual(['navigate 1', 'close 1']);
    } finally {
      await model.close();
    }
  });

  it('`tools test --live` closes the browser too', async () => {
    expect((await runCli('tools', 'test', 'bedrock-browser-navigate', '--live', '--json')).json.data).toMatchObject({ status: 'success' });
    expect(calls.map(([name]) => name)).toEqual(['navigate 1', 'close 1']);
    // The tool gives its error as an answer, which is no success.
    process.env.NO_LOGIN = '1';
    expect(await runCli('tools', 'test', 'bedrock-browser-navigate', '--live', '--json')).toMatchObject({ code: 1, json: { error: { message: expect.stringContaining('No credentials') } } });
  });

  it('says that the browser needs playwright', async () => {
    await expect(tools.bedrockBrowserNavigate().execute({ url: 'no-playwright' })).rejects.toThrow(/npm install playwright/);
    expect(calls).toEqual([['close 1', null]]);
  });
});

it('a tool that needs no package is ready without it', async () => {
  registerBuiltinTools();
  expect(await validateToolInstall('parallel')).toMatchObject({ valid: true, installed: true });
  expect(await validateToolInstall('superagent-guard')).toMatchObject({ installed: true });
  expect(await validateToolInstall('exa')).toMatchObject({ valid: false, installed: false });
});
