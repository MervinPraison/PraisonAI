/** `Agent({ knowledge })` with files, folders and web pages: what reaches the model over real HTTP. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as http from 'http';
import type { AddressInfo } from 'net';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';
import type { SimpleAgentConfig } from '../../../src/agent/simple';
import { createMemoryVectorStore } from '../../../src/integrations/vector';
import { Logger } from '../../../src/utils/logger';
import { removeFolder } from '../../helpers/remove-folder';

const handbook = path.join(__dirname, '../../fixtures/knowledge/handbook.docx');

describe('knowledge sources of an Agent', () => {
  let model: ModelServer;
  let web: http.Server;
  let origin: string;
  let dir: string;
  let warnings: string[];
  const saved = process.env.ALLOW_LOCAL_CRAWL;

  beforeEach(async () => {
    model = await startModelServer(() => ({ text: 'ok' }));
    web = http.createServer((_req, res) => {
      res.writeHead(200, { 'content-type': 'text/html' });
      res.end('<h1>Opening hours</h1><p>The museum opens at 10&nbsp;am.</p>');
    });
    await new Promise<void>((resolve) => web.listen(0, '127.0.0.1', resolve));
    origin = `http://127.0.0.1:${(web.address() as AddressInfo).port}`;
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agent-knowledge-'));
    warnings = [];
    jest.spyOn(Logger, 'warn').mockImplementation(async (message: string) => { warnings.push(message); });
    delete process.env.ALLOW_LOCAL_CRAWL;
  });
  afterEach(async () => {
    jest.restoreAllMocks();
    if (saved === undefined) delete process.env.ALLOW_LOCAL_CRAWL;
    else process.env.ALLOW_LOCAL_CRAWL = saved;
    removeFolder(dir);
    await new Promise((resolve) => web.close(resolve));
    await model.close();
  });

  const agentWith = (knowledge: SimpleAgentConfig['knowledge']) => new Agent({
    instructions: 'Answer from the knowledge.', knowledge, model: 'gpt-4o-mini', apiKey: 'test', baseURL: model.url,
    stream: false, verbose: false,
  });
  const sent = (index = 0) => JSON.stringify(model.requests[index].body);

  describe('without other settings its texts go to the server of the agent', () => {
    const openai = { url: process.env.OPENAI_BASE_URL, key: process.env.OPENAI_API_KEY };
    let other: ModelServer; // what the environment names
    const vector = (text: string) => [/refund/i.test(text) ? 1 : 0.1, /dog/i.test(text) ? 1 : 0.1];
    const answer = ({ path: to, body, messages }: any) => (to.endsWith('/embeddings')
      ? { body: { object: 'list', model: body.model, data: [body.input].flat().map((text: string, index: number) => ({ object: 'embedding', index, embedding: vector(text) })) } }
      : { text: /Rate the relevance[^]*dog/.test(JSON.stringify(messages)) ? '9' : '1' });
    const seen = (server: ModelServer) => server.requests.map(({ path: to, body, headers }) => [to.replace(/^.*v1/, ''), (body as any).model, headers.authorization]);
    const sources = ['Refunds take 14 days.', 'My dog is called Rex.'];
    const agent = (knowledge: any) => new Agent({ instructions: 'x', knowledge, model: 'llama3', apiKey: 'own', baseURL: model.url, stream: false, verbose: false });

    beforeEach(async () => {
      await model.close();
      model = await startModelServer(answer);
      other = await startModelServer(answer);
      Object.assign(process.env, { OPENAI_BASE_URL: other.url, OPENAI_API_KEY: 'from-env' });
    });
    afterEach(async () => {
      Object.assign(process.env, { OPENAI_BASE_URL: openai.url, OPENAI_API_KEY: openai.key });
      await other.close();
    });

    it.each([
      ['a vector store', { vectorStore: () => createMemoryVectorStore() }, 'text-embedding-3-small'],
      ['embedder: openai', { embedder: 'openai', embedderConfig: { model: 'nomic' } }, 'nomic'],
      ['semantic chunks', { chunker: { type: 'semantic', embedding_model: 'nomic' } }, 'nomic'],
    ])('%s', async (_name, { vectorStore, ...settings }: any, embedding) => {
      const text = [[
        'Refunds take 14 working days after the shop has the goods back in its store room.', 'A refund needs the receipt of the shop where the goods were bought by the customer.',
        'My dog is called Rex, and he likes to bark at the neighbours in the evening hours.', 'The dog sleeps in the kitchen, next to the stove that keeps him warm in the winter.',
      ].join(' ')];
      const found = await agent({ sources: settings.chunker ? text : sources, ...settings, ...(vectorStore && { vectorStore: vectorStore() }) }).retrieve('the dog');
      expect(found.citations[0].text).toContain('dog');
      expect(seen(model).length).toBeGreaterThan(0);
      for (const request of seen(model)) expect(request).toEqual(['/embeddings', embedding, 'Bearer own']);
      expect(other.requests).toEqual([]);
    });

    it('a chat model that ranks, by its name or that of the agent', async () => {
      for (const [settings, asked] of [[{ rerankModel: 'small' }, 'small'], [{ reranker: { provider: 'llm', default_rerank: true } }, 'llama3']] as const) {
        model.requests.length = 0;
        expect((await agent({ sources, ...settings }).retrieve('refunds dog')).citations[0].text).toContain('dog');
        expect(seen(model)).toEqual([['/chat/completions', asked, 'Bearer own'], ['/chat/completions', asked, 'Bearer own']]);
      }
      expect(other.requests).toEqual([]);
    });

    it('a second Claude model, with the key of a Claude agent', async () => {
      const claude = new Agent({
        instructions: 'x', model: 'anthropic/claude-sonnet-5-6', apiKey: 'own', baseURL: model.url, stream: false, verbose: false,
        knowledge: { sources, rerankModel: 'anthropic/claude-haiku-5-5' },
      });
      expect((await claude.retrieve('refunds dog')).citations[0].text).toContain('dog');
      expect(model.requests.map(({ body, headers }) => [(body as any).model, headers['x-api-key']])).toEqual(Array(2).fill(['claude-haiku-5-5', 'own']));
      expect(other.requests).toEqual([]);
    });

    it('a key and an address in the settings win', async () => {
      const own = { api_key: 'named', base_url: other.url };
      await agent({ sources, embedder: { provider: 'openai', config: own }, reranker: { default_rerank: true, config: { model: 'small', ...own } } }).retrieve('my dog');
      expect(model.requests).toEqual([]);
      expect(new Set(seen(other).map(String))).toEqual(new Set(['/embeddings,text-embedding-3-small,Bearer named', '/chat/completions,small,Bearer named']));
    });
  });

  it('answers from a Word file and from a nested folder', async () => {
    fs.mkdirSync(path.join(dir, 'policies/node_modules'), { recursive: true });
    fs.writeFileSync(path.join(dir, 'policies/pets.md'), 'Dogs are allowed on the second floor.');
    fs.writeFileSync(path.join(dir, 'policies/node_modules/readme.md'), 'Dogs dogs dogs from a package.');
    fs.writeFileSync(path.join(dir, 'photo.png'), 'x');
    const agent = agentWith([handbook, dir]);
    await agent.chat('How long do refunds take?');
    await agent.chat('Are dogs allowed?');
    expect(sent(0)).toContain('14 working days');
    expect(sent(1)).toContain('second floor');
    expect(sent(1)).not.toContain('from a package');
    expect(warnings).toEqual([expect.stringContaining('1 picture, sound or video files')]);
  });

  it('answers from a web page, and refuses a private address unless that is allowed', async () => {
    await agentWith(`${origin}/hours?token=secret`).chat('When does the museum open?');
    expect(sent(0)).not.toContain('10 am');
    expect(warnings).toEqual([`Knowledge source could not be read, so it is not searched: ${origin}/hours`]);

    process.env.ALLOW_LOCAL_CRAWL = 'true';
    await agentWith({ sources: [origin] }).chat('When does the museum open?');
    expect(sent(1)).toContain('The museum opens at 10 am.');
  });

  it('takes a text, and says when a path does not exist', async () => {
    await agentWith(['The code of the door is 4711.', './no such folder/', 'missing.md']).chat('What is the door code?');
    expect(sent()).toContain('4711');
    expect(warnings).toEqual(['Knowledge source not found: ./no such folder/', 'Knowledge source not found: missing.md']);
  });

  it('takes a text that is longer than the name of a file can be', async () => {
    const text = `${'The museum is old. '.repeat(20)}Refunds take 14 days.`;
    expect(await agentWith([text]).chat('How long do refunds take?')).toBe('ok');
    expect(sent()).toContain('Refunds take 14 days.');
    expect(warnings).toEqual([]);
  });

  it('splits sources as the chunk options say', async () => {
    fs.writeFileSync(path.join(dir, 'a.md'), 'Tea is served at four.\n\nThe lift is out of order.');
    const agent = agentWith({ sources: [dir], chunkingStrategy: 'paragraph', chunkSize: 30, chunkOverlap: 0 });
    await agent.chat('Is the lift working?');
    expect(sent()).toContain('The lift is out of order.');
    expect(sent()).not.toContain('Tea is served');
    expect(agent.getKnowledge()!.size).toBe(2);
    expect(() => agentWith({ sources: [dir], chunker: { type: 'nonsense' } })).toThrow(/Unknown chunking strategy/);
  });

  it('gives the knowledge to every one of the first turns that run at once', async () => {
    const agent = agentWith([handbook]);
    await Promise.all([agent.chat('How long do refunds take?'), agent.chat('How long do refunds take?')]);
    expect([sent(0), sent(1)].every((body) => body.includes('14 working days'))).toBe(true);
  });

  describe('kept in a database', () => {
    const embeddingProvider = {
      asked: [] as string[],
      async embed(text: string) { this.asked.push(text); return [1, text.length]; },
      async embedBatch(texts: string[]) { return Promise.all(texts.map((text) => this.embed(text))); },
    };
    beforeEach(() => { embeddingProvider.asked = []; });

    it('forgets a file that was deleted from the folder', async () => {
      const docs = path.join(dir, 'docs');
      fs.mkdirSync(docs);
      fs.writeFileSync(path.join(docs, 'old.md'), 'Refunds take 30 days.');
      fs.writeFileSync(path.join(docs, 'new.md'), 'Shipping is free.');
      const knowledge = { sources: [docs], embeddingProvider, vectorStore: { provider: 'sqlite', config: { db_path: path.join(dir, 'k.db') } } };
      await agentWith(knowledge).chat('Refunds?');
      expect(sent(0)).toContain('30 days');
      fs.unlinkSync(path.join(docs, 'old.md'));
      embeddingProvider.asked = [];
      await agentWith(knowledge).chat('Refunds?');
      expect(sent(1)).not.toContain('30 days');
      expect(sent(1)).toContain('Shipping is free.');
      expect(embeddingProvider.asked).not.toContain('Shipping is free.'); // the file that stayed
    });

    it.each([
      ['refuses', Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNREFUSED' } })],
      ['never answers', new DOMException('The operation was aborted due to timeout', 'TimeoutError')],
    ])('says that a database %s, also when quiet, and loads the files when it is back', async (_how, cause) => {
      const always = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
      for (const name of ['a.md', 'b.md', 'c.md']) fs.writeFileSync(path.join(dir, name), `Refunds take 30 days (${name}).`);
      const database = createMemoryVectorStore();
      let tries = 0;
      const upsert = database.upsert.bind(database);
      database.upsert = async (params) => {
        tries++;
        if (tries > 1) return upsert(params);
        throw Object.assign(new Error('Qdrant cannot be reached'), { cause });
      };
      const agent = agentWith({ sources: [dir], embeddingProvider, vectorStore: database });
      await agent.chat('Refunds?');
      expect(sent(0)).not.toContain('30 days');
      expect(tries).toBe(1);
      expect(always.mock.calls.filter(([text]) => /could be stored/.test(String(text)))).toHaveLength(1);
      await agent.chat('Refunds?');
      expect(tries).toBe(1);

      const now = Date.now();
      jest.spyOn(Date, 'now').mockImplementation(() => now + 31_000);
      await Promise.all([agent.chat('Refunds, one?'), agent.chat('Refunds, two?')]);
      expect(sent(2)).toContain('30 days (c.md)');
      expect(sent(3)).toContain('30 days (c.md)');
      expect(tries).toBe(4);
    });

    it('says in one short line that the database is down, not for each file and message', async () => {
      (Logger.warn as unknown as jest.SpyInstance).mockRestore();
      const printed = jest.spyOn(console, 'warn').mockImplementation(() => {});
      for (const name of ['a.md', 'b.md', 'c.md']) fs.writeFileSync(path.join(dir, name), 'Refunds take 30 days.');
      const database = http.createServer((_req, res) => { res.writeHead(500); res.end('out of order'); });
      await new Promise<void>((resolve) => database.listen(0, '127.0.0.1', resolve));
      const url = `http://127.0.0.1:${(database.address() as AddressInfo).port}`;
      const agent = agentWith({ sources: [dir], embeddingProvider, vectorStore: { provider: 'qdrant', url } });
      try {
        for (const message of ['Refunds?', 'Shipping?', 'Parking?']) await agent.chat(message);
      } finally {
        await new Promise((resolve) => database.close(resolve));
      }
      expect(model.requests).toHaveLength(3);
      expect(printed.mock.calls).toEqual([[expect.stringMatching(/^\[WARN\] Not all knowledge .*a\.md and 2 more.*: Qdrant API error: 500 - out of order$/)]]);
    });
  });
});
