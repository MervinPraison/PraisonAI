/**
 * The keyword search that memory and knowledge share.
 *
 * tests/fixtures/search-questions.json holds the texts and the questions: plain
 * ones, other word forms, numbers, German, Tamil and Chinese, and questions
 * that no text answers.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { createKeywordSearch } from '../../../src/search/keyword';
import { Memory } from '../../../src/memory/memory';
import { FileMemory } from '../../../src/memory/file-memory';
import { KnowledgeBase } from '../../../src/knowledge/rag';
import questionSet from '../../fixtures/search-questions.json';

const entries = Object.entries(questionSet.entries).map(([id, content]) => ({ id, content }));
const idOf = new Map(entries.map(({ id, content }) => [content, id]));

type Ask = (question: string) => Promise<string[]>;
let dir: string;
beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'search-')); });
afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

const stores: Array<[string, () => Promise<Ask>]> = [
  ['memory', async () => {
    const memory = new Memory();
    for (const { content } of entries) await memory.add(content, 'user');
    return async (q) => (await memory.search(q)).map((hit) => idOf.get(hit.entry.content)!);
  }],
  ['file memory, opened again', async () => {
    const filePath = path.join(dir, 'memory.jsonl');
    const first = new FileMemory({ filePath });
    for (const { content } of entries) await first.add(content, 'user');
    const memory = new FileMemory({ filePath });
    return async (q) => (await memory.search(q)).map((hit) => idOf.get(hit.entry.content)!);
  }],
  ['knowledge', async () => {
    const kb = new KnowledgeBase();
    await kb.addBatch(entries);
    return async (q) => (await kb.search(q)).map((hit) => hit.document.id);
  }],
];

describe.each(stores)('question set: %s', (_name, open) => {
  let ask: Ask;
  beforeAll(async () => { ask = await open(); });

  it('has the right text in the top 3 for every question', async () => {
    const missed: string[] = [];
    for (const q of questionSet.questions) {
      const top = (await ask(q.ask)).slice(0, 3);
      if (!top.includes(q.want)) missed.push(`${q.ask} -> ${top.join(', ') || 'nothing'}`);
    }
    expect(missed).toEqual([]);
    expect(questionSet.questions.length).toBeGreaterThanOrEqual(30);
  });

  it('finds nothing when no text fits', async () => {
    const noise: string[] = [];
    for (const q of questionSet.nothing) {
      const found = await ask(q);
      if (found.length > 0) noise.push(`${q} -> ${found.join(', ')}`);
    }
    expect(noise).toEqual([]);
  });
});

describe('word forms', () => {
  const finds = (query: string, text: string): boolean =>
    createKeywordSearch().search([{ id: '1', content: text }], query, 1).length === 1;

  it.each([
    ['dogs', 'dog'], ['city', 'cities'], ['allergies', 'allergic'], ['running', 'run'], ['stopped', 'stop'],
    ['living', 'live'], ['boxes', 'box'], ['teacher', 'teaching'], ['deployments', 'deploy'], ['auth', 'authentication'],
    ['cafe', 'Café'], ['strasse', 'Straße'], ['1250', '1,250'], ['3', '3rd'], ["dog's", 'dogs'],
    ['собаку', 'собака'], ['कुत्ते', 'कुत्ता'], ['서울', '서울에'], ['東京', '東京に住んでいる'], ['กรุงเทพ', 'ฉันอยู่กรุงเทพ'],
  ])('%s finds "%s"', (query, text) => {
    expect(finds(`${query} zzz qqq`, `xx ${text} yy`)).toBe(true);
  });

  it.each([
    ['car', 'care'], ['mother', 'moths'], ['store', 'stories'], ['happy', 'happen'], ['ok', 'broken'], ['cat', 'category'], ['250', '1,250'],
  ])('%s does not find "%s"', (query, text) => {
    expect(finds(`${query} zzz qqq`, `xx ${text} yy`)).toBe(false);
  });

  it('reads "hat" as a German verb only in a German question', () => {
    const texts = [{ id: 'hat', content: 'A red hat' }, { id: 'telefon', content: 'Er hat ein Telefon' }];
    const ids = (q: string) => createKeywordSearch().search(texts, q, 5).map((hit) => hit.item.id);
    expect(ids('What hat did I buy?')).toContain('hat');
    expect(ids('Wer hat das Fahrrad?')).toEqual([]);
  });
});

describe('ranking', () => {
  const rank = (texts: string[], query: string, newestFirst = false) =>
    createKeywordSearch(newestFirst).search(texts.map((content, i) => ({ id: String(i), content })), query, 10);

  it('puts the text with the whole query first, then more and rarer words', () => {
    const hits = rank(['a red apple', 'a red car', 'the red car is fast', 'my red fast car', 'red'], 'red car is');
    expect(hits[0]).toMatchObject({ item: { id: '2' }, score: 1, exact: true });
    expect(hits.map((hit) => hit.item.id).slice(1, 3).sort()).toEqual(['1', '3']);
    expect(hits.map((hit) => hit.score)).toEqual([...hits.map((hit) => hit.score)].sort((a, b) => b - a));
    expect(hits.slice(1).every((hit) => hit.score > 0 && hit.score < 1 && !hit.exact)).toBe(true);
  });

  it('still finds a part of a word, a symbol or a filler word that was typed on its own', () => {
    expect(rank(['authentication failed'], 'auth')).toHaveLength(1);
    expect(rank(['superuser access'], 'user acc')).toHaveLength(1);
    expect(rank(['costs $$$'], '$$$')).toHaveLength(1);
    expect(rank(['over the hill'], 'the')).toHaveLength(1);
  });

  it('orders equal matches by age as asked', () => {
    const texts = ['tea is blue', 'tea is green'];
    expect(rank(texts, 'which tea').map((hit) => hit.item.id)).toEqual(['0', '1']);
    expect(rank(texts, 'which tea', true).map((hit) => hit.item.id)).toEqual(['1', '0']);
  });

  it('copes with a very long prompt and with content that is not text', () => {
    const page = Array.from({ length: 5000 }, (_, i) => `word${i}`).join(' ');
    expect(rank(['the garden gate'], `${page}. Where is the garden?`)).toHaveLength(1);
    expect(rank([undefined as unknown as string, 'garden'], 'garden')).toHaveLength(1);
  });

  it.each([0, -1, NaN, -Infinity, 0.5])('returns empty when limit is %s', (limit) => {
    const items = [{ id: '1', content: 'alpha topic' }];
    expect(createKeywordSearch().search(items, 'alpha', limit)).toEqual([]);
  });

  it('returns all hits when limit is Infinity', () => {
    const items = [{ id: '1', content: 'alpha one' }, { id: '2', content: 'alpha two' }];
    expect(createKeywordSearch().search(items, 'alpha', Infinity).map((h) => h.item.id)).toEqual(['1', '2']);
  });
});

it('gives the same answer after any change of the entries as a new search does', () => {
  let seed = 5;
  const random = (n: number) => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) % n;
  const words = ['dog', 'dogs', 'cat', 'red', 'blue', 'the', 'house', 'houses', 'run', 'running'];
  const text = () => Array.from({ length: 1 + random(6) }, () => words[random(words.length)]).join(' ');
  const kept = createKeywordSearch<{ id: string; content: string }>();
  let items = new Map<string, { id: string; content: string }>();
  for (let step = 0; step < 1500; step++) {
    const id = String(random(60));
    const action = random(20);
    if (action < 10) items.set(id, { id, content: text() });
    else if (action < 15) items.delete(id);
    else if (action < 18) { const item = items.get(id); if (item) item.content = text(); }
    else if (action === 18) items = new Map([...items].reverse());
    else if (step % 7 === 0) items.clear();
    const query = `${text()} zzz`;
    const seen = (hits: ReturnType<typeof kept.search>) =>
      hits.map((hit) => `${hit.score.toFixed(9)} ${hit.exact}`);
    const all = items.size + 1;
    expect(seen(kept.search(items.values(), query, all))).toEqual(seen(createKeywordSearch<{ id: string; content: string }>().search(items.values(), query, all)));
  }
});
