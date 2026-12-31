import { AutoMemory, DEFAULT_POLICIES } from '../../../src/memory/auto-memory';
import { AutoMemoryExtractor, extractFacts } from '../../../src/memory/facts';
import { processorTime } from '../../helpers/wait';

const found = (text: string) => extractFacts(text).map(({ type, content }) => [type, content]);

describe('facts a user states', () => {
  // The same answers as Python's AutoMemoryExtractor, compared on 45 sentences.
  it.each([
    ['My name is John and I prefer Python for backend work.', [['name', 'John'], ['preference', 'Python for backend work'], ['technology', 'Python']]],
    ["my name is José. I live in São Paulo and I'm from New York.", [['name', 'José'], ['location', 'São Paulo'], ['location', 'New York']]],
    ['Call me ASAP, or call me Monday', []],
    ['file name: Dockerfile', []],
    ['I am a senior engineer, and I live in Bradford on Avon', [['role', 'senior engineer'], ['location', 'Bradford on Avon']]],
    ['Tell me about your work', []],
  ])('%s', (text, facts) => expect(found(text)).toEqual(facts));

  it('reads a phone\'s apostrophe, and a very long line quickly', async () => {
    expect(found('I’m from Oslo')).toEqual([['location', 'Oslo']]);
    expect(await processorTime(() => {
      // Something after the line break: a break at the end is trimmed off, and then the line ends in a fact.
      found(`${'i like '.repeat(80_000)}\nx`);
      found(`I live in ${'Aa '.repeat(80_000)}`);
    })).toBeLessThan(5000);
  });

  it('asks a model only when given one, and survives a wrong answer', async () => {
    const text = 'Our family has two cats called Tom and Jerry, and they are both rather old by now.';
    expect(await new AutoMemoryExtractor().extract(text)).toEqual([]);
    const llm = async () => 'Sure: [{"type":"pet","content":"Two old cats","importance":0.8},{"type":"x","content":"low","importance":0.1}]';
    expect(await new AutoMemoryExtractor({ llm }).extract(text)).toMatchObject([{ content: 'Two old cats', source: 'llm' }]);
    expect(await new AutoMemoryExtractor({ llm: async () => 'no idea' }).extract(text)).toEqual([]);
  });
});

describe('AutoMemory', () => {
  it('stores the facts of an interaction', async () => {
    const memory = new AutoMemory();
    expect(await memory.processInteraction('My name is Ana', 'Hi Ana', false)).toHaveLength(1);
    expect(memory.getAll()).toEqual([]);
    await memory.processInteraction('My name is Ana', 'Hi Ana');
    expect((await memory.search('name of the user')).map(({ entry }) => entry.content)).toEqual(["User's name: Ana"]);
  });

  it('a policy added to one memory is not added to others', () => {
    const before = DEFAULT_POLICIES.length;
    new AutoMemory().addPolicy({ name: 'all', condition: () => true, action: 'store' });
    expect(DEFAULT_POLICIES).toHaveLength(before);
  });

  it('returns what its knowledge base finds', async () => {
    const knowledgeBase = { add: async () => '', search: async () => [{ content: 'Oslo is in Norway', score: 0.9 }] };
    expect((await new AutoMemory({ knowledgeBase }).search('oslo')).map(({ entry }) => entry.content)).toEqual(['Oslo is in Norway']);
  });
});
