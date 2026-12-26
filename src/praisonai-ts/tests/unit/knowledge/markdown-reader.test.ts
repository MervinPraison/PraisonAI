import { CodeReader, HTMLReader, MarkdownReader, TextReader, type ParsedDocument } from '../../../src/knowledge/readers';

/** The parts of a document that do not depend on its line endings. */
const comparable = ({ title, content, metadata, sections }: ParsedDocument) =>
  JSON.parse(JSON.stringify({ title, content, headers: metadata.headers, links: metadata.links, sections })
    .replace(/\\r\\n/g, '\\n'));

describe('MarkdownReader fenced code', () => {
  // Every document here must also read the same when it is saved with Windows line endings.
  const parse = (...lines: string[]) => {
    const text = lines.join('\n');
    const doc = new MarkdownReader().parse(text, 'docs/guide.md');
    const windows = new MarkdownReader().parse(text.replace(/\r?\n/g, '\r\n'), 'docs/guide.md');
    expect(comparable(windows)).toEqual(comparable(doc));
    return doc;
  };

  it('does not read code as the title, headers or links, and keeps it as plain text', () => {
    const doc = parse(
      'Intro.',
      '',
      '```bash',
      '# install deps',
      'npm install # [x](http://in-code)',
      '```',
      '',
      '# Real *Title*',
      '',
      'Run `npm test`, see [docs](http://docs).',
    );

    expect(doc.title).toBe('Real *Title*');
    expect(doc.metadata.headers).toEqual(['Real *Title*']);
    expect(doc.metadata.links).toEqual(['http://docs']);
    expect(doc.content.split(/\n+/)).toEqual([
      'Intro.', '# install deps', 'npm install # [x](http://in-code)', 'Real Title', 'Run npm test, see docs.',
    ]);
    // Sections still carry the original code.
    expect(doc.sections).toEqual([
      { content: 'Intro.\n\n```bash\n# install deps\nnpm install # [x](http://in-code)\n```' },
      { title: 'Real *Title*', level: 1, content: 'Run `npm test`, see [docs](http://docs).' },
    ]);
  });

  it('uses the file name when the only "# " line is a code comment', () => {
    expect(parse('```bash', '# install deps', '```').title).toBe('guide.md');
  });

  it.each([
    ['tilde fence', ['~~~sh', '# code', '~~~']],
    ['longer fence around a shorter one', ['````md', '```', '# code', '```', '# code', '````']],
    ['fence in a list item', ['- ```sh', '  # code', '# code', '  ```']],
    ['numbered step', ['1. Install:', '   ```sh', '# code', '   ```']],
    ['other marker after the fence', ['```', '```~', '# code', '```']],
    ['longer closing fence', ['~~~', '# code', '~~~~~']],
    ['indented literal closing fence inside a root block', ['```sh', '    ```', '# code', '   ```']],
    ['byte order mark', ['\uFEFF```sh', '# code', '```']],
    ['Windows line endings', ['```sh\r', '# code\r', '```\r']],
  ])('ends the block at its own closing fence: %s', (_, block) => {
    const doc = parse(...block, '# After', 'Text.');

    expect(doc.metadata.headers).toEqual(['After']);
    expect(doc.content).toMatch(/# code[^]*\nAfter\nText\.$/);
  });

  it('treats an unclosed fence as code to the end of the document', () => {
    const doc = parse('# Title', '', '```sh', '# code');

    expect(doc.metadata.headers).toEqual(['Title']);
    expect(doc.content).toBe('Title\n\n# code');
  });

  it('does not read an indented literal fence as an unclosed block', () => {
    const doc = parse('    ```', '', '# Title', 'Text.');

    expect(doc.title).toBe('Title');
    expect(doc.content).toMatch(/Title\nText\.$/);
  });

  it.each([
    ['at the end', []],
    ['before more text', ['', '# After', '```sh', '# code', '```']],
  ])('ends an unclosed quoted fence with its blockquote: %s', (_, rest) => {
    const doc = parse('# Title', '> ```sh', '> echo "[code](http://in-code)"', ...rest);

    expect(doc.metadata.headers).toEqual(rest.length ? ['Title', 'After'] : ['Title']);
    expect(doc.metadata.links).toEqual([]);
    expect(doc.content).toContain('\necho "[code](http://in-code)"');
  });

  it('ends a quoted fence at its closing fence', () => {
    const doc = parse('> ```sh', '> # code', '> ```', '> See [docs](http://docs).');

    expect(doc.metadata.links).toEqual(['http://docs']);
    expect(doc.content).toBe('# code\nSee docs.');
  });

  it.each([
    [['```make', '\tnpm test  ', '', '```', ''], '\tnpm test  \n'],
    [['', '', '~~~', '  a:', '    b', '~~~', '', '  After.  '], '  a:\n    b\n\n  After.'],
    [['  Before.', '```\r', '  code\r', '```\r', ''], 'Before.\n  code'],
  ])('keeps the white space of code at either end of the document: %j', (lines, content) => {
    expect(parse(...lines).content).toBe(content);
  });

  it('keeps code as written, without the fences', () => {
    const code = ['  - **a** `b` > c', '> quoted', '', '1. step'];

    expect(parse('Run:', '```', ...code, '```').content).toBe(['Run:', ...code].join('\n'));
  });

  it.each([
    ['tab before the closing fence', ['> ```sh', '> # code', '>\t```']],
    ['unclosed fence in a nested quote', ['> > ```sh', '> > # code', '>']],
    ['nested quote marker indented by four spaces', ['>    > ```sh', '>    > # code', '']],
    ['closed fence in a nested quote', ['> > ```sh', '> > # code', '> > ```']],
    ['quoted fence inside a longer block', ['~~~', '> ```', '# code', '~~~']],
    ['quoted fence line as code', ['```', '> ```', '# code', '```']],
  ])('keeps the quoted text after the block: %s', (_, block) => {
    const doc = parse(...block, '> See [docs](http://docs).');

    expect(doc.metadata.headers).toEqual([]);
    expect(doc.metadata.links).toEqual(['http://docs']);
    expect(doc.content).toMatch(/# code[^]*See docs\.$/);
  });

  it('does not close a fence on a shorter one', () => {
    expect(parse('~~~~', '~~~', '# code').metadata.headers).toEqual([]);
  });

  it('keeps triple-backtick inline code as text', () => {
    expect(parse('```inline``` code', '# Title').metadata.headers).toEqual(['Title']);
  });
});

describe('MarkdownReader Windows line endings', () => {
  const parse = (...lines: string[]) => new MarkdownReader().parse(lines.join('\r\n'), 'docs/guide.md');

  it('starts a section at each heading and keeps the line endings in its content', () => {
    const doc = parse(
      'Intro.', '', '# Setup', '', 'One', 'Two', '',
      '```sh', '# code', '```', '', '    # indented code', '', '> # quoted', '',
      '## Usage', '- a', '- b',
    );

    expect(doc.title).toBe('Setup');
    expect(doc.metadata.headers).toEqual(['Setup', 'Usage']);
    expect(doc.sections).toEqual([
      { content: 'Intro.' },
      {
        title: 'Setup',
        level: 1,
        content: 'One\r\nTwo\r\n\r\n```sh\r\n# code\r\n```\r\n\r\n    # indented code\r\n\r\n> # quoted',
      },
      { title: 'Usage', level: 2, content: '- a\r\n- b' },
    ]);
  });

  it('keeps list items on their own lines in the plain text', () => {
    expect(parse('Steps:', '- a', '  * b', '1. c', '2. d').content).toBe('Steps:\r\na\r\nb\r\nc\r\nd');
  });
});

it.each([['/docs/notes.txt'], ['C:\\docs\\notes.txt'], ['\\\\server\\docs\\notes.txt'], ['https://a.example/docs/notes.txt'], ['notes.txt']])('names a document without a title after its file: %s', (source) => {
  const titles = [new TextReader(), new MarkdownReader(), new HTMLReader(), new CodeReader()]
    .map((reader) => reader.parse('1', source).title);
  expect(titles).toEqual(Array(4).fill('notes.txt'));
});

it.each([['linux', 'a\\b.txt'], ['win32', 'b.txt']])('a backslash in a relative path on %s: the title is %s', (platform, title) => {
  const before = Object.getOwnPropertyDescriptor(process, 'platform')!;
  Object.defineProperty(process, 'platform', { ...before, value: platform });
  try {
    expect(new TextReader().parse('1', 'docs/a\\b.txt').title).toBe(title);
  } finally {
    Object.defineProperty(process, 'platform', before);
  }
});
