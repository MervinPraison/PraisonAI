/** Files as people have them: Office files from Word-like programs, archives, web pages and old encodings. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { deflateRawSync } from 'zlib';
import { processorTime } from '../../helpers/wait';
import { Knowledge } from '../../../src/knowledge/knowledge';
import { readDocument, HTMLReader, MarkdownReader } from '../../../src/knowledge/readers';
import { listFiles, readFileText } from '../../../src/knowledge/source-text';

const fixture = (name: string) => path.join(__dirname, '../../fixtures/knowledge', name);

/** A ZIP archive with the given files. */
function zip(files: Record<string, string | Buffer>, flags = 0): Buffer {
  const parts: Buffer[] = [];
  const directory: Buffer[] = [];
  let at = 0;
  for (const [name, content] of Object.entries(files)) {
    const data = deflateRawSync(Buffer.from(content as string));
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(8, 8);
    local.writeUInt16LE(Buffer.byteLength(name), 26);
    const entry = Buffer.alloc(46);
    entry.writeUInt32LE(0x02014b50, 0);
    entry.writeUInt16LE(flags, 8);
    entry.writeUInt16LE(8, 10);
    entry.writeUInt32LE(data.length, 20);
    entry.writeUInt16LE(Buffer.byteLength(name), 28);
    entry.writeUInt32LE(at, 42);
    parts.push(local, Buffer.from(name), data);
    directory.push(entry, Buffer.from(name));
    at += 30 + Buffer.byteLength(name) + data.length;
  }
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(Object.keys(files).length, 10);
  end.writeUInt32LE(at, 16);
  return Buffer.concat([...parts, ...directory, end]);
}

const rels = (...entries: Array<[id: string, type: string, target: string]>) => `<Relationships>${entries
  .map(([id, type, target]) => `<Relationship Id="${id}" Type="http://x/${type}" Target="${target}"/>`).join('')}</Relationships>`;

describe('text of files', () => {
  let dir: string;
  const write = (name: string, data: string | Buffer) => {
    fs.writeFileSync(path.join(dir, name), data);
    return path.join(dir, name);
  };
  beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'source-text-')); });
  afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

  it('reads a Word file with its headings, lists and tables', async () => {
    expect(await readFileText(fixture('handbook.docx'))).toBe([
      '# Travel Handbook', '# Refunds', 'Refunds for cancelled flights take 14 working days & need a receipt.',
      '- Keep receipts\n- Ask Priya', '| City | Daily limit |\n| --- | --- |\n| Oslo | 95 EUR |', 'Second section ends here.',
    ].join('\n\n'));
  });

  it('reads every sheet of an Excel file, with dates as dates', async () => {
    const text = await readFileText(fixture('prices.xlsx'));
    expect(text).toContain('## Prices\n| Product | Price | Since | Active |');
    expect(text).toContain('| Blue kettle | 39.5 | 2024-03-09 | TRUE |');
    expect(text).toContain('| Toaster & rack |  | 2024-03-09 14:30:00 | FALSE |  | far cell |');
    expect(text).toContain('## Stock\n| Product | Count |\n| --- | --- |\n| Blue kettle | 17 |');
  });

  it('reads the slides and notes of a PowerPoint file in order', async () => {
    const text = await readFileText(fixture('deck.pptx'));
    expect(text).toMatch(/Slide number: 1 -->\n# Roadmap\n\nLaunch in October[^]*### Notes:\nMention the budget of 9000[^]*Slide number: 2 -->\n# Risks\n\nSupplier delay/);
  });

  it('answers from an Office file through Knowledge and readDocument', async () => {
    const knowledge = new Knowledge();
    await knowledge.add([fixture('handbook.docx'), fixture('prices.xlsx')]);
    const [best] = (await knowledge.search('How long do refunds take?')).results;
    expect(best.text).toContain('14 working days');
    expect(best.metadata).toMatchObject({ filename: 'handbook.docx', file_type: 'docx' });
    expect((await readDocument(fixture('prices.xlsx'))).content).toContain('Blue kettle');
  });

  it('leaves out deleted text, field codes and the second copy of a text box', async () => {
    const p = (runs: string) => `<w:p>${runs}</w:p>`;
    const file = write('a.docx', zip({
      '_rels/.rels': rels(['r1', 'officeDocument', 'word/document.xml']),
      'word/document.xml': `<?xml version="1.0"?><w:document><!-- <w:t>no</w:t> --><w:body>${[
        p('<w:pPr><w:tabs><w:tab w:val="left"/></w:tabs></w:pPr><w:r><w:t>Kept &#8364;5 a&lt;b</w:t><w:tab/><w:t>end</w:t></w:r>'),
        p('<w:del w:author="A > B"><w:r><w:delText>gone</w:delText></w:r></w:del><w:r><w:instrText>PAGE</w:instrText></w:r>'),
        p('<mc:AlternateContent><mc:Choice><w:r><w:t>Box</w:t></w:r></mc:Choice><mc:Fallback><w:r><w:t>Box</w:t></w:r></mc:Fallback></mc:AlternateContent>'),
      ].join('')}</w:body></w:document>`,
    }));
    expect(await readFileText(file)).toBe('Kept €5 a<b\tend\n\nBox');
  });

  it('says what is wrong with a file it cannot read', async () => {
    await expect(readFileText(write('old.doc', 'x'))).rejects.toThrow(/Save .*old\.doc as \.docx/);
    await expect(readFileText(write('locked.docx', Buffer.from('d0cf11e0a1b11ae1', 'hex')))).rejects.toThrow(/password/);
    await expect(readFileText(write('cut.docx', fs.readFileSync(fixture('handbook.docx')).subarray(0, 9000)))).rejects.toThrow(/damaged/);
    await expect(readFileText(write('locked.zip', zip({ 'a.txt': 'x' }, 1)))).rejects.toThrow(/password/);
    await expect(readFileText(write('photo.png', 'x'))).rejects.toThrow(/no text to read/);
    await expect(readFileText(write('program', Buffer.from([1, 0, 2, 0])))).rejects.toThrow(/not a text file/);
    await expect(readFileText(write('page.pdf', '%PDF'))).rejects.toThrow(/npm install pdf-parse/);
  });

  it('reads the files in an archive under their names', async () => {
    const file = write('docs.zip', zip({
      'a/one.txt': 'First text', 'two.html': '<p>Second &amp; last</p>', 'photo.png': 'x',
      'handbook.docx': fs.readFileSync(fixture('handbook.docx')),
    }));
    const text = await readFileText(file);
    expect(text).toContain('## File: a/one.txt\n\nFirst text\n\n## File: two.html\n\nSecond & last');
    expect(text).toContain('## File: handbook.docx\n\n# Travel Handbook');
    expect(text).not.toContain('photo.png');
  });

  it('stops at 256 MB of text, however small the file is', async () => {
    const sheet = (text: string, rows: number) => zip({
      '_rels/.rels': rels(['r', 'officeDocument', 'xl/w.xml']),
      'xl/w.xml': '<workbook><sheets><sheet name="a" r:id="r1"/></sheets></workbook>',
      'xl/_rels/w.xml.rels': rels(['r1', 'worksheet', 's.xml'], ['r2', 'sharedStrings', 't.xml']),
      'xl/t.xml': `<sst><si><t>${text}</t></si></sst>`,
      'xl/s.xml': `<worksheet>${'<row><c t="s"><v>0</v></c></row>'.repeat(rows)}</worksheet>`,
    });
    // One text that stands in many cells, and files that are within the limit one by one.
    await expect(readFileText(write('a.xlsx', sheet('x'.repeat(10_000_000), 40)))).rejects.toThrow('a.xlsx unpacks to more than 256 MB');
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const one = sheet('x'.repeat(50_000_000), 1);
    await expect(readFileText(write('b.zip', zip({ '1.xlsx': one, '2.xlsx': one, '3.xlsx': one, '4.xlsx': one })))).rejects.toThrow('b.zip unpacks to more than 256 MB');
    expect(warn).toHaveBeenCalledTimes(1);
    warn.mockRestore();
  });

  it('reads text of one repeated sign as fast as any other', async () => {
    const many = (text: string) => text.repeat(200_000 / text.length);
    expect(await processorTime(() => {
      for (const text of ['\n', '[', '[a](', '[a](b', '1.\n']) new MarkdownReader().parse(many(text));
      for (const text of ['<title ', '<td></td>']) new HTMLReader().parse(`${many(text)}x`);
    })).toBeLessThan(5000);
    expect(new MarkdownReader().parse('[[a](b) [c]() [d](e)\n\n- f\n\n1. g')).toMatchObject({ content: '[a [c]() d\nf\ng', metadata: { links: ['b', 'e'] } });
  });

  it('leaves out a link to a file outside of the folder', async () => {
    const root = path.join(dir, 'docs');
    fs.mkdirSync(root);
    write('other.txt', 'other'); write('docs/a.txt', 'a');
    fs.symlinkSync('a.txt', path.join(root, 'b.txt'));
    fs.symlinkSync('../other.txt', path.join(root, 'c.txt'));
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    expect((await listFiles(root)).map((file) => path.basename(file)).sort()).toEqual(['a.txt', 'b.txt']);
    expect(warn).toHaveBeenCalledWith(expect.stringMatching(/c\.txt: it is a link to a file outside/));
    warn.mockRestore();
  });

  it('leaves files of keys out of a folder, unless one is given by its own path', async () => {
    const root = path.join(dir, 'app');
    fs.mkdirSync(root);
    write('app/a.txt', 'Refunds take 14 days'); write('app/.env', 'TOKEN=abc'); write('app/server.pem', 'KEY'); write('app/credentials.json', '{}');
    fs.symlinkSync('.env', path.join(root, 'b.txt'));
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    expect((await listFiles(root)).map((file) => path.basename(file))).toEqual(['a.txt']);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledWith(expect.stringMatching(/Skipped .* and 3 more: such files can hold keys/));
    const knowledge = new Knowledge();
    await knowledge.add(root);
    await knowledge.index(root);
    expect(knowledge.getAll().results.map(({ text }) => text)).not.toContain('{}');
    await knowledge.add(path.join(root, 'credentials.json'));
    expect(knowledge.getAll().results.map(({ text }) => text)).toContain('{}');
    warn.mockRestore();
  });

  it('decodes files that are not UTF-8', async () => {
    expect(await readFileText(write('win.txt', Buffer.from('Caf\u00e9 5\u00a3', 'latin1')))).toBe('Café 5£');
    expect(await readFileText(write('wide.csv', Buffer.from('\ufeffMüller,3', 'utf16le')))).toBe('Müller,3');
    expect(await readFileText(write('plain.md', '\ufeff# Grüße'))).toBe('# Grüße');
  });

  it('keeps the lines, table cells and special characters of a web page, and only its visible text', () => {
    const { title, content, metadata } = new HTMLReader().parse(`<!DOCTYPE html><html><head><title>Tom &amp; Co</title>
      <style>p{}</style><script>var a = "<p>no</p>"</script></head><body><!-- <p>no</p> --><h1>Prices</h1>
      <p>Caf&eacute; &#8364;5&nbsp;<b>only</b>, a &lt; b</p><ul><li>One</li><li>Two</li></ul>
      <table><tr><th>City</th><th>Limit</th></tr><tr><td>Oslo</td><td>95</td></tr></table>
      <a href='/a?b=1&amp;c=2'>Link</a><noscript>Turn on JavaScript</noscript></body></html>`);
    expect(title).toBe('Tom & Co');
    expect(content).toBe('Tom & Co\n\nPrices\n\nCafé €5 only, a < b\n\nOne\nTwo\n\nCity | Limit\nOslo | 95\n\nLink');
    expect(metadata.links).toEqual(['/a?b=1&c=2']);
  });
});

describe('text of PDF files, with either version of pdf-parse', () => {
  const read = async (main: () => unknown, lib?: () => unknown) => {
    jest.resetModules();
    jest.doMock('pdf-parse', main, { virtual: true });
    jest.doMock('pdf-parse/lib/pdf-parse.js', lib ?? (() => { throw new Error('not exported'); }), { virtual: true });
    const { PDFReader } = await import('../../../src/knowledge/readers');
    return new PDFReader().parseBuffer(Buffer.from('%PDF'), 'a.pdf');
  };
  afterAll(() => { jest.dontMock('pdf-parse'); jest.dontMock('pdf-parse/lib/pdf-parse.js'); });

  it('calls the function of version 1, not its main file, which fails as an ES module', async () => {
    const parsed = await read(() => { throw new Error('ENOENT ./test/data'); }, () => async (data: Uint8Array) =>
      ({ text: `${data.length} bytes`, numpages: 2 }));
    expect(parsed).toMatchObject({ content: '4 bytes', metadata: { pageCount: 2 } });
  });

  it('uses the class of version 2 and closes it', async () => {
    const destroy = jest.fn();
    const parsed = await read(() => ({
      PDFParse: class {
        constructor(private readonly options: { data: Uint8Array }) {}
        getText = async (options: object) => ({ text: JSON.stringify(options), total: this.options.data.length });
        destroy = destroy;
      },
    }));
    expect(parsed).toMatchObject({ content: '{"pageJoiner":""}', metadata: { pageCount: 4 } });
    expect(destroy).toHaveBeenCalledTimes(1);
  });
});
