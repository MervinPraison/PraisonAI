/**
 * scripts/check-doc-samples.mjs on pages for a small package, so that no build is needed.
 * CI runs it on the real package and the real documentation.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const ROOT = path.resolve(__dirname, '..', '..', '..');
const SCRIPT = path.join(ROOT, 'scripts', 'check-doc-samples.mjs');

const TYPES = `export interface AgentOptions { instructions?: string; onStep?: (step: { text: string }) => void }
export declare class Agent { constructor(options: AgentOptions); start(prompt: string): Promise<string> }
`;

describe('check-doc-samples', () => {
  const app = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'praison-docs-')));
  const write = (file: string, text: string): string => {
    const full = path.join(app, file);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, text);
    return full;
  };
  /** Runs the script in the folder of the pages: exit code, lines, errors. */
  const check = (pages: string, pkg = 'package'): { code: number | null; lines: string[]; error: string } => {
    const run = spawnSync(process.execPath, [SCRIPT, path.join(app, pkg), pages], { cwd: app, encoding: 'utf8' });
    return { code: run.status, lines: run.stdout.trim().split('\n').map((line) => line.replace(/\\/g, '/')), error: run.stderr.trim() };
  };
  const page = (...samples: string[]): string => samples.join('\n\n');
  const sample = (code: string, fence = '```ts'): string => `${fence}\n${code}\n\`\`\``;

  beforeAll(() => {
    write('package/package.json', JSON.stringify({
      name: 'praisonai',
      exports: { '.': { types: './dist/index.d.ts' }, './core': { types: './dist/core.d.ts' } },
    }));
    write('package/dist/index.d.ts', TYPES);
    write('package/dist/core.d.ts', "export { Agent } from './index';\n");
    write('package/dist/internal.d.ts', 'export declare const secret: string;\n');
    write('not-built/package.json', '{"name":"praisonai"}');
    fs.mkdirSync(path.join(app, 'package/node_modules/@types'), { recursive: true });
    for (const name of ['typescript', '@types/node']) {
      fs.symlinkSync(fs.realpathSync(path.join(ROOT, 'node_modules', name)), path.join(app, 'package/node_modules', name), 'junction');
    }
  });
  afterAll(() => fs.rmSync(app, { recursive: true, force: true }));

  it('names page and line of each sample that a change of the package broke', () => {
    write('broken/agent.mdx', page(
      '# Agent',
      sample("import { Agent } from 'praisonai';\n\nnew Agent({ instruction: 'x' });"),
      `<Step>\n    \`\`\`typescript Title\n    import { Agent } from 'praisonai/core';\n    await new Agent({}).begin('Hi');\n    \`\`\`\n</Step>`,
      sample("import { Agnet } from 'praisonai';"),
      sample("import { Agent } from 'praisonai';\nconst answer: number = await new Agent({}).start('Hi');"),
      sample("import { secret } from 'praisonai/internal';"),
    ));
    const { code, lines } = check('broken');
    expect(lines.map((line) => line.split(' ').slice(0, 2).join(' '))).toEqual([
      'broken/agent.mdx:6 TS2561', // no option `instruction`
      'broken/agent.mdx:12 TS2339', // no method `begin`
      'broken/agent.mdx:17 TS2724', // no export `Agnet`
      'broken/agent.mdx:22 TS2322', // not a number
      'broken/agent.mdx:26 TS2307', // not in `exports`
      '5 samples',
    ]);
    expect(lines[5]).toBe('5 samples in 1 pages, 5 do not compile');
    expect(code).toBe(1);
  });

  it("says nothing about packages that only the reader's app has", () => {
    write('server/express.mdx', page(
      sample("import express from 'express';\nimport { Agent } from 'praisonai';\nexpress().post('/', async (req, res) => res.json(await new Agent({}).start(req.body.text)));"),
      sample("import { useState } from 'react';\nimport { Agent } from 'praisonai';\nexport const Chat = () => <p>{useState(new Agent({}))[0] ? 'a' : 'b'}</p>;", '```tsx'),
    ));
    expect(check('server')).toEqual({ code: 0, lines: ['2 samples in 1 pages, 0 do not compile'], error: '' });
  });

  it('reports a value without a type when no other package can be the reason', () => {
    write('any/page.md', sample("import { Agent } from 'praisonai';\nnew Agent({ onStep: (step) => step.text });\nconst log = (step) => console.log(step);"));
    const { code, lines } = check('any/page.md');
    expect(lines[0]).toMatch(/^any\/page\.md:4 TS7006 /);
    expect([lines.length, code]).toEqual([2, 1]);
  });

  it('leaves out what is no sample, and is not confused by fences', () => {
    write('mixed/page.mdx', page(
      sample("import { Agent } from 'praisonai';\nnew Agent({ wrong: 1 });", '```ts no-check'),
      sample("import { Agent } from 'praisonai';\nnew Agent({ wrong: 1 });", '```javascript'),
      sample("import { Desk } from 'praisonai-desktop';"),
      sample('new Agent({ wrong: 1 });'),
      "````md\n```ts\nimport { wrong } from 'praisonai';\n```\n````",
      "```ts\nimport { Agent } from 'praisonai';\nnew Agent({});", // never closed
    ));
    expect(check('mixed')).toEqual({ code: 0, lines: ['1 samples in 1 pages, 0 do not compile'], error: '' });
  });

  it('has an exit code of its own when nothing was checked', () => {
    write('empty/page.mdx', '# No samples');
    expect(check('empty')).toMatchObject({ code: 2, error: expect.stringContaining('No samples in') });
    expect(check('empty', 'not-built')).toMatchObject({ code: 2, error: expect.stringContaining('is not built') });
    expect(check('missing')).toMatchObject({ code: 2, error: expect.stringContaining('missing') });
  });
});
