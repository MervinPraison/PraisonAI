/** `skills` on an Agent: listed in the prompt, read by the model when it needs one. */
import { startModelServer } from '../../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../../src/agent';
import { ApprovalManager } from '../../../../src/ai/tool-approval';
import { SkillManager, createSkillManager, parseSkillFile } from '../../../../src/skills';

const before = process.cwd();
const FLAGS = ['PRAISONAI_ENABLE_SKILL_TOOLS', 'PRAISONAI_DISABLE_SKILL_TOOLS', 'PRAISONAI_HOME'];
let root: string;
const skill = (name: string, text = `Steps of ${name}.`, extra = '', folder = 'skills') => {
  const dir = path.join(root, folder, name);
  fs.mkdirSync(path.join(dir, 'scripts'), { recursive: true });
  fs.writeFileSync(path.join(dir, 'SKILL.md'), `---\nname: ${name}\ndescription: About ${name}\n${extra}---\n${text}\n`);
  return dir;
};

beforeEach(() => {
  root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'skills-')));
  process.chdir(root);
  FLAGS.forEach((flag) => delete process.env[flag]);
  process.env.PRAISONAI_HOME = path.join(root, 'home');
});
afterEach(() => {
  process.chdir(before);
  FLAGS.forEach((flag) => delete process.env[flag]);
  fs.rmSync(root, { recursive: true, force: true });
});

async function run(skills: any, calls: Array<{ name: string; args: object }> = [], options: object = {}) {
  const server = await startModelServer([...(calls.length ? [{ tools: calls }] : []), { text: 'done' }]);
  try {
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, skills, ...options } as any);
    await agent.chat('go');
    const body = server.requests[0].body as any;
    return {
      prompt: JSON.stringify(body.messages),
      offered: (body.tools ?? []).map((one: any) => one.function.name),
      told: (server.requests[1]?.toolMessages ?? []).map((message: any) => message.content as string),
    };
  } finally {
    await server.close();
  }
}

it('lists skills by name and description, and the model reads the one it needs', async () => {
  const dir = skill('cook', 'Preheat the oven.');
  skill('paint');
  fs.writeFileSync(path.join(dir, 'times.md'), 'Bread: 40 min');
  fs.writeFileSync(path.join(root, 'secret.txt'), 'secret');
  fs.symlinkSync(path.join(root, 'secret.txt'), path.join(dir, 'link.txt'));
  const read = (args: object) => ({ name: 'read_skill_file', args });
  const { prompt, offered, told } = await run('./skills', [
    read({ skill_name: 'cook' }), read({ skill_name: 'cook', file_path: 'times.md' }), read({ skill_name: 'cook', file_path: '../../secret.txt' }),
    read({ skill_name: 'cook', file_path: 'link.txt' }), read({ skill_name: 'nope' }),
  ]);
  expect(prompt).toContain('<name>cook</name>');
  expect(prompt).toContain('About paint');
  expect(prompt).not.toContain('Preheat the oven');
  expect(offered).toEqual(['read_skill_file']);
  expect(told[0]).toBe('Preheat the oven.\n\nFiles of this skill, to read with read_skill_file:\n- times.md');
  expect(told[1]).toBe('Bread: 40 min');
  expect(told[2] + told[3]).not.toContain('secret\n');
  expect(told[2]).toContain('outside');
  expect(told[3]).toContain('outside');
  expect(told[4]).toContain('Available: cook, paint');
});

it('accepts a folder of one skill, names, loaded skills and a manager', async () => {
  const one = skill('one');
  skill('two');
  skill('three', undefined, '', '.praisonai/skills');
  const manager = createSkillManager({ paths: ['./skills'], includeProject: false, includeUser: false });
  await manager.discover();
  const names = async (input: any) => [...(await run(input)).prompt.matchAll(/<name>(\w+)<\/name>/g)].map((match) => match[1]).sort();
  expect(await names([one])).toEqual(['one']);
  expect(await names('./skills')).toEqual(['one', 'two']); // Only what was asked for, not also the project's.
  expect(await names(['three'])).toEqual(['three']);
  expect(await names(manager.list(['two']))).toEqual(['two']);
  expect(await names([await manager.loadSkill('./skills/one/SKILL.md')])).toEqual(['one']);
  expect(await names(manager)).toEqual(['one', 'two']);
  expect(await names({ paths: ['./skills'] })).toEqual(['one', 'three', 'two']);
});

it('says when a skill does not exist, and offers no tool then', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  try {
    const { offered, prompt } = await run(['typo']);
    expect(offered).toEqual([]);
    expect(prompt).not.toContain('available_skills');
    expect(warn.mock.calls.flat().join(' ')).toContain('Skill "typo" was not found');
  } finally {
    warn.mockRestore();
  }
});

it('hides a skill with disable-model-invocation', async () => {
  skill('open');
  skill('hidden', undefined, 'disable-model-invocation: true\n');
  const { prompt } = await run('./skills');
  expect(prompt).toContain('<name>open</name>');
  expect(prompt).not.toContain('hidden');
});

it('runs a script only when a named skill asks for it, and only with approval', async () => {
  skill('plain');
  expect((await run('./skills')).offered).toEqual(['read_skill_file']);
  const dir = skill('report', undefined, 'allowed-tools:\n  - Read\n  - run_skill_script\n');
  fs.writeFileSync(path.join(dir, 'scripts/say.js'), 'console.log(process.argv[2], process.cwd())');
  const call = [{ name: 'run_skill_script', args: { skill_name: 'report', script_path: 'scripts/say.js', args: '"a b"' } }];
  const refused = await run('./skills', call);
  expect(refused.offered).toEqual(['read_skill_file', 'run_skill_script']);
  expect(refused.told[0]).toMatch(/denied/);
  const yes = new ApprovalManager();
  yes.addAutoApprove('run_skill_script');
  expect((await run('./skills', call, { approval: yes })).told[0]).toBe(`a b ${root}\n`);
  // A manager looks in places nobody named, so such a skill cannot switch it on by itself.
  expect((await run(new SkillManager({ paths: ['./skills'] }))).offered).toEqual(['read_skill_file']);
  process.env.PRAISONAI_ENABLE_SKILL_TOOLS = '1';
  expect((await run(new SkillManager({ paths: ['./skills'] }))).offered).toContain('run_skill_script');
});

it('without skill tools the whole text is in the prompt', async () => {
  skill('cook', 'Preheat the oven.');
  process.env.PRAISONAI_DISABLE_SKILL_TOOLS = '1';
  const { offered, prompt } = await run('./skills');
  expect(offered).toEqual([]);
  expect(prompt).toContain('Preheat the oven.');
});

it('attaches the tool once when two first turns run together', async () => {
  skill('cook');
  const server = await startModelServer([{ text: 'a' }, { text: 'b' }]);
  try {
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, skills: './skills' } as any);
    await Promise.all([agent.chat('1'), agent.chat('2')]);
    expect((agent as any).tools).toHaveLength(1);
  } finally {
    await server.close();
  }
});

describe('SKILL.md', () => {
  it('Windows line ends, text over several lines, and lists', () => {
    const { metadata, instructions } = parseSkillFile([
      '---', 'name: x', 'description: >-', '  Several', '  lines: here', '', '  and more', 'license: "MIT"', '# a comment', 'allowed-tools: [Read, Grep]',
      'metadata:', '  author: me', '  short-note: "n"', 'compatibility: one', '  two', '---', 'Body', '---', 'end',
    ].join('\r\n'));
    expect(metadata).toMatchObject({
      name: 'x', description: 'Several lines: here\nand more', license: 'MIT', allowedTools: ['Read', 'Grep'],
      metadata: { author: 'me', 'short-note': 'n' }, compatibility: 'one two',
    });
    expect(instructions).toBe('Body\n---\nend');
  });

  it('the skill found first wins: your own path, then the project', async () => {
    skill('same', 'mine', '', 'skills');
    skill('same', 'project', '', '.praisonai/skills');
    const manager = createSkillManager({ paths: ['./skills'] });
    await manager.discover();
    expect(manager.get('same')!.instructions).toBe('mine');
  });
});

it('takes the config of Python: the folder of one skill, folders of skills, and no search elsewhere', async () => {
  const cook = skill('cook');
  skill('paint', undefined, '', 'more');
  skill('installed', undefined, '', '.praisonai/skills');
  const { prompt } = await run({ paths: [cook], dirs: ['./more'], autoDiscover: false });
  expect(prompt.match(/<name>\w+/g)).toEqual(['<name>cook', '<name>paint']);
  expect((await run({ dirs: ['./more'] })).prompt).toContain('<name>installed');
});
