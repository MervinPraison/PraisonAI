/**
 * Skills on an Agent. The system prompt lists each skill by name and
 * description only; the model reads the instructions with `read_skill_file`
 * when a task needs them, as in Python (`skills/prompt.py`).
 */
import * as fs from 'fs';
import * as path from 'path';
import { tool } from '../tools/decorator';
import { runProcess } from '../tools/local/run-process';
import { splitCommand } from '../tools/local/shell';
import { decode, fields } from '../tools/local/workspace';
import { buildChildEnv } from '../utils/child-env';
import { pythonProgram } from '../utils/python-program';
import { resolveWorkspacePath } from '../utils/safe-path';
import { SkillManager, type Skill, type SkillDiscoveryOptions, type SkillsInput } from './index';

const MAX_FILE_BYTES = 200_000;

const enabled = (name: string) => /^(1|true|yes|on)$/i.test(process.env[name] ?? '');

/** The skills an Agent was given. `explicit`: named one by one, or in a folder that was named. */
async function collect(input: SkillsInput, warn: (message: string) => void): Promise<{ skills: Skill[]; manager: SkillManager; explicit: boolean }> {
  if (typeof input === 'object' && 'discover' in input) {
    await input.discover();
    return { skills: input.list(), manager: input, explicit: false };
  }
  if (typeof input === 'object' && !Array.isArray(input) && !('instructions' in input)) {
    const manager = new SkillManager(input as SkillDiscoveryOptions);
    await manager.discover();
    return { skills: manager.list(), manager, explicit: false };
  }

  const folders: string[] = [];
  const names: string[] = [];
  const own = new Map<string, Skill>();
  const loader = new SkillManager({ includeProject: false, includeUser: false });
  for (const entry of [input].flat() as Array<string | Skill>) {
    if (typeof entry !== 'string') own.set(entry.metadata.name, entry);
    else if (fs.existsSync(path.join(entry, 'SKILL.md'))) {
      const skill = await loader.loadSkill(path.join(entry, 'SKILL.md'));
      own.set(skill.metadata.name, skill);
    } else if (fs.statSync(entry, { throwIfNoEntry: false })?.isDirectory()) folders.push(entry);
    else names.push(entry);
  }
  for (const folder of folders) {
    const manager = new SkillManager({ paths: [folder], includeProject: false, includeUser: false });
    for (const skill of await manager.discover()) if (!own.has(skill.metadata.name)) own.set(skill.metadata.name, skill);
  }
  if (names.some((name) => !own.has(name))) {
    const known = new SkillManager();
    await known.discover();
    for (const name of names) {
      const skill = own.get(name) ?? known.get(name);
      if (skill) own.set(name, skill);
      else warn(`Skill "${name}" was not found: it is neither a folder nor the name of an installed skill.`);
    }
  }
  const manager = new SkillManager({ includeProject: false, includeUser: false });
  for (const skill of own.values()) manager.register(skill);
  return { skills: manager.list(), manager, explicit: true };
}

function filesOf(folder: string): string[] {
  const found: string[] = [];
  const visit = (relative: string, depth: number) => {
    for (const entry of fs.readdirSync(path.join(folder, relative), { withFileTypes: true })) {
      if (entry.name.startsWith('.') || entry.name === 'node_modules' || found.length >= 100) continue;
      const name = relative ? `${relative}/${entry.name}` : entry.name;
      if (entry.isDirectory()) {
        if (depth < 4) visit(name, depth + 1);
      } else if (entry.isFile() && !/^skill\.md$/i.test(name)) found.push(name);
    }
  };
  visit('', 0);
  return found.sort();
}

/** What the model reads: the instructions of a skill, or one of the files next to them. */
function readSkillFile(skill: Skill, file: string): string {
  const main = /^(\.\/)?skill\.md$/i.test(file);
  if (main) {
    const files = skill.path && fs.existsSync(skill.path) ? filesOf(skill.path) : [];
    return [
      skill.instructions,
      ...(files.length > 0 ? [`\nFiles of this skill, to read with read_skill_file:\n${files.map((name) => `- ${name}`).join('\n')}`] : []),
    ].join('\n');
  }
  if (!skill.path) throw new Error(`The skill "${skill.metadata.name}" has no files besides its instructions`);
  const target = resolveWorkspacePath(skill.path, file);
  const stat = fs.statSync(target, { throwIfNoEntry: false });
  if (!stat?.isFile()) throw new Error(`File not found in the skill "${skill.metadata.name}": ${file}`);
  const text = stat.size <= MAX_FILE_BYTES ? decode(fs.readFileSync(target))?.text : undefined;
  if (text === undefined) throw new Error(`${file} is not a text file, or is larger than ${MAX_FILE_BYTES} bytes`);
  return text;
}

/** Read on use: a web page that only imports this file has no `process`. */
const interpreters = (): Record<string, string> => ({
  '.py': pythonProgram(),
  '.sh': 'bash',
  '.js': process.execPath,
  '.mjs': process.execPath,
  '.cjs': process.execPath,
});

function skillTools(skills: Skill[], withScripts: boolean) {
  const find = (name: string): Skill => {
    const skill = skills.find((one) => one.metadata.name === name);
    if (!skill) throw new Error(`There is no skill "${name}". Available: ${skills.map((one) => one.metadata.name).join(', ')}`);
    return skill;
  };
  const skill_name: [string, string] = ['string', 'Name of the skill'];
  const read = tool({
    name: 'read_skill_file',
    category: 'skills',
    restartSafe: true,
    description: 'Read the instructions of a skill, or another file that belongs to it.',
    parameters: fields({ skill_name, 'file_path?': ['string', 'File inside the skill. Default: SKILL.md, its instructions'] }),
    execute: ({ skill_name, file_path = 'SKILL.md' }: { skill_name: string; file_path?: string }) => readSkillFile(find(skill_name), file_path),
  });
  if (!withScripts) return [read];

  const run = tool({
    name: 'run_skill_script',
    category: 'skills',
    approval: 'critical',
    description: 'Run a script that belongs to a skill, in the working folder, and return its output.',
    parameters: fields({
      skill_name,
      script_path: ['string', 'The script inside the skill, such as scripts/report.py'],
      'args?': ['string', 'Arguments for the script'],
      'timeout?': ['number', 'Seconds before it is stopped. Default: 60, at most 600'],
    }),
    execute: async ({ skill_name, script_path, args = '', timeout = 60 }:
      { skill_name: string; script_path: string; args?: string; timeout?: number }, context) => {
      const skill = find(skill_name);
      if (!skill.path) throw new Error(`The skill "${skill_name}" has no scripts`);
      const script = resolveWorkspacePath(skill.path, script_path);
      if (!fs.statSync(script, { throwIfNoEntry: false })?.isFile()) throw new Error(`Script not found in the skill "${skill_name}": ${script_path}`);
      const interpreter = interpreters()[path.extname(script).toLowerCase()];
      const given = args.trim() ? splitCommand(args, buildChildEnv()) : [];
      const seconds = Math.min(600, timeout > 0 ? timeout : 60);
      const [program, ...rest] = [...(interpreter ? [interpreter] : []), script, ...given];
      const { stdout, stderr, exitCode, stopped } = await runProcess(program, rest, { cwd: process.cwd(), timeoutMs: seconds * 1000, signal: context?.signal });
      return [
        stdout,
        ...(stderr ? [`Stderr: ${stderr}`] : []),
        ...(stopped ? [`Stopped: ${stopped === 'timeout' ? `it took longer than ${seconds} seconds` : 'the run was cancelled'}`] : []),
        ...(exitCode ? [`Exit code: ${exitCode}`] : []),
      ].filter(Boolean).join('\n') || 'The script ended without output.';
    },
  });
  return [read, run];
}

/**
 * The part of the system prompt, and the tools, for `skills`. Scripts can be run
 * only when PRAISONAI_ENABLE_SKILL_TOOLS=1, or when a skill that you named lists
 * `run_skill_script` in its `allowed-tools`. With PRAISONAI_DISABLE_SKILL_TOOLS=1
 * there are no tools, so every instruction goes into the prompt.
 */
export async function loadAgentSkills(input: SkillsInput, warn: (message: string) => void = console.warn) {
  const { skills: all, manager, explicit } = await collect(input, warn);
  const skills = all.filter((skill) => !skill.metadata.disableModelInvocation);
  if (skills.length === 0) return { prompt: '', tools: [] };
  const names = skills.map((skill) => skill.metadata.name);
  if (enabled('PRAISONAI_DISABLE_SKILL_TOOLS')) return { prompt: manager.generatePrompt(names), tools: [] };
  const withScripts = enabled('PRAISONAI_ENABLE_SKILL_TOOLS')
    || (explicit && skills.some((skill) => skill.metadata.allowedTools?.includes('run_skill_script')));
  return { prompt: manager.toPrompt(names), tools: skillTools(skills, withScripts) };
}
