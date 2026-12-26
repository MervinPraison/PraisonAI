/**
 * YAML frontmatter parsing for SKILL.md files.
 *
 * Python parity with praisonaiagents/skills/parser.py.
 */

import * as fs from 'fs';
import * as path from 'path';

/**
 * Raised when SKILL.md parsing fails.
 *
 * Python: praisonaiagents/skills/models.py:9 `ParseError`.
 */
export class ParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ParseError';
  }
}

/**
 * Find the SKILL.md file in a skill directory.
 * Prefers SKILL.md (uppercase) but accepts skill.md (lowercase).
 *
 * Python: praisonaiagents/skills/parser.py:15 `find_skill_md(skill_dir)`.
 *
 * @param skillDir Path to the skill directory
 * @returns Path to the SKILL.md file, or undefined if not found
 */
export function findSkillMd(skillDir: string): string | undefined {
  for (const name of ['SKILL.md', 'skill.md']) {
    const candidate = path.join(skillDir, name);
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return undefined;
}

/** Whether a value may go on in the indented lines below it, and whether their line breaks stay. */
const BLOCK = /^([|>])[+-]?\d?\s*$/;

/**
 * Minimal YAML frontmatter parser: `key: value` pairs, text over several lines
 * (`|`, `>` or plain), lists, and a one-level nested `metadata:` mapping. Values
 * are kept as strings; surrounding quotes are stripped.
 */
export function parseYamlFrontmatter(yaml: string): Record<string, any> {
  const result: Record<string, any> = {};
  const unquote = (value: string) => value.trim().replace(/^["']|["']$/g, '');
  const lines = yaml.split(/\r?\n/);

  for (let i = 0; i < lines.length; i++) {
    const match = lines[i].match(/^([^\s#][^\s:]*):(?:\s+(.*))?$/) ?? lines[i].match(/^([^\s#]\S*):\s*(.*)$/);
    if (!match) continue;
    const [, key, value = ''] = match;
    // Everything indented below the key, and list items, belong to it.
    const below: string[] = [];
    while (i + 1 < lines.length && (/^\s+\S/.test(lines[i + 1]) || /^- /.test(lines[i + 1]) || (!lines[i + 1].trim() && below.length > 0))) below.push(lines[++i]);
    while (below.length > 0 && !below[below.length - 1].trim()) below.pop();

    const block = BLOCK.exec(value);
    if (key === 'metadata' && !value) {
      const nested: Record<string, string> = {};
      for (const line of below) {
        const pair = line.match(/^\s+([\w.-]+):\s*(.*)$/);
        if (pair) nested[pair[1]] = unquote(pair[2]);
      }
      result.metadata = nested;
    } else if (block) {
      const indent = Math.min(...below.filter((line) => line.trim()).map((line) => line.search(/\S/)));
      const text = below.map((line) => line.slice(indent));
      result[key] = block[1] === '|'
        ? text.join('\n')
        : text.reduce((all, line) => (!line ? `${all}\n` : !all || all.endsWith('\n') ? all + line : `${all} ${line}`), '');
    } else if (!value && below.length > 0 && below.every((line) => !line.trim() || /^\s*- /.test(line))) {
      result[key] = below.filter((line) => line.trim()).map((line) => unquote(line.replace(/^\s*- /, '')));
    } else if (/^\[.*\]$/.test(value.trim())) {
      result[key] = value.trim().slice(1, -1).split(',').map(unquote).filter(Boolean);
    } else {
      result[key] = unquote([value, ...below.map((line) => line.trim())].filter(Boolean).join(' '));
    }
  }

  return result;
}

/**
 * Parse YAML frontmatter from SKILL.md content.
 *
 * Python: praisonaiagents/skills/parser.py:33 `parse_frontmatter(content)`.
 *
 * @param content Raw content of the SKILL.md file
 * @returns `{ metadata, body }` — the parsed frontmatter mapping and the
 *   trimmed markdown body
 * @throws {ParseError} If frontmatter is missing or not properly closed
 */
export function parseFrontmatter(content: string): { metadata: Record<string, any>; body: string } {
  content = content.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');
  if (!content.startsWith('---')) {
    throw new ParseError('SKILL.md must start with YAML frontmatter (---)');
  }

  // Python: content.split("---", 2) — at most two splits, three parts.
  const first = content.indexOf('---');
  const second = content.indexOf('---', first + 3);
  if (second === -1) {
    throw new ParseError('SKILL.md frontmatter not properly closed with ---');
  }

  const frontmatterStr = content.slice(first + 3, second);
  const body = content.slice(second + 3).trim();

  let metadata: Record<string, any>;
  try {
    metadata = parseYamlFrontmatter(frontmatterStr);
  } catch (e) {
    throw new ParseError(`Invalid YAML in frontmatter: ${(e as Error).message}`);
  }

  if (metadata === null || typeof metadata !== 'object' || Array.isArray(metadata)) {
    throw new ParseError('SKILL.md frontmatter must be a YAML mapping');
  }

  return { metadata, body };
}
