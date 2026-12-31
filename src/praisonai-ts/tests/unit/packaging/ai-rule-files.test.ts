/** Legacy IDE rule files point to AGENTS.md rather than duplicating stale guidance. */
import * as fs from 'fs';
import * as path from 'path';

const ROOT = path.resolve(__dirname, '..', '..', '..');
const RULE_FILES = ['.cursorrules', '.windsurfrules'] as const;

describe('legacy AI rule files', () => {
  it('has a canonical AGENTS.md guide in the package root', () => {
    expect(fs.existsSync(path.join(ROOT, 'AGENTS.md'))).toBe(true);
  });

  it.each(RULE_FILES)('%s is a concise pointer to AGENTS.md without stale package references', (file) => {
    const content = fs.readFileSync(path.join(ROOT, file), 'utf8');
    expect(content).toContain('AGENTS.md');
    expect(content).toContain('src/praisonai-ts/AGENTS.md');
    expect(content).toContain('../../AGENTS.md');
    expect(content.length).toBeLessThan(1000);
    expect(content).not.toMatch(/\baisdk\b/i);
    expect(content).not.toMatch(/\blitellm\b/i);
    expect(content).not.toContain('praisonai-python');
  });
});
