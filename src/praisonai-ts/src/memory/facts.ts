/**
 * Facts a user states about themselves, found with patterns and no model call.
 * Port of Python's `memory/auto_memory.py` (`AutoMemoryExtractor`).
 */
import type { MemoryStoreLike } from './source';

export type FactType = 'name' | 'preference' | 'role' | 'location' | 'project' | 'technology';

export interface ExtractedFact {
  type: FactType | string;
  content: string;
  /** 0 to 1. */
  importance: number;
  source?: string;
}

const IMPORTANCE: Record<FactType, number> = { name: 0.95, preference: 0.7, role: 0.85, location: 0.6, project: 0.75, technology: 0.7 };

/** `text` in either case, inside a pattern where case matters elsewhere. */
const anyCase = (text: string): string => text.replace(/[a-z]/g, (c) => `[${c}${c.toUpperCase()}]`);

// A name or a place is told from other words by its capital letter.
const CAPITALIZED = '[A-ZÀ-ÖØ-Þ]\\p{L}+';
/** "Call me ASAP" and "call me Monday" ask for a call, and "in Berlin on Mon." ends after Berlin. */
const NOT_A_NAME = `(?!(?:${anyCase('asap')}|(?:${['mon', 'tue', 'tues', 'wed', 'wednes', 'thu', 'thur', 'thurs', 'fri', 'sat', 'satur', 'sun'].map(anyCase).join('|')})(?:${anyCase('day')}[sS]?)?)(?!\\p{L}))`;
/** "New York", and also "Rio de Janeiro", "Bradford on Avon" or "Baden-Baden". */
const PLACE = `${CAPITALIZED}(?:[\\s-](?:(?:am|da|de|del|di|do|of|on|upon)[\\s-])?${NOT_A_NAME}${CAPITALIZED})*`;
/** Before a word: \b knows no letter outside a to z. */
const START = '(?<![\\p{L}\\p{N}_])';

/**
 * `head [word] [optional] <text up to a period or the end>`. Text that reaches a
 * line break instead is no fact. The match then runs up to there with an empty
 * group, which is skipped, so a long line is read only once.
 */
function toPeriod(head: string, word = '', optional = ''): string {
  const next = word || optional;
  const follows = next ? `(?:[^\\S\\n]+(?:${next}))?` : '';
  const middle = word ? `(?:${word})\\s+(?!\\s)` : '';
  const skipped = optional ? `(?:(?:${optional})\\s*(?!\\s)|(?!(?:${optional})[^\\S\\n]+(?:\\.|$)))` : '';
  return `${head}\\s+(?!\\s)${middle}(?:${skipped}(.+?)(?:\\.|$)|.*?(?=\\n|${head}${follows}[^\\S\\n]*\\n))`;
}

const PATTERNS: Record<FactType, string[]> = {
  // Not "I'm ...": "I'm Maria" looks the same as "I'm Senior".
  name: [
    `${START}${anyCase('my name is')}\\s+(${CAPITALIZED})`,
    `${START}${anyCase('call me')}\\s+${NOT_A_NAME}(${CAPITALIZED})`,
    // Not "file name: Dockerfile".
    `(?<!\\w\\s)${START}(?:${anyCase('my ')})?${anyCase('name')}:\\s*(${CAPITALIZED})`,
  ],
  preference: [toPeriod('i (?:prefer|like|love|enjoy|use)'), toPeriod('(?:my favorite|i always use)')],
  role: [
    `i (?:am|work as|'m)\\s+(?:a|an)\\s+(?!\\s)(?:([a-z\\s]+?)(?:\\.|,|$)|[a-z\\s]*?(?=i 'm|[^a-z\\s]))`,
    toPeriod('(?:my job|my role|i do)', '', 'is|as'),
  ],
  // Not "I work in ...": that can be IT as well as Berlin.
  location: [
    `${START}(?:${anyCase('i live ')}(?:${anyCase('in')}|${anyCase('at')})|[iI](?:${anyCase(' am')}|'[mM])\\s(?:${anyCase('from')}|(?:${anyCase('based')}|${anyCase('located')}) (?:${anyCase('in')}|${anyCase('at')})))(?:\\s+the)?\\s+(${PLACE})`,
  ],
  project: [
    toPeriod('(?:working on|building|developing|creating)', '', 'a|an|the'),
    toPeriod('(?:my project|the project)', '', 'is|called'),
  ],
  technology: [
    '(?:using|use|prefer)\\s+(Python|JavaScript|TypeScript|Go|Rust|Java|C\\+\\+|Ruby|PHP)',
    toPeriod('(?:framework|library|tool)s?', 'like|such as|including'),
  ],
};

/** A message without any of these states no fact. */
const HINTS = ['my name', 'call me', 'i am', "i'm", 'i prefer', 'i like', 'i love', 'i enjoy', 'i use', 'i work', 'i live',
  'my role', 'my job', 'working on', 'building', 'my project', 'favorite', 'always use'];

let compiled: Array<[FactType, RegExp[]]> | undefined;
const patterns = () => (compiled ??= (Object.entries(PATTERNS) as Array<[FactType, string[]]>).map(([type, list]) =>
  [type, list.map((source) => new RegExp(source, type === 'name' || type === 'location' ? 'gu' : 'giu'))]));

export interface FactExtractorOptions {
  /** Leave out types that count less. Default 0.5. */
  minImportance?: number;
  /** Ask a model as well: the prompt goes in, a JSON array comes out. Default: patterns only. */
  llm?: (prompt: string) => Promise<string>;
}

/** Finds what is worth remembering in a message (Python `AutoMemoryExtractor`). */
export class AutoMemoryExtractor {
  private readonly least: number;
  private readonly llm?: (prompt: string) => Promise<string>;

  constructor(options: FactExtractorOptions = {}) {
    this.least = options.minImportance ?? 0.5;
    this.llm = options.llm;
  }

  /** Quick check before the patterns run. */
  shouldRemember(text: string): boolean {
    const lower = text.replace(/’/g, "'").toLowerCase();
    return HINTS.some((hint) => lower.includes(hint));
  }

  async extract(text: string): Promise<ExtractedFact[]> {
    const facts = extractFacts(text, this.least);
    if (this.llm && text.length > 50) {
      for (const fact of await this.ask(text)) {
        if (fact.importance >= this.least && !facts.some(({ content }) => content.toLowerCase() === fact.content.toLowerCase())) facts.push(fact);
      }
    }
    return facts;
  }

  private async ask(text: string): Promise<ExtractedFact[]> {
    const answer = await this.llm!(`Extract important facts from this text that should be remembered.
Return a JSON array of objects with: type (name/preference/role/location/project/technology), content, importance (0.0-1.0).
Only extract clear, specific facts. Be concise.

Text: ${text.slice(0, 1500)}

JSON array (no markdown, just the array):`);
    try {
      const found = JSON.parse(answer.slice(answer.indexOf('['), answer.lastIndexOf(']') + 1));
      return (Array.isArray(found) ? found : []).filter((fact) => typeof fact?.content === 'string' && fact.content.trim())
        .map((fact) => ({ type: String(fact.type ?? 'fact'), content: fact.content.trim(), importance: Number(fact.importance ?? 0), source: 'llm' }));
    } catch {
      return []; // the model answered something else
    }
  }
}

/** The facts in `text`, each once. */
export function extractFacts(text: string, minImportance = 0.5): ExtractedFact[] {
  const plain = text.replace(/’/g, "'").trim();
  const facts = new Map<string, ExtractedFact>();
  for (const [type, list] of patterns()) {
    if (IMPORTANCE[type] < minImportance) continue;
    for (const pattern of list) {
      for (const match of plain.matchAll(pattern)) {
        const content = (match[1] ?? '').trim();
        const key = content.toLowerCase();
        if (content.length < 2 || content.length > 200 || facts.has(key)) continue;
        facts.set(key, { type, content, importance: IMPORTANCE[type], source: 'pattern' });
      }
    }
  }
  return [...facts.values()];
}

/**
 * Save the facts a user stated, each as its own entry. A fact that is there
 * already is not saved again. Returns what was found.
 */
export async function rememberFacts(
  store: MemoryStoreLike, message: string, metadata: Record<string, any> = {}, extractor = new AutoMemoryExtractor({ minImportance: 0.6 }),
): Promise<ExtractedFact[]> {
  if (!extractor.shouldRemember(message)) return [];
  const facts = await extractor.extract(message);
  for (const { type, content, importance } of facts) {
    const text = `User's ${type}: ${content}`;
    const known = await store.search(text, 10);
    const same = known.some(({ entry }) => entry.content === text && (metadata.user_id === undefined || entry.metadata?.user_id === metadata.user_id));
    if (!same) await store.add(text, 'user', { ...metadata, type, importance, source: 'auto_memory' });
  }
  return facts;
}
