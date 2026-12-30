/**
 * Reads the JSON of a structured answer while the model still writes it. Loaded
 * by the first answer that somebody watches.
 *
 * Nothing here is checked against the schema: a field may be missing, cut short or
 * wrong. The schema only says which strings are one of a few words, so that half a
 * word is never given out as one of them.
 *
 * Each piece is read once, and what is given out shares its finished parts with
 * what was given out before, so a long answer costs about as much per piece as a
 * short one.
 */
import { unwrapped, withObjectRoot } from './object-root';

type Json = Record<string, any>;

/** An object or a list that is not closed yet. Its value is never given out itself, only copies of it. */
interface Open {
  value: any;
  isList: boolean;
  /** What a copy costs. */
  cost: number;
  /** Of an object: the name that the next value belongs to. */
  name: string;
  /** Every schema that it may have to fit. */
  schemas: Json[];
  /** Of a list: the same for its items, once there is one. */
  items?: Json[];
}

type Expects = 'start' | 'thoughts' | 'json' | 'first' | 'value' | 'name' | 'colon' | 'next' | 'string' | 'word';

/** Items copied for each character read, at most. With many of them in one place, not every piece gives a new value. */
const COPIES_PER_CHARACTER = 128;
/** What a field of an object costs: about as much as so many items of a list. */
const FIELD = 16;
const PLAIN = /[^"\\\u0000-\u001f]+/y;
const WORD = /[-+.\w]+/y;
const WHOLE_WORD = /^(?:-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null)$/;
const ESCAPES: Record<string, string> = { '"': '"', '\\': '\\', '/': '/', b: '\b', f: '\f', n: '\n', r: '\r', t: '\t' };

/**
 * For one answer: returns what takes its text, piece by piece, and tells `tell` the
 * value so far when there is more of it. Strings may be cut; a number, a name, and a
 * string that `json` holds to a list of values are left out until they are whole.
 * What a model thinks or says before the JSON is passed over, and an answer that
 * begins again gives a new value. A value that was told does not change any more.
 */
export function watchJson(json: Json, tell: (value: unknown) => void): (piece: string) => void {
  const { schema, wrapped } = withObjectRoot(json);
  // A server that does not look at the schema may leave the object around the answer out.
  const roots = wrapped ? [schema, ...Object.values<Json>(schema.properties)] : [schema];
  const reader = new JsonReader(schema, roots, wrapped || !isObjectSchema(schema));
  return (piece) => {
    const found = reader.add(piece);
    if (!found) return;
    // The object around an answer that is none itself, still empty.
    if (wrapped && !Array.isArray(found.value) && !Object.keys(found.value).length) return;
    const value = wrapped ? unwrapped(found.value) : found.value;
    if (mayBe(json.type, value)) tell(value);
  };
}

const isObjectSchema = (schema: Json): boolean => schema?.type === 'object' || Boolean(schema?.properties);

function mayBe(type: unknown, value: unknown): boolean {
  if (type === 'array') return Array.isArray(value);
  if (type === 'object') return typeof value === 'object' && value !== null && !Array.isArray(value);
  return typeof type !== 'string' || typeof value !== 'object' || value === null;
}

class JsonReader {
  private expects: Expects = 'start';
  private readonly open: Open[] = [];
  /** A whole value that was not told yet. */
  private whole?: { value: object };
  /** What was read of a string, a word or a tag. */
  private text = '';
  /** `text` ends in the first half of a character that takes two. Looking at it would cost its whole length. */
  private half = false;
  /** The escape that a string is in. */
  private escape = '';
  private isName = false;
  /** The string has to be one of a few: not told until it is whole. */
  private held = false;
  /** There is more than was told. */
  private changed = false;
  /** What copies of everything in `open` cost, and what they may. */
  private cost = 0;
  private credit = 4000;

  /** `roots`: what the outermost value may have to fit. */
  constructor(private readonly root: Json, private readonly roots: Json[], private readonly mayBeList: boolean) {}

  /** The value so far, if `piece` added to it. */
  add(piece: string): { value: object } | undefined {
    for (let at = 0; at < piece.length;) at = this.read(piece, at);
    this.credit += piece.length * COPIES_PER_CHARACTER;
    const whole = this.whole;
    if (!this.changed || this.cost > this.credit) {
      this.whole = undefined;
      return whole;
    }
    this.changed = false;
    this.whole = undefined;
    return { value: this.copy() };
  }

  /** Reads on from `at`, and returns where it stopped. A character that JSON does not have there ends the attempt and is looked at again. */
  private read(piece: string, at: number): number {
    const char = piece[at];
    switch (this.expects) {
      case 'string':
        return this.readString(piece, at);
      case 'word': {
        const more = matchAt(WORD, piece, at);
        this.text += more;
        return more ? at + more.length : this.endWord(at);
      }
      case 'thoughts': {
        const text = this.text + piece.slice(at);
        const end = text.indexOf('</think');
        if (end >= 0) this.expects = 'json';
        const next = end < 0 ? piece.length : at + end + '</think'.length - this.text.length;
        this.text = end < 0 ? text.slice(-6) : '';
        return next;
      }
      case 'json': {
        const next = /[{[]/g;
        next.lastIndex = at;
        const found = next.exec(piece);
        if (!found) return piece.length;
        if (found[0] === '{' || this.mayBeList) this.begin(found[0] === '[', choicesOf(this.root, this.roots));
        return found.index + 1;
      }
    }
    if (/\s/.test(char)) return at + 1;
    switch (this.expects) {
      case 'start':
        // `<think>` or `<thinking>`, which may hold a draft of the answer.
        this.text += char;
        if (!'<think'.startsWith(this.text)) return this.lookForJson(at);
        if (this.text === '<think') [this.expects, this.text] = ['thoughts', ''];
        return at + 1;
      case 'colon':
        if (char !== ':') return this.lookForJson(at);
        this.expects = 'value';
        return at + 1;
      case 'next':
      case 'first': {
        const inside = this.open[this.open.length - 1];
        if (char === (inside.isList ? ']' : '}')) return this.close(at + 1);
        if (this.expects === 'next' && char !== ',') return this.lookForJson(at);
        const comma = this.expects === 'next';
        this.expects = inside.isList ? 'value' : 'name';
        return comma ? at + 1 : at;
      }
      case 'name':
        if (char !== '"') return this.lookForJson(at);
        // Only now it is no brace in a sentence.
        if (this.open.length === 1 && this.open[0].cost === 1) this.changed = true;
        this.beginString(true);
        return at + 1;
      default: // 'value'
        return this.beginValue(char, at);
    }
  }

  private beginValue(char: string, at: number): number {
    if (char === '"') {
      this.beginString(false);
      this.held = this.schemasOfNext().some((schema) => Array.isArray(schema.enum) || 'const' in schema);
      if (!this.held) this.changed = true;
      return at + 1;
    }
    if (char === '{' || char === '[') {
      this.begin(char === '[', this.schemasOfNext());
      this.changed = true;
      return at + 1;
    }
    if (!/[-\w]/.test(char)) return this.lookForJson(at);
    [this.expects, this.text] = ['word', ''];
    return at;
  }

  private begin(isList: boolean, schemas: Json[]): void {
    this.open.push({ value: isList ? [] : {}, isList, cost: 1, name: '', schemas });
    this.cost++;
    this.expects = 'first';
  }

  private close(next: number): number {
    const { value, cost } = this.open.pop()!;
    this.cost -= cost;
    if (this.open.length) {
      this.store(value);
    } else {
      if (this.changed || cost === 1) this.whole = { value };
      this.changed = false;
      this.expects = 'json';
    }
    return next;
  }

  private store(value: unknown): void {
    const inside = this.open[this.open.length - 1];
    put(inside, inside.value, value);
    const cost = inside.isList ? 1 : FIELD;
    inside.cost += cost;
    this.cost += cost;
    this.expects = 'next';
  }

  private beginString(isName: boolean): void {
    this.expects = 'string';
    this.text = this.escape = '';
    this.isName = isName;
    this.held = this.half = false;
  }

  private readString(piece: string, at: number): number {
    if (this.escape) return this.readEscape(piece[at], at);
    const plain = matchAt(PLAIN, piece, at);
    if (plain) {
      this.addText(plain);
      return at + plain.length;
    }
    if (piece[at] === '\\') {
      this.escape = '\\';
      return at + 1;
    }
    if (piece[at] !== '"') return this.lookForJson(at);
    if (this.isName) {
      this.open[this.open.length - 1].name = this.text;
      this.expects = 'colon';
    } else {
      // What was told of it so far was left out, or cut.
      if (this.held || this.half) this.changed = true;
      this.store(this.text);
    }
    return at + 1;
  }

  private readEscape(char: string, at: number): number {
    if (this.escape === '\\' && char !== 'u') {
      if (!(char in ESCAPES)) return this.lookForJson(at);
      this.addText(ESCAPES[char]);
      this.escape = '';
    } else {
      if (this.escape !== '\\' && !/[0-9a-fA-F]/.test(char)) return this.lookForJson(at);
      this.escape += char;
      if (this.escape.length === 6) {
        this.addText(String.fromCharCode(parseInt(this.escape.slice(2), 16)));
        this.escape = '';
      }
    }
    return at + 1;
  }

  private addText(more: string): void {
    this.text += more;
    this.half = (more.charCodeAt(more.length - 1) & 0xfc00) === 0xd800;
    if (!this.isName && !this.held && !(this.half && more.length === 1)) this.changed = true;
  }

  private endWord(at: number): number {
    if (!WHOLE_WORD.test(this.text)) return this.lookForJson(at);
    this.store(JSON.parse(this.text));
    this.changed = true;
    return at;
  }

  /** This was no JSON. The answer may still come. */
  private lookForJson(at: number): number {
    this.open.length = this.cost = 0;
    this.changed = false;
    this.expects = 'json';
    return at;
  }

  private schemasOfNext(): Json[] {
    const { isList, schemas, name } = this.open[this.open.length - 1];
    if (!isList) {
      return choicesOf(this.root, schemas.flatMap(({ properties, patternProperties, additionalProperties }) =>
        (has(properties, name) ? [properties[name]] : [...Object.values(patternProperties ?? {}), additionalProperties])));
    }
    const top = this.open[this.open.length - 1];
    // A tuple has a schema for each place; what comes after them is all alike.
    const place = top.value.length;
    const first = ({ prefixItems, items }: Json): unknown[] => prefixItems ?? (Array.isArray(items) ? items : []);
    if (schemas.some((schema) => place < first(schema).length)) {
      return choicesOf(this.root, schemas.map((schema) => first(schema)[place] ?? restOf(schema)));
    }
    return top.items ??= choicesOf(this.root, schemas.map(restOf));
  }

  /** The value so far. What is closed is shared: it does not change any more. */
  private copy(): object {
    this.credit -= this.cost;
    const inString = this.expects === 'string' && !this.isName && !this.held;
    let inner: unknown = inString ? (this.half ? this.text.slice(0, -1) : this.text) : undefined;
    let some = inString;
    for (let i = this.open.length - 1; i >= 0; i--) {
      const { value, isList } = this.open[i];
      const copy = isList ? value.slice() : { ...value };
      if (some) put(this.open[i], copy, inner);
      inner = copy;
      some = true;
    }
    return inner as object;
  }
}

function put({ isList, name }: Open, into: any, value: unknown): void {
  if (isList) into.push(value);
  else if (name === '__proto__') Object.defineProperty(into, name, { value, enumerable: true, configurable: true, writable: true });
  else into[name] = value;
}

function matchAt(pattern: RegExp, text: string, at: number): string {
  pattern.lastIndex = at;
  return pattern.exec(text)?.[0] ?? '';
}

/** The schema of the items of a list that have none for their own place. */
const restOf = ({ items, additionalItems }: Json): unknown => (Array.isArray(items) ? additionalItems : items);

const has = (object: unknown, name: string): boolean => Boolean(object) && Object.prototype.hasOwnProperty.call(object, name);

/** `schemas`, and what they refer to or let one choose from. */
function choicesOf(root: Json, schemas: unknown[]): Json[] {
  const found = new Set<Json>();
  const add = (schema: any) => { if (schema && typeof schema === 'object') found.add(schema); };
  schemas.forEach(add);
  // A set also visits what is added on the way.
  for (const schema of found) {
    for (const list of [schema.anyOf, schema.oneOf, schema.allOf]) if (Array.isArray(list)) list.forEach(add);
    if (typeof schema.$ref === 'string' && schema.$ref.startsWith('#')) {
      const path = schema.$ref.slice(1).split('/').slice(1).map((name: string) => name.replace(/~1/g, '/').replace(/~0/g, '~'));
      add(path.reduce((inside: any, name: string) => (has(inside, name) ? inside[name] : undefined), root));
    }
  }
  return [...found];
}
