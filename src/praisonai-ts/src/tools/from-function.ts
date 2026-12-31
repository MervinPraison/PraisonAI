/**
 * Turns a plain function into a tool: which arguments the model is told about,
 * and how the named arguments it sends reach the function.
 *
 * Only the source text of a function is there at run time, so names and simple
 * default values are all that can be read. `tool()` with a schema says more.
 * Hermes, the engine of React Native, keeps no source: there a function works only
 * when it takes nothing, or one object and the model sends the right names.
 */
import { UNCHECKED } from '../schema/check-arguments';

type JsonType = 'string' | 'number' | 'boolean' | 'array' | 'object';
interface Field { name: string; type: JsonType; optional: boolean }
interface FunctionInput {
  fields: Field[];
  /** What each parameter gets: one field, or (destructured) all the arguments. */
  positions: Array<Field | 'all'>;
  /** Set when the engine keeps no source: what to tell a caller that `fn` cannot be called for. */
  unnamed?: string;
}

const inputs = new WeakMap<Function, FunctionInput>();

/** The parameters of a plain function as JSON Schema, and a way to call it with named arguments. */
export function describeFunction(fn: Function, name = fn.name): { parameters: any; call: (args: any) => any } {
  let input = inputs.get(fn);
  if (!input) {
    input = readInput(fn, name);
    inputs.set(fn, input);
  }
  const { fields, positions, unnamed } = input;
  const parameters = {
    type: 'object' as const,
    properties: Object.fromEntries(fields.map(field => [field.name, {
      type: field.type,
      description: `Parameter ${field.name} for function ${name}`,
      ...(field.type === 'array' ? { items: { type: 'string' } } : {}),
    }])),
    // A parameter with a default may be left out; the function fills it in.
    required: fields.filter(field => !field.optional).map(field => field.name),
  };
  UNCHECKED.add(parameters); // the types are a guess, so nothing is refused because of them
  return {
    parameters,
    call: (args) => {
      if (unnamed) {
        const nothing = args == null || (typeof args === 'object' && Object.keys(args).length === 0);
        // Several values cannot be told apart, and a call without the one that is needed gives a wrong answer.
        if (fn.length > 1 || (fn.length === 1 && nothing)) throw new Error(unnamed);
        return nothing ? fn() : fn(args); // `fn()`, because `(city = 'Rome') => ...` has a length of 0 too
      }
      if (positions.length === 0 || !args || typeof args !== 'object' || Array.isArray(args)) return fn(args);
      return fn(...positions.map(position => {
        if (position === 'all') return args;
        const value = args[position.name];
        return value === null && position.optional ? undefined : value;
      }));
    },
  };
}

/**
 * Whether `fn`, which so far got one object, is better called with the values of
 * `args`: it has only plain parameters, `args` has a value for each that needs
 * one and nothing else, and `fn` does not take the values out of an object itself.
 */
export function takesValues(fn: Function, args: Record<string, unknown>): boolean {
  const { fields, positions, unnamed } = inputs.get(fn) ?? readInput(fn, fn.name);
  if (unnamed) return true; // `call` knows what can be done
  if (positions.length === 0 || positions.includes('all')) return false;
  const names = fields.map(field => field.name);
  const given = Object.keys(args);
  if (!given.every(key => names.includes(key)) || !fields.every(field => field.optional || given.includes(field.name))) return false;
  const any = `(?:${names.map(name => name.replace(/\$/g, '\\$&')).join('|')})(?![\\w$])`;
  const readsObject = new RegExp([
    `(?<![\\w$.])${any}\\s*(?:\\?\\.|\\.)\\s*${any}`, // query.query
    `(?<![\\w$.])${any}\\s*(?:\\?\\.)?\\[\\s*['"\`]${any}`, // query['query']
    `\\}\\s*=\\s*${any}`, // const { query: text } = query
    `(?:Object\\.\\w+|JSON\\.stringify)\\(\\s*${any}`,
  ].join('|'));
  return !readsObject.test(Function.prototype.toString.call(fn));
}

function readInput(fn: Function, name: string): FunctionInput {
  const source = Function.prototype.toString.call(fn);
  // All that Hermes gives: `function getWeather(a0, a1) { [bytecode] }`.
  const compiled = /\{ \[bytecode\] \}$/.test(source);
  const fields: Field[] = [];
  const positions: Array<Field | 'all'> = [];
  let readable = !compiled || fn.length === 0;
  for (const text of compiled ? [] : parameterList(source)) {
    const [target, preset] = split(text, '=').map(part => part.trim());
    if (target.startsWith('{')) {
      positions.push('all');
      for (const entry of split(target.slice(1), ',').filter(part => part.trim() && !part.trim().startsWith('...'))) {
        const [left, fallback] = split(entry, '=').map(part => part.trim());
        const [key, pattern] = split(left, ':').map(part => part.trim());
        fields.push(fieldOf(key.replace(/^['"]|['"]$/g, ''), fallback ?? (/^[{[]/.test(pattern ?? '') ? pattern : undefined), fallback !== undefined));
      }
    } else if (target.startsWith('...') || target.startsWith('[')) {
      if (positions.length === 0) readable = false;
      break; // the model cannot be told about the rest
    } else {
      const field = fieldOf(target, preset, preset !== undefined);
      fields.push(field);
      positions.push(field);
    }
  }
  if (source.includes('[native code]') && fn.length > 0) readable = false; // e.g. fn.bind(...)

  // `n(o, t)`: what a minifier leaves of getWeather(city, unit).
  const minified = fn.name.length > 0 && fn.name.length <= 2 && fields.every(field => field.name.length <= 2);
  const problem = `The model cannot tell what the function tool '${name}' takes: its parameter names ` +
    `${compiled ? 'cannot be read, because Hermes, the engine of React Native, keeps none' : readable ? 'look minified' : 'cannot be read'}. ` +
    'Use tool({ name, description, parameters, execute }) instead.';
  if (!readable || minified) console.warn(`[praisonai] ${problem}`);
  return { fields, positions, unnamed: compiled ? problem : undefined };
}

function fieldOf(name: string, example: string | undefined, optional: boolean): Field {
  let type: JsonType = 'string';
  if (example !== undefined) {
    if (/^-?\.?\d/.test(example)) type = 'number';
    else if (/^(true|false|!0|!1)$/.test(example)) type = 'boolean';
    else if (example.startsWith('[')) type = 'array';
    else if (example.startsWith('{')) type = 'object';
  }
  return { name, type, optional };
}

/** The text of each parameter in a function's source. */
function parameterList(source: string): string[] {
  const single = /^\s*(?:async\s+)?([^\s()[\]{}=,'"`/]+)\s*=>/.exec(source);
  if (single) return [single[1]];
  // Up to the first bracket: comments and a computed method name may hold others.
  const head = /^(?:\/\*[\s\S]*?\*\/|\/\/.*|\[[^\]]*\]|[^(/[])*\(/.exec(source);
  return head ? split(source.slice(head[0].length), ',').filter(part => part.trim()) : [];
}

/**
 * Split at `separator`, but not inside brackets or strings. Ends at the bracket
 * that closes what `text` started in. Comments are dropped.
 */
function split(text: string, separator: string): string[] {
  const parts = [''];
  let depth = 0;
  for (let i = 0; i < text.length; i++) {
    let piece = text[i];
    if (piece === '/' && (text[i + 1] === '*' || text[i + 1] === '/')) {
      const block = text[i + 1] === '*';
      const end = text.indexOf(block ? '*/' : '\n', i + 2);
      if (end < 0) break;
      i = block ? end + 1 : end;
      continue;
    }
    if (piece === separator && depth === 0) {
      parts.push('');
      continue;
    }
    if (piece === '"' || piece === "'" || piece === '`') {
      let end = i + 1;
      while (end < text.length && text[end] !== piece) end += text[end] === '\\' ? 2 : 1;
      piece = text.slice(i, end + 1);
      i = end;
    } else if (piece === '(' || piece === '[' || piece === '{') {
      depth++;
    } else if ((piece === ')' || piece === ']' || piece === '}') && depth-- === 0) {
      break;
    }
    parts[parts.length - 1] += piece;
  }
  return parts;
}
