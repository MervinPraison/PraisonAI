export interface JsonInText {
  /** As the model wrote it. */
  text: string;
  value: any;
}

/** The JSON in a model's answer: the whole text, or the last object or list in it, or what stands in a code fence. */
export function jsonIn(answer: string): JsonInText | undefined {
  const found = allJsonIn(answer);
  return found.find(({ value }) => value && typeof value === 'object' && !Array.isArray(value)) ?? found[0];
}

/**
 * Every JSON value that can be the answer, the best first: the whole text, or the
 * objects and lists in it from the last to the first, then numbers and the like in
 * a code fence. What the model wrote while it was thinking is none, nor is an
 * example before an answer that is broken or cut.
 */
export function allJsonIn(answer: string): JsonInText[] {
  const whole = parsed(answer);
  if (whole) return [whole];
  const thought = /^[\s\S]*<\/think(ing)?>/.exec(answer)?.[0].length;
  if (!thought && /^\s*<think(ing)?>/.test(answer)) return [];
  const said = answer.slice(thought ?? 0);

  const found: JsonInText[] = [];
  let onlyFenced = false;
  for (const [start, end] of spansIn(said).reverse()) {
    const fenced = /```\w*\s*$/.test(said.slice(Math.max(0, start - 30), start));
    const json = end ? parsed(said.slice(start, end)) : undefined;
    if (json) {
      if (fenced || !onlyFenced) found.push(json);
    } else if (LOOKS_LIKE_JSON.test(said.slice(start, start + 200))) {
      if (fenced) break;
      onlyFenced = true;
    }
  }
  for (const [, fence] of [...said.matchAll(/```(?:json)?([\s\S]*?)```/gi)].reverse()) {
    const json = parsed(fence.trim());
    if (json && (json.value === null || typeof json.value !== 'object')) found.push(json);
  }
  return found;
}

const LOOKS_LIKE_JSON = /^(\{|\[\s*\{?)\s*"/;

function parsed(text: string): JsonInText | undefined {
  try {
    return { text, value: JSON.parse(text) };
  } catch {
    return undefined;
  }
}

/**
 * Where the outermost `{...}` and `[...]` of a text start and end, in one pass.
 * One that looks like JSON and is never closed ends at 0.
 */
function spansIn(text: string): Array<[start: number, end: number]> {
  const spans: Array<[number, number]> = [];
  const open: number[] = [];
  const count: Record<string, number> = { '{': 0, '[': 0 };
  /** The last character that is no space. A quote starts a string only where JSON has one: prose is full of them. */
  let before = '';
  let inString = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (inString) {
      if (char === '\\') i++;
      else if (char === '"' || char === '\n') inString = false;
      continue;
    }
    if (char === '{' || char === '[') {
      open.push(i);
      count[char]++;
    } else if (char === '}' || char === ']') {
      const opener = char === '}' ? '{' : '[';
      if (count[opener]) {
        let start: number;
        do count[text[start = open.pop()!]]--; while (text[start] !== opener);
        while (spans.length && spans[spans.length - 1][0] > start) spans.pop();
        spans.push([start, i + 1]);
      }
    } else if (char === '"' && open.length && '{[,:'.includes(before)) {
      inString = true;
    }
    if (char.trim()) before = char;
  }
  const cut = open.find((start) => LOOKS_LIKE_JSON.test(text.slice(start, start + 200)));
  return cut === undefined ? spans : [...spans.filter(([start]) => start < cut), [cut, 0]];
}
