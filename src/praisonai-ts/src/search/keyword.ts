/**
 * Ranked keyword search, shared by memory and knowledge. No dependency, no
 * model call, and nothing runs at import.
 *
 * It ranks with BM25, like Python's KeywordIndex, and also finds other forms of
 * a word ("allergies" finds "allergic"). The word index is built on the first
 * search. Each later search only compares the entries with it, so a store can
 * change its entries in any way without telling the search.
 */

export interface SearchEntry {
  id: string;
  content: string;
}

export interface KeywordHit<T> {
  item: T;
  /** 0 to 1. 1 means the text contains the whole query as it was typed. */
  score: number;
  /** Whether the text contains the whole query as it was typed. */
  exact: boolean;
}

export interface KeywordSearch<T extends SearchEntry> {
  /** The best `limit` entries, best first. */
  search(items: Iterable<T>, query: string, limit: number, keep?: (item: T) => boolean): Array<KeywordHit<T>>;
}

/** Words that never say what a text is about. Not indexed, and ignored in a query. */
const ENGLISH =
  'a an the and or but not of to in on at by for from with into about than then as if so some any all many much ' +
  'i me my mine we us our you your he him his she her it its they them their this that these those there here ' +
  'is am are was were be been being do does did done has have had can could will would shall should may might must ' +
  'what when where which who whom whose why how time times tell give show let please know remember ' +
  's t d m ll re ve don doesn didn isn aren wasn weren won wouldn couldn shouldn hasn haven hadn';

/** Ignored only when a query is German: "hat", "die" and "war" are English words too. */
const GERMAN =
  'der die das den dem des ein eine einen einem einer eines ich du er sie es wir ihr mich mir dich dir uns euch ' +
  'mein meine meinen meinem meiner dein deine deinen unser unsere sein seine ihre ist sind bin bist war waren ' +
  'hat habe haben hast wird werden kann kannst was wer wie wo wann warum wem wen welche welcher welches viel viele ' +
  'und oder aber nicht im am an auf mit von vom zu zum zur nach seit bei bitte gibt';

/** Ignored in a query. These scripts share no words with other languages. */
const TAMIL =
  'என் என்ன எது எங்கே எங்கு எப்போது யார் ஏன் எப்படி எத்தனை எவ்வளவு நான் நீ நீங்கள் உன் உங்கள் என்னுடைய அது இது ஒரு மற்றும்';

/** Chinese characters that only join or ask. A pair made of two of them is ignored. */
const CHINESE = '的了是我你您他她它们吗呢吧啊什么怎哪谁几在有和也就都这那个不没很请';

const wordSet = (text: string): Set<string> => new Set(text.split(' '));
let lists: { english: Set<string>; german: Set<string>; tamil: Set<string>; chinese: Set<string> } | undefined;
const stopWords = () => (lists ??= {
  english: wordSet(ENGLISH), german: wordSet(GERMAN), tamil: wordSet(TAMIL.normalize('NFKC')), chinese: new Set(CHINESE),
});

/** Scripts written without spaces, and Korean, whose words carry endings: Python also cuts these into pairs. */
const UNSPACED = '\\u0e00-\\u0eff\\u1000-\\u109f\\u1100-\\u11ff\\u1780-\\u17ff\\u3040-\\u30ff\\u3130-\\u318f\\u3400-\\u4dbf\\u4e00-\\u9fff\\uac00-\\ud7a3\\uf900-\\ufaff';
let unspacedRuns: RegExp | undefined;

/**
 * The words of a text: lower case, without accents, "1,250" as 1250, "3rd" as 3.
 * Unspaced text gives pairs of characters, and with `single` also each character.
 */
function wordsOf(text: string, single: boolean): string[] {
  let lower = text.toLowerCase();
  if (/\d[,snrt]/.test(lower)) lower = lower.replace(/(\d),(?=\d{3}(?!\d))/g, '$1').replace(/(\d)(?:st|nd|rd|th)\b/g, '$1');
  // eslint-disable-next-line no-control-regex
  if (!/[^\x00-\x7f]/.test(lower)) return lower.match(/[a-z0-9]+/g) ?? [];

  lower = lower.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').normalize('NFKC').replace(/ß/g, 'ss');
  // \p{} stays inside this function: an old webview that lacks it must still be
  // able to load this file. \p{M} keeps Tamil and Hindi words whole.
  const found = lower.match(/[\p{L}\p{M}\p{N}]+/gu) ?? [];
  const runs = (unspacedRuns ??= new RegExp(`[${UNSPACED}]+|[^${UNSPACED}]+`, 'g'));
  const words: string[] = [];
  for (const word of found) {
    for (const part of word.match(runs) ?? []) {
      if (!isUnspaced(part)) { words.push(part); continue; }
      if (single || part.length === 1) words.push(...part);
      for (let i = 0; i + 1 < part.length; i++) words.push(part.slice(i, i + 2));
    }
  }
  return words;
}

function isUnspaced(word: string): boolean {
  const code = word.charCodeAt(0);
  if (code < 0x0e00) return false;
  return code <= 0x0eff || (code >= 0x1000 && code <= 0x11ff) || (code >= 0x1780 && code <= 0x17ff) ||
    (code >= 0x3040 && code <= 0xd7a3) || (code >= 0xf900 && code <= 0xfaff);
}

/** The words that say what a query is about. */
function queryTerms(all: string[]): { terms: string[]; german: boolean } {
  const { english, german, tamil, chinese } = stopWords();
  let balance = 0;
  for (const word of all) balance += Number(german.has(word)) - Number(english.has(word));
  const isGerman = balance > 0;
  const terms = [...new Set(all)].filter((word) =>
    !english.has(word) && !(isGerman && german.has(word)) && !tamil.has(word) &&
    !(isUnspaced(word) && [...word].every((char) => chinese.has(char))));
  // A pasted page is not a question: its first and last words are enough.
  return { terms: terms.length > 64 ? [...terms.slice(0, 32), ...terms.slice(-32)] : terms, german: isGerman };
}

/** Which endings one word may swap for another. "e" and "s" are not a pair: "care" is not "cars". */
const ENDINGS: Record<string, string> = {
  '': 's es e ed ing ings er ers ers en n ly ment ments ren em ern',
  s: 'ed ing ings er ers en ly ment ments',
  e: 'es ed ing ings er ers en ern em',
  es: 'ed ing ings er ers en',
  ed: 'ing ings er ers en ment ments',
  ing: 'ings er ers en ment ments',
  er: 'ers en ern',
  y: 'ies ied ying ic ier iest ily',
  ies: 'ied ying ic ier iest ily',
  ied: 'ying ier',
};
const GERMAN_ENDINGS: Record<string, string> = { e: 't st te', en: 't st te', t: 'st te' };
let pairs: { any: Set<string>; german: Set<string> } | undefined;
function endingPairs() {
  const read = (table: Record<string, string>) => new Set(
    Object.entries(table).flatMap(([a, list]) => list.split(' ').flatMap((b) => [`${a}|${b}`, `${b}|${a}`])));
  return (pairs ??= { any: read(ENDINGS), german: read(GERMAN_ENDINGS) });
}

/** Whether two different words are forms of one word. Both have at least 3 characters and start with the same 3. */
function related(a: string, b: string, german: boolean): boolean {
  let same = 3;
  while (same < a.length && a[same] === b[same]) same++;
  // Other alphabets (Tamil, Hindi, Russian, Arabic): a long common start is enough.
  if (a.charCodeAt(0) > 0x24f) return same * 3 >= Math.min(a.length, b.length) * 2;
  const { any, german: more } = endingPairs();
  // "stop" and "stopped": the doubled letter belongs to the ending.
  const ending = (word: string, from: number): string =>
    /^(.)(ing|ings|ed|er|ers|en)$/.test(word.slice(from)) && word[from] === word[from - 1] ? word.slice(from + 1) : word.slice(from);
  // One letter back as well: "allergies" and "allergic" share "allergi".
  for (let at = same; at >= Math.max(3, same - 1); at--) {
    const x = ending(a, at), y = ending(b, at), pair = `${x}|${y}`;
    if (german && more.has(pair)) return true;
    if (!any.has(pair)) continue;
    // Short words differ by their endings: "car" is not "care", "moths" are not a "mother".
    const least = /^s?ers?s?$/.test(x + y) ? 5 : x !== '' && y !== '' || /^(s|es|ed|ings?|en)$/.test(x + y) ? 3 : 4;
    if (at >= least - Number(german)) return true;
  }
  return false;
}

/** The lowest of the `limit` best scores: much faster than sorting every hit to keep five. */
function lowestOfBest(docs: number[], scores: Float64Array, limit: number): number {
  const best = new Float64Array(limit); // lowest first
  for (const doc of docs) {
    const score = scores[doc];
    if (score <= best[0]) continue;
    let at = 1;
    for (; at < best.length && best[at] < score; at++) best[at - 1] = best[at];
    best[at - 1] = score;
  }
  return best[0];
}

/** One indexed entry. `doc` is its number in the postings; a changed text gets a new number. */
interface Slot<T> { id: string; item: T; text: string; doc: number }

const K1 = 1.5;
const B = 0.75;
const FILLER: number[] = [];
/** What another form of a word counts, next to the word itself. */
const FORM_WEIGHT = 0.8;
/** What a longer word counts that starts with it: "auth" and "authentication". */
const START_WEIGHT = 0.5;

/** @param newestFirst - which of two equal entries comes first (default: the one added first) */
export function createKeywordSearch<T extends SearchEntry>(newestFirst = false): KeywordSearch<T> {
  let order: Array<Slot<T>> = [];
  let docs: Array<Slot<T> | undefined> = [];
  /** Words in each doc, -1 once it is gone. */
  let lengths: number[] = [];
  /** word -> [doc, count, doc, count, ...] */
  let postings: Map<string, number[]> | undefined;
  /** first 3 characters -> words */
  let families = new Map<string, string[]>();
  let totalLength = 0;
  let scores = new Float64Array(0);
  let counts = new Float64Array(0);
  let matched = new Uint8Array(0);
  const age = (a: number, b: number): number => (newestFirst ? b - a : a - b);

  /** An empty index. Filler words share one list that is never filled: one lookup a word instead of two. */
  function reset(): Map<string, number[]> {
    docs = [];
    lengths = [];
    families = new Map();
    totalLength = 0;
    return (postings = new Map([...stopWords().english].map((word) => [word, FILLER])));
  }

  function index(slot: Slot<T>): void {
    const lists = postings ?? reset();
    const doc = (slot.doc = docs.length);
    docs.push(slot);
    let length = 0;
    for (const word of wordsOf(slot.text, true)) {
      const list = lists.get(word);
      if (list === FILLER) continue;
      length++;
      if (list === undefined) {
        lists.set(word, [doc, 1]);
        if (word.length < 3 || isUnspaced(word) || word.charCodeAt(0) < 58) continue;
        const family = word.slice(0, 3);
        const members = families.get(family);
        if (members) members.push(word); else families.set(family, [word]);
      } else if (list[list.length - 2] === doc) {
        list[list.length - 1]++;
      } else {
        list.push(doc, 1);
      }
    }
    lengths.push(length);
    totalLength += length;
  }

  function remove(slot: Slot<T>): void {
    docs[slot.doc] = undefined;
    totalLength -= lengths[slot.doc];
    lengths[slot.doc] = -1;
  }

  /** Bring the index up to date. New entries come last and the rest keep their order, as in a Map. */
  function sync(items: Iterable<T>, keep?: (item: T) => boolean): void {
    const known = order.length;
    let read = 0;
    let write = 0;
    for (const item of items) {
      if (keep && !keep(item)) continue;
      while (read < known && order[read].id !== item.id) remove(order[read++]);
      const text = typeof item.content === 'string' ? item.content : '';
      let slot: Slot<T>;
      if (read < known) {
        slot = order[read++];
        slot.item = item;
        if (slot.text !== text) { remove(slot); slot.text = text; index(slot); }
      } else {
        slot = { id: item.id, item, text, doc: 0 };
        index(slot);
      }
      order[write++] = slot;
    }
    while (read < known) remove(order[read++]);
    order.length = write;

    if (docs.length > 2 * write + 100) {
      reset();
      for (const slot of order) index(slot);
    }
    if (scores.length < docs.length) {
      const size = Math.ceil(docs.length * 1.5);
      scores = new Float64Array(size);
      counts = new Float64Array(size);
      matched = new Uint8Array(size);
    }
  }

  function search(items: Iterable<T>, query: string, limit: number, keep?: (item: T) => boolean): Array<KeywordHit<T>> {
    const max = Math.floor(limit);
    if (!(max >= 1)) return [];
    sync(items, keep);
    const phrase = query.toLowerCase();
    const words = wordsOf(query, false);
    const { terms, german } = queryTerms(words);

    if (terms.length === 0) {
      // Only filler or punctuation: nothing to rank by, but the text itself may be there.
      const hits = order.filter((slot) => slot.text.toLowerCase().includes(phrase));
      return hits.sort((a, b) => age(a.doc, b.doc)).slice(0, max).map(({ item }) => ({ item, score: 1, exact: true }));
    }

    const lists = postings ?? reset();
    const average = totalLength / Math.max(order.length, 1) || 1;
    const touched: number[] = [];
    let best = 0;
    for (const term of terms) {
      const found: number[] = [];
      const count = (word: string, weight: number): void => {
        const list = lists.get(word);
        if (!list) return;
        for (let i = 0; i < list.length; i += 2) {
          const doc = list[i];
          if (lengths[doc] < 0) continue;
          if (counts[doc] === 0) found.push(doc);
          counts[doc] += weight * list[i + 1];
        }
      };
      count(term, 1);
      if (term.length > 2) {
        for (const word of families.get(term.slice(0, 3)) ?? []) {
          if (word === term) continue;
          if (related(term, word, german)) count(word, FORM_WEIGHT);
          else if (term.length > 3 && word.startsWith(term)) count(word, START_WEIGHT);
        }
      }
      const rarity = Math.log(1 + (order.length - found.length + 0.5) / (found.length + 0.5));
      best += rarity;
      for (const doc of found) {
        const tf = counts[doc];
        counts[doc] = 0;
        if (matched[doc] === 0) touched.push(doc);
        matched[doc]++;
        scores[doc] += (rarity * tf * (K1 + 1)) / (tf + K1 * (1 - B + (B * lengths[doc]) / average));
      }
    }

    // One or two words may be typed in part: "auth" is in "authentication". Not "ok" in "broken".
    const parts = words.length <= 2 ? terms.filter((term) => term.length > 2 || isUnspaced(term)) : [];
    if (parts.length > 0) {
      for (const [word, list] of lists) {
        if (!parts.some((part) => word.includes(part))) continue;
        for (let i = 0; i < list.length; i += 2) {
          const doc = list[i];
          if (matched[doc] === 0 && docs[doc] !== undefined && docs[doc]!.text.toLowerCase().includes(phrase)) {
            matched[doc] = 1;
            touched.push(doc);
          }
        }
      }
    }

    // The whole phrase beats any mix of words. A text with it has every word
    // between the first and the last as typed, so the rarest of those is enough to look at.
    const inner = terms.filter((term) => words.indexOf(term) > 0 && words.lastIndexOf(term) < words.length - 1);
    const rarest = inner.map((term) => lists.get(term) ?? FILLER).sort((a, b) => a.length - b.length)[0];
    const exact = new Set((rarest ? rarest.filter((_, i) => i % 2 === 0) : touched)
      .filter((doc) => docs[doc]?.text.toLowerCase().includes(phrase)));
    for (const doc of touched) scores[doc] = scores[doc] / best + (exact.has(doc) ? 10 : 0);

    let ranked = touched;
    if (touched.length > max) {
      const cut = lowestOfBest(touched, scores, max);
      ranked = touched.filter((doc) => scores[doc] >= cut);
    }
    const hits = ranked
      .sort((a, b) => scores[b] - scores[a] || age(a, b))
      .slice(0, max)
      .map((doc) => ({ item: docs[doc]!.item, score: exact.has(doc) ? 1 : Math.min(scores[doc], 0.99), exact: exact.has(doc) }));
    for (const doc of touched) scores[doc] = matched[doc] = 0;
    return hits;
  }

  return { search };
}
