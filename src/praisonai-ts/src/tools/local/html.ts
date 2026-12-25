/** Reading a web page: its text, title, links, images and meta tags. One pass, so a hostile page cannot make it slow. */

export interface Page {
  title: string | null;
  text: string;
  meta: Record<string, string>;
  links: Array<{ url: string; text: string; title: string }>;
  images: Array<{ src: string; alt: string; title: string }>;
}

const NAMED: Record<string, string> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', copy: '©', reg: '®', trade: '™', hellip: '…',
  ndash: '–', mdash: '—', lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”', laquo: '«', raquo: '»', bull: '•', middot: '·',
  euro: '€', pound: '£', deg: '°', times: '×', rarr: '→', larr: '←',
};

export const decodeEntities = (text: string): string =>
  text.replace(/&(?:#(\d{1,7})|#x([0-9a-f]{1,6})|([a-z]{2,8}));/gi, (whole, decimal, hex, name) => {
    if (name) return NAMED[name] ?? NAMED[name.toLowerCase()] ?? whole;
    const code = decimal ? Number(decimal) : parseInt(hex, 16);
    return code > 0 && code <= 0x10ffff && !(code >= 0xd800 && code <= 0xdfff) ? String.fromCodePoint(code) : whole;
  });

const tidy = (text: string): string => decodeEntities(text).replace(/\s+/g, ' ').trim();

/** Elements whose content is not text of the page. */
const RAW = new Set(['script', 'style', 'template', 'noscript', 'svg']);

/** The attributes of the tag that starts at `from`, and where the tag ends. */
function readTag(html: string, from: number): { attributes: Record<string, string>; end: number } {
  const attributes: Record<string, string> = Object.create(null);
  const pattern = /\s*(?:(>)|\/|([^\s=>/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"']+)))?|["'=])/y;
  pattern.lastIndex = from;
  for (let match = pattern.exec(html); match; match = pattern.exec(html)) {
    if (match[1]) return { attributes, end: pattern.lastIndex };
    const name = match[2]?.toLowerCase();
    if (name && !(name in attributes)) attributes[name] = decodeEntities(match[3] ?? match[4] ?? match[5] ?? '');
  }
  return { attributes, end: html.length };
}

export function readPage(html: string, base: string): Page {
  const page: Page = { title: null, text: '', meta: {}, links: [], images: [] };
  const lower = html.toLowerCase();
  const text: string[] = [];
  let link: { url: string; title: string; from: number } | undefined;
  let titleFrom: number | undefined;

  const absolute = (given: string): string | undefined => {
    try {
      return new URL(given, base).href;
    } catch {
      return undefined;
    }
  };
  const closeLink = () => {
    if (link) page.links.push({ url: link.url, text: tidy(text.slice(link.from).join('')), title: link.title });
    link = undefined;
  };

  for (let at = 0; at < html.length;) {
    const open = html.indexOf('<', at);
    text.push(html.slice(at, open < 0 ? undefined : open));
    if (open < 0) break;
    if (html.startsWith('<!--', open)) {
      const close = html.indexOf('-->', open + 4);
      at = close < 0 ? html.length : close + 3;
      continue;
    }
    const name = /^<(\/?)([a-z][a-z0-9-]*)/.exec(lower.slice(open, open + 40));
    if (!name) {
      const declaration = lower[open + 1] === '!' || lower[open + 1] === '?' ? html.indexOf('>', open) : -1;
      if (declaration < 0) text.push('<');
      at = declaration < 0 ? open + 1 : declaration + 1;
      continue;
    }
    const [head, closing, tag] = name;
    const { attributes, end } = readTag(html, open + head.length);
    at = end;
    if (closing) {
      if (tag === 'a') closeLink();
      if (tag === 'title' && titleFrom !== undefined) {
        page.title ??= tidy(text.slice(titleFrom).join(''));
        titleFrom = undefined;
      }
    } else if (RAW.has(tag)) {
      if (html[end - 2] !== '/') {
        const close = lower.indexOf(`</${tag}`, end);
        const stop = close < 0 ? -1 : html.indexOf('>', close);
        at = stop < 0 ? html.length : stop + 1;
      }
    } else if (tag === 'a') {
      closeLink();
      // Links side by side are separate words, however a page spaces them.
      if (text[text.length - 1] === '') text.push(' ');
      const url = attributes.href !== undefined ? absolute(attributes.href) : undefined;
      if (url) link = { url, title: attributes.title ?? '', from: text.length };
    } else if (tag === 'title') {
      titleFrom ??= text.length + 1;
    } else if (tag === 'img') {
      const src = attributes.src ? absolute(attributes.src) : undefined;
      if (src) page.images.push({ src, alt: attributes.alt ?? '', title: attributes.title ?? '' });
    } else if (tag === 'meta') {
      const key = attributes.name || attributes.property;
      if (key) page.meta[key] = attributes.content ?? '';
    }
    // Inline tags sit inside a word or sentence; every other tag separates.
    if (!/^(a|abbr|b|bdi|cite|code|em|font|i|kbd|mark|q|s|small|span|strong|sub|sup|u|wbr)$/.test(tag)) text.push(' ');
  }
  closeLink();
  page.text = tidy(text.join(''));
  return page;
}
