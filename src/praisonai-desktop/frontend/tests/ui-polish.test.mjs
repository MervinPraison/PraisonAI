import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { JSDOM } from 'jsdom';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..');
const HTML_PATH = path.join(ROOT, 'ui', 'index.html');
const HTML = fs.readFileSync(HTML_PATH, 'utf8');
const STYLE = HTML.match(/<style>([\s\S]*?)<\/style>/)[1];
const SCRIPT = HTML.match(/<script>([\s\S]*?)<\/script>/)[1];

function ruleBody(selector) {
  const esc = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(`(?:^|\\}|\\n)\\s*${esc}\\s*\\{([^}]*)\\}`, 'g');
  let out = '';
  for (const m of STYLE.matchAll(re)) out += m[1] + ';';
  return out;
}

test('root viewport and shell flex containers lock scrolling inside internal panes', () => {
  const rootRule = ruleBody('html,body');
  assert.match(rootRule, /overflow\s*:\s*hidden/, 'html,body must disable document-level scroll');
  assert.match(rootRule, /overscroll-behavior\s*:\s*none/, 'html,body must disable rubber-band overscroll');

  for (const sel of ['#body', '#side', '#main', '#thread']) {
    const body = ruleBody(sel);
    assert.match(body, /min-height\s*:\s*0/, `${sel} must set min-height:0 for flex containment`);
  }
  assert.match(ruleBody('#chats'), /overflow-y\s*:\s*auto/, '#chats must scroll internally');
  assert.match(ruleBody('#chats'), /overscroll-behavior\s*:\s*contain/, '#chats must contain overscroll');
  assert.match(ruleBody('#main'), /overflow\s*:\s*hidden/, '#main must contain child overflow');
  assert.match(ruleBody('#body'), /overflow\s*:\s*hidden/, '#body must contain child overflow');
  assert.match(ruleBody('#body'), /position\s*:\s*relative/, '#body must anchor narrow #ws drawer below .titlebar');
  assert.match(ruleBody('.turn'), /position\s*:\s*relative/, '.turn must establish containing block for .who');
});

test('composer suppresses inner textarea focus outline so only a single focus ring renders', () => {
  assert.match(
    STYLE,
    /\.fi\s+textarea:focus\s*,\s*\.fi\s+textarea:focus-visible\s*\{[^}]*outline\s*:\s*none/,
    'inner composer textarea must suppress focus-visible outline to prevent double border'
  );
  // Global bare `textarea{...}` must not strip borders from Knowledge/Images/Video form fields
  assert.doesNotMatch(
    STYLE,
    /(?:^|\}|\n)\s*textarea\s*\{[^}]*border\s*:\s*0/,
    'borderless composer textarea rules must be scoped to #f textarea'
  );
  assert.match(
    STYLE,
    /\.tf\s+textarea/,
    'form textareas (.tf textarea) must be explicitly styled'
  );
});

test('box.focus always goes through focusBox with preventScroll and native prompt() is never used', () => {
  assert.match(SCRIPT, /function focusBox\s*\(/, 'focusBox helper must exist');
  assert.match(SCRIPT, /box\.focus\(\s*\{\s*preventScroll\s*:\s*true\s*\}\s*\)/, 'focusBox must use preventScroll: true');
  // Strip the single legacy catch fallback inside focusBox(); zero other bare box.focus() allowed.
  const withoutFallback = SCRIPT.replace(/catch\s*\{\s*box\.focus\(\s*\)\s*;?\s*\}/g, '');
  const bareFocus = withoutFallback.match(/\bbox\.focus\s*\(\s*\)/g) || [];
  assert.equal(bareFocus.length, 0, 'all box.focus() call sites must use focusBox() / preventScroll: true');

  const nativePrompt = SCRIPT.split('\n')
    .filter(l => !/^\s*(\/\/|\*)/.test(l))
    .join('\n')
    .match(/(?:^|[^a-zA-Z0-9_.$])prompt\s*\(/g) || [];
  assert.equal(nativePrompt.length, 0, 'native window.prompt() must not be used (returns null in WKWebView)');
});

test('syntax highlighter preserves apostrophes and markdown renders GFM tables & code headers', () => {
  const dom = new JSDOM(`<!doctype html><html><body></body></html>`);
  const start = SCRIPT.indexOf('const esc=');
  const end = SCRIPT.indexOf('function toolCard(');
  assert.ok(start >= 0 && end > start, 'markdown/highlight helpers must exist');
  const fn = new Function(
    'document',
    `${SCRIPT.slice(start, end)}; return { hl, md };`
  );
  const { hl, md } = fn(dom.window.document);

  const highlighted = hl(`print("You're ready")`);
  assert.doesNotMatch(highlighted, /&#<span/, 'apostrophe entity must not be split by number highlighter');

  const rendered = md(
    '| Col A | Col B |\n| --- | --- |\n| 1 \\| 2 | ok |\n\n```python\nx = "it\'s 42"\n```'
  );
  assert.match(rendered, /<table>/, 'GFM table must render as <table>');
  assert.match(rendered, /<th>Col A<\/th>/, 'GFM table header must render <th>');
  assert.match(rendered, /<td>1 \| 2<\/td>/, 'escaped pipe inside table cell must stay in one cell');
  assert.match(rendered, /<div class="codehd">/, 'fenced code block must include .codehd language header');
  assert.doesNotMatch(rendered, /&#<span/, 'code block must not corrupt apostrophes');
});

test('Gateway live status uses .pill.running and Knowledge retrieval uses user query input', () => {
  assert.doesNotMatch(
    SCRIPT,
    /gwState\.className\s*=\s*['"]pill ['"]\s*\+\s*\([^)]*['"]run['"]/,
    'Gateway pill must use "running" class matching CSS .pill.running'
  );
  assert.match(
    SCRIPT,
    /gwState\.className\s*=\s*['"]pill ['"]\s*\+\s*\([^)]*['"]running['"]/,
    'Gateway pill must set .pill.running when live'
  );
  assert.doesNotMatch(
    SCRIPT,
    /PraisonAI desktop E2E secret code/,
    'Knowledge test retrieval must not hardcode an internal E2E test secret query'
  );
  assert.match(HTML, /id="knQuery"/, 'Knowledge view must include user query input #knQuery');
});

test('Settings switches use accessible button[role=switch] and rem thumb translation', () => {
  assert.match(
    STYLE,
    /\.sw\.on\s+i\s*\{[^}]*translateX\(\s*\.?0?\.\d+rem\s*\)/,
    'Settings switch thumb translation must scale in rem'
  );
  assert.match(
    SCRIPT,
    /role="switch"|setAttribute\(['"]role['"],\s*['"]switch['"]\)/,
    'Settings switches must expose ARIA role="switch"'
  );
});

test('Tauri desktop window minimums accommodate sidebar and workspace chrome cleanly', () => {
  const baseConf = JSON.parse(fs.readFileSync(path.join(ROOT, 'src-tauri', 'tauri.conf.json'), 'utf8'));
  const macConf = JSON.parse(fs.readFileSync(path.join(ROOT, 'src-tauri', 'tauri.macos.conf.json'), 'utf8'));
  assert.ok(baseConf.app.windows[0].minWidth >= 680, 'minWidth should be >= 680');
  assert.ok(baseConf.app.windows[0].minHeight >= 520, 'minHeight should be >= 520');
  assert.equal(baseConf.app.windows[0].minWidth, macConf.app.windows[0].minWidth);
  assert.equal(baseConf.app.windows[0].minHeight, macConf.app.windows[0].minHeight);
});
