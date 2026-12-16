/**
 * Security & correctness invariants for the Computer Use overlay webviews,
 * least-privilege capability scope, and macOS privacy/entitlements plists.
 */
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import test from 'node:test';
import { JSDOM } from 'jsdom';

const CANVAS_HTML = readFileSync(new URL('../../ui/overlay-canvas.html', import.meta.url), 'utf8');
const CANVAS_JS = readFileSync(new URL('../../ui/overlay-canvas.js', import.meta.url), 'utf8');
const HUD_HTML = readFileSync(new URL('../../ui/overlay-hud.html', import.meta.url), 'utf8');
const HUD_JS = readFileSync(new URL('../../ui/overlay-hud.js', import.meta.url), 'utf8');
const OVERLAY_CSS = readFileSync(new URL('../../ui/overlay.css', import.meta.url), 'utf8');
const OVERLAY_CAP = JSON.parse(
  readFileSync(new URL('../../src-tauri/capabilities/overlay.json', import.meta.url), 'utf8'));
const TAURI_CONF = JSON.parse(
  readFileSync(new URL('../../src-tauri/tauri.conf.json', import.meta.url), 'utf8'));
const INFO_PLIST = readFileSync(new URL('../../src-tauri/Info.plist', import.meta.url), 'utf8');
const ENTITLEMENTS = readFileSync(
  new URL('../../src-tauri/entitlements.plist', import.meta.url), 'utf8');

test('overlay webviews have zero inline scripts, zero inline styles, and zero innerHTML', () => {
  for (const [name, html] of [['overlay-canvas.html', CANVAS_HTML], ['overlay-hud.html', HUD_HTML]]) {
    assert.doesNotMatch(html, /<style\b/i, `${name} contains an inline <style> tag`);
    assert.doesNotMatch(html, /\sstyle\s*=/i, `${name} contains an inline style= attribute`);
    // Every <script> tag must load an external src with an empty body.
    for (const match of html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/gi)) {
      assert.match(match[1], /\bsrc\s*=\s*["'][^"']+["']/i, `${name} has an inline <script>`);
      assert.equal(match[2].trim(), '', `${name} has non-empty inline script body`);
    }
  }
  for (const [name, js] of [['overlay-canvas.js', CANVAS_JS], ['overlay-hud.js', HUD_JS]]) {
    const code = js
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/(^|[^:])\/\/[^\n]*/g, '$1');
    assert.doesNotMatch(code, /\binnerHTML\b|\bouterHTML\b|\binsertAdjacentHTML\b/,
      `${name} must use textContent/Canvas2D only, never innerHTML`);
  }
});

test('overlay capability is least-privilege and excludes opener:allow-open-url', () => {
  assert.deepEqual(OVERLAY_CAP.windows, ['computer-canvas', 'computer-hud', 'computer-confirm']);
  for (const perm of [
    'core:default',
    'core:window:allow-set-ignore-cursor-events',
    'core:window:allow-set-content-protected',
  ]) {
    assert.ok(OVERLAY_CAP.permissions.includes(perm), `missing ${perm}`);
  }
  assert.ok(!OVERLAY_CAP.permissions.includes('opener:allow-open-url'),
    'overlay capability must never grant opener:allow-open-url');
});

test('CSP connect-src includes ws://127.0.0.1:* and macOS plists carry required keys', () => {
  assert.match(TAURI_CONF.app.security.csp, /connect-src[^;]*ws:\/\/127\.0\.0\.1:\*/);
  for (const key of [
    'NSScreenCaptureUsageDescription',
    'NSMicrophoneUsageDescription',
    'NSAppleEventsUsageDescription',
  ]) {
    assert.ok(INFO_PLIST.includes(`<key>${key}</key>`), `Info.plist missing ${key}`);
  }
  for (const key of [
    'com.apple.security.app-sandbox',
    'com.apple.security.device.audio-input',
    'com.apple.security.automation.apple-events',
    'com.apple.security.network.client',
  ]) {
    assert.ok(ENTITLEMENTS.includes(`<key>${key}</key>`), `entitlements.plist missing ${key}`);
  }
});

test('ConfirmPill enforces 300ms anti-clickjacking grace timer and renders textContent only', async () => {
  const emitted = [];
  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html?mode=confirm',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.__TAURI__ = {
    event: {
      listen: async () => () => {},
      emit: async (name, payload) => { emitted.push({ name, payload }); },
    },
    core: { invoke: async () => ({}) },
  };
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  const allowBtn = window.document.getElementById('confirmAllow');
  const summaryEl = window.document.getElementById('confirmSummary');
  const appEl = window.document.getElementById('confirmApp');
  const sigilEl = window.document.getElementById('confirmSigil');

  // Even with grace_ms: 0, the 300 ms minimum floor must hold.
  hud.showConfirm({
    action_id: 'act-42',
    summary: '<img src=x onerror=alert(1)> Click Delete',
    target_app: '<b>Finder</b>',
    session_sigil: 'SIG7',
    grace_ms: 0,
  });

  // textContent-only: zero child elements injected.
  assert.equal(summaryEl.querySelectorAll('*').length, 0);
  assert.equal(appEl.querySelectorAll('*').length, 0);
  assert.equal(summaryEl.textContent, '<img src=x onerror=alert(1)> Click Delete');
  assert.equal(appEl.textContent, '<b>Finder</b>');
  assert.equal(sigilEl.textContent, 'SIG7');

  // Allow must start disabled and ignore premature clicks.
  assert.equal(allowBtn.disabled, true);
  assert.equal(hud.isArmed(), false);
  allowBtn.click();
  assert.equal(emitted.length, 0, 'Allow click fired before 300ms grace period');

  // Wait past the 300ms grace window.
  await new Promise((r) => setTimeout(r, 340));
  assert.equal(allowBtn.disabled, false);
  assert.equal(hud.isArmed(), true);

  allowBtn.click();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(emitted.length, 1);
  assert.equal(emitted[0].name, 'computer-confirm-decision');
  assert.deepEqual(
    JSON.parse(JSON.stringify(emitted[0].payload)),
    { action_id: 'act-42', decision: 'allow' },
  );
});

test('overlay-canvas converts NORM1000, evaluates Catmull-Rom, and sends first-frame auth', () => {
  const sent = [];
  const dom = new JSDOM(CANVAS_HTML, {
    url: 'http://tauri.localhost/overlay-canvas.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.HTMLCanvasElement.prototype.getContext = () => ({
    setTransform() {},
    clearRect() {},
  });
  window.requestAnimationFrame = () => 1;
  window.WebSocket = class FakeWebSocket {
    constructor(url) {
      this.url = url;
      this.listeners = {};
    }
    addEventListener(type, fn) {
      (this.listeners[type] ||= []).push(fn);
    }
    send(data) {
      sent.push(JSON.parse(data));
    }
    close() {}
    trigger(type, ev) {
      for (const fn of this.listeners[type] || []) fn(ev || {});
    }
  };
  window.eval(CANVAS_JS);

  const api = window.__PRAISONAI_OVERLAY_CANVAS__;
  assert.deepEqual(
    JSON.parse(JSON.stringify(api.norm1000ToPx(500, 250, 1000, 800))),
    { x: 500, y: 200 },
  );
  const curve = api.catmullRomPoints([{ x: 0, y: 0 }, { x: 10, y: 20 }, { x: 30, y: 10 }], 4);
  assert.ok(curve.length >= 9);

  const sock = api.connect('ws://127.0.0.1:9999/computer/overlay', 'secret-token');
  assert.ok(!sock.url.includes('secret-token'), 'token must never be in the WS URL');
  sock.trigger('open');
  assert.deepEqual(JSON.parse(JSON.stringify(sent)), [{ type: 'auth', token: 'secret-token' }]);
});

test('ConfirmPill clamps Infinity, NaN, negative, and 32-bit overflow grace_ms to [300, 10000]', () => {
  const scheduled = [];
  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html?mode=confirm',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.__TAURI__ = {
    event: { listen: async () => () => {}, emit: async () => {} },
    core: { invoke: async () => ({}) },
  };
  let nextTimerId = 1;
  window.setTimeout = (fn, delay) => {
    const id = nextTimerId++;
    scheduled.push({ id, delay, fn });
    return id;
  };
  window.clearTimeout = () => {};
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  const allowBtn = window.document.getElementById('confirmAllow');

  const cases = [
    [Infinity, 300],
    [-Infinity, 300],
    [NaN, 300],
    [-1, 300],
    [0, 300],
    [4294967296, 10000],
    [2147483648, 10000],
    [750, 750],
  ];

  for (const [inputGrace, expectedDelay] of cases) {
    scheduled.length = 0;
    hud.showConfirm({
      action_id: `act-${String(inputGrace)}`,
      summary: 'Confirm action',
      target_app: 'Finder',
      session_sigil: 'SIG1',
      grace_ms: inputGrace,
    });
    assert.equal(allowBtn.disabled, true, `Allow armed early for grace_ms=${inputGrace}`);
    assert.equal(hud.isArmed(), false, `HUD armed early for grace_ms=${inputGrace}`);
    assert.equal(scheduled.length, 1);
    assert.equal(
      scheduled[0].delay,
      expectedDelay,
      `grace_ms=${inputGrace} must clamp to ${expectedDelay}, got ${scheduled[0].delay}`,
    );
    assert.ok(
      Number.isFinite(scheduled[0].delay) && scheduled[0].delay >= 300 && scheduled[0].delay <= 10000,
      `delay out of [300, 10000] for grace_ms=${inputGrace}`,
    );
  }
  dom.window.close();
});

test('overlay-canvas supports kind=ink, kind=caption, and NormRect {x, y, width, height} boxes', () => {
  const drawOps = [];
  const dom = new JSDOM(CANVAS_HTML, {
    url: 'http://tauri.localhost/overlay-canvas.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  Object.defineProperty(window, 'innerWidth', { value: 1000, configurable: true });
  Object.defineProperty(window, 'innerHeight', { value: 800, configurable: true });
  window.HTMLCanvasElement.prototype.getContext = () => ({
    setTransform() {},
    clearRect() {},
    save() {},
    restore() {},
    beginPath() {},
    closePath() {},
    moveTo(x, y) { drawOps.push({ op: 'moveTo', x, y }); },
    lineTo(x, y) { drawOps.push({ op: 'lineTo', x, y }); },
    arcTo(x1, y1, x2, y2, r) { drawOps.push({ op: 'arcTo', x1, y1, x2, y2, r }); },
    arc() {},
    fill() { drawOps.push({ op: 'fill' }); },
    stroke() { drawOps.push({ op: 'stroke' }); },
    measureText(t) { return { width: String(t).length * 8 }; },
    fillText(text, x, y) { drawOps.push({ op: 'fillText', text, x, y }); },
  });
  window.requestAnimationFrame = () => 1;
  window.eval(CANVAS_JS);

  const api = window.__PRAISONAI_OVERLAY_CANVAS__;

  // 1. kind === 'ink' alias (both OverlayAnnotation NormPoint objects and [x, y] tuples)
  api.applyAnnotation({
    kind: 'ink',
    points: [{ x: 100, y: 100 }, { x: 250, y: 200 }, { x: 400, y: 150 }],
    color: '#a78bfa',
  });
  api.applyAnnotation({
    type: 'ink',
    points: [[50, 50], [150, 150]],
  });

  // 2. kind === 'caption' (Canvas2D floating pill toast via fillText)
  api.applyAnnotation({
    kind: 'caption',
    label: 'Click Submit in Safari',
    position: 'bottom',
  });

  // 3. 'box' with NormRect {x, y, width, height} (flat and nested rect) and legacy {x1, y1, x2, y2}
  api.applyAnnotation({
    kind: 'box',
    x: 100,
    y: 200,
    width: 300,
    height: 150,
    label: 'Flat NormRect',
  });
  api.applyAnnotation({
    kind: 'box',
    rect: { x: 50, y: 60, width: 200, height: 100 },
    label: 'Nested NormRect',
  });
  api.applyAnnotation({
    type: 'box',
    x1: 10,
    y1: 20,
    x2: 110,
    y2: 120,
    label: 'Legacy Box',
  });

  const anns = JSON.parse(JSON.stringify(api.getAnnotations()));
  assert.equal(anns.length, 6);
  assert.equal(anns[0].type, 'stroke');
  assert.equal(anns[0].points.length, 3);
  assert.equal(anns[1].type, 'stroke');
  assert.equal(anns[1].points.length, 2);
  assert.equal(anns[2].type, 'caption');
  assert.equal(anns[2].text, 'Click Submit in Safari');
  assert.equal(anns[3].type, 'box');
  assert.equal(anns[3].x1, 100);
  assert.equal(anns[3].y1, 200);
  assert.equal(anns[3].x2, 400);
  assert.equal(anns[3].y2, 350);
  assert.equal(anns[4].type, 'box');
  assert.equal(anns[4].x1, 50);
  assert.equal(anns[4].y1, 60);
  assert.equal(anns[4].x2, 250);
  assert.equal(anns[4].y2, 160);
  assert.equal(anns[5].type, 'box');
  assert.equal(anns[5].x1, 10);
  assert.equal(anns[5].y1, 20);
  assert.equal(anns[5].x2, 110);
  assert.equal(anns[5].y2, 120);

  // Trigger a render pass and assert Canvas2D ink strokes + caption fillText ran cleanly.
  api.renderFrame(window.performance.now());
  const captionTexts = drawOps.filter((d) => d.op === 'fillText').map((d) => d.text);
  assert.ok(captionTexts.includes('Click Submit in Safari'), 'caption text was not rendered via Canvas2D fillText');
  assert.ok(captionTexts.includes('Flat NormRect'), 'Flat NormRect box label was not rendered');
  assert.ok(captionTexts.includes('Nested NormRect'), 'Nested NormRect box label was not rendered');
  assert.ok(drawOps.filter((d) => d.op === 'lineTo').length >= 10, 'ink Catmull-Rom stroke did not emit curve segments');
});

test('main UI index.html routes all engine fetches through engineFetch with Bearer token', () => {
  const indexHtml = readFileSync(new URL('../../ui/index.html', import.meta.url), 'utf8');
  const scriptCode = indexHtml
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|[^:])\/\/[^\n]*/g, '$1');
  assert.match(scriptCode, /function\s+engineFetch\s*\(/, 'index.html missing engineFetch helper');
  // Every fetch( call outside engineFetch itself must go through engineFetch(.
  const rawFetches = [...scriptCode.matchAll(/(?<!engine)\bfetch\s*\(/gi)];
  assert.equal(
    rawFetches.length,
    2,
    `expected only the 2 fetch() calls inside engineFetch, found ${rawFetches.length}`,
  );
});

test('overlay HUD detects RTL/i18n locales (EN, AR, HE, ES, FR, DE, JA, ZH) and overlay.css uses logical properties', () => {
  // Verify CSS logical properties in overlay.css.
  assert.match(OVERLAY_CSS, /\binset-inline\s*:/, 'overlay.css missing inset-inline logical property');
  assert.match(OVERLAY_CSS, /\bmargin-inline/, 'overlay.css missing margin-inline logical property');
  assert.match(OVERLAY_CSS, /\bpadding-inline/, 'overlay.css missing padding-inline logical property');

  // Arabic navigator.language -> dir='rtl' and localized textContent.
  const domAr = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html?mode=confirm',
    runScripts: 'outside-only',
  });
  Object.defineProperty(domAr.window.navigator, 'language', { value: 'ar-SA', configurable: true });
  domAr.window.__TAURI__ = {
    event: { listen: async () => () => {}, emit: async () => {} },
    core: { invoke: async () => ({}) },
  };
  domAr.window.eval(HUD_JS);

  assert.equal(domAr.window.document.documentElement.dir, 'rtl');
  assert.equal(domAr.window.document.documentElement.lang, 'ar');
  const hudAr = domAr.window.__PRAISONAI_OVERLAY_HUD__;
  assert.equal(hudAr.getLocale(), 'ar');
  for (const code of ['en', 'ar', 'he', 'es', 'fr', 'de', 'ja', 'zh']) {
    assert.ok(hudAr.LOCALES[code], `missing locale dictionary for ${code}`);
  }
  assert.equal(domAr.window.document.getElementById('confirmAllow').textContent, hudAr.LOCALES.ar.allow);
  assert.equal(domAr.window.document.getElementById('confirmDeny').textContent, hudAr.LOCALES.ar.deny);
  assert.equal(domAr.window.document.getElementById('confirmTitle').querySelectorAll('*').length, 0);

  // Hebrew -> rtl; Japanese -> ltr.
  hudAr.setLocale('he-IL');
  assert.equal(domAr.window.document.documentElement.dir, 'rtl');
  assert.equal(domAr.window.document.getElementById('hudStop').textContent, hudAr.LOCALES.he.stop);

  hudAr.setLocale('ja-JP');
  assert.equal(domAr.window.document.documentElement.dir, 'ltr');
  assert.equal(domAr.window.document.getElementById('confirmTitle').textContent, hudAr.LOCALES.ja.confirmTitle);
});

test('ConfirmPill SVG countdown ring pauses on hover (mouseenter/mouseleave) and auto-denies at 0', async () => {
  const emitted = [];
  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html?mode=confirm',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.__TAURI__ = {
    event: {
      listen: async () => () => {},
      emit: async (name, payload) => { emitted.push({ name, payload }); },
    },
    core: { invoke: async () => ({}) },
  };
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  const pill = window.document.getElementById('confirmPill');
  const arc = window.document.getElementById('confirmCountdownArc');
  const countdownEl = window.document.getElementById('confirmCountdown');
  const allowBtn = window.document.getElementById('confirmAllow');

  hud.showConfirm({
    action_id: 'act-timeout-1',
    summary: 'Delete draft',
    target_app: 'Mail',
    session_sigil: 'S9',
    grace_ms: 300,
    timeout_s: 0.25,
  });

  // Still disarmed initially (anti-clickjacking grace preserved) and SVG ring initialized.
  assert.equal(allowBtn.disabled, true);
  assert.ok(Number(arc.getAttribute('stroke-dasharray')) > 60);
  const initialOffset = Number(arc.getAttribute('stroke-dashoffset'));
  assert.equal(initialOffset, 0);

  // Hover immediately -> pauses countdown so it must NOT auto-deny during hover.
  pill.dispatchEvent(new window.MouseEvent('mouseenter'));
  assert.equal(hud.isCountdownPaused(), true);
  assert.ok(countdownEl.classList.contains('is-paused'));

  await new Promise((r) => setTimeout(r, 320));
  assert.equal(emitted.length, 0, 'countdown must stay paused while hovered');
  assert.ok(hud.getRemainingMs() > 100, 'remaining time should not drain while hovered');

  // Unhover -> resumes countdown and auto-denies once timeout expires.
  pill.dispatchEvent(new window.MouseEvent('mouseleave'));
  assert.equal(hud.isCountdownPaused(), false);
  assert.ok(!countdownEl.classList.contains('is-paused'));

  await new Promise((r) => setTimeout(r, 420));
  assert.equal(emitted.length, 1, 'countdown should auto-deny after reaching 0');
  assert.equal(emitted[0].name, 'computer-confirm-decision');
  assert.deepEqual(
    JSON.parse(JSON.stringify(emitted[0].payload)),
    { action_id: 'act-timeout-1', decision: 'deny' },
  );
  assert.ok(Number(arc.getAttribute('stroke-dashoffset')) > initialOffset);
});

test('overlay-canvas renders circle, ellipse, and point primitives and mirrors RTL ctx.direction', () => {
  const drawOps = [];
  const dom = new JSDOM(CANVAS_HTML, {
    url: 'http://tauri.localhost/overlay-canvas.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  Object.defineProperty(window.navigator, 'language', { value: 'he-IL', configurable: true });
  Object.defineProperty(window, 'innerWidth', { value: 1000, configurable: true });
  Object.defineProperty(window, 'innerHeight', { value: 800, configurable: true });

  const mockCtx = {
    direction: 'ltr',
    setTransform() {},
    clearRect() {},
    save() {},
    restore() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    arcTo() {},
    arc(x, y, r) { drawOps.push({ op: 'arc', x, y, r }); },
    ellipse(x, y, rx, ry) { drawOps.push({ op: 'ellipse', x, y, rx, ry }); },
    fill() { drawOps.push({ op: 'fill' }); },
    stroke() { drawOps.push({ op: 'stroke' }); },
    measureText(t) { return { width: String(t).length * 8 }; },
    fillText(text, x, y) { drawOps.push({ op: 'fillText', text, x, y, direction: mockCtx.direction }); },
  };
  window.HTMLCanvasElement.prototype.getContext = () => mockCtx;
  window.requestAnimationFrame = () => 1;
  window.eval(CANVAS_JS);

  assert.equal(window.document.documentElement.dir, 'rtl');
  const api = window.__PRAISONAI_OVERLAY_CANVAS__;

  api.applyAnnotation({ kind: 'circle', x: 500, y: 500, radius: 50, label: 'Target Circle' });
  api.applyAnnotation({ kind: 'ellipse', x: 200, y: 300, rx: 80, ry: 40, label: 'Target Ellipse' });
  api.applyAnnotation({ kind: 'point', x: 750, y: 250, radius: 10, label: 'Click Here' });

  const anns = JSON.parse(JSON.stringify(api.getAnnotations()));
  assert.deepEqual(anns.map((a) => a.type), ['circle', 'ellipse', 'point']);

  api.renderFrame(window.performance.now());

  const arcs = drawOps.filter((d) => d.op === 'arc');
  const ellipses = drawOps.filter((d) => d.op === 'ellipse');
  const texts = drawOps.filter((d) => d.op === 'fillText');

  // circle draws 1 arc, point draws 2 arcs (halo + dot) => >= 3 arcs total.
  assert.ok(arcs.length >= 3, `expected >= 3 arc calls for circle + point, got ${arcs.length}`);
  assert.equal(ellipses.length, 1, 'expected 1 ellipse draw call');
  assert.deepEqual(
    texts.map((t) => t.text),
    ['Click Here', 'Target Ellipse', 'Target Circle'],
  );
  for (const t of texts) {
    assert.equal(t.direction, 'rtl', `expected ctx.direction='rtl' for ${t.text}`);
  }
});
