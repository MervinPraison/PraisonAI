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
    assert.doesNotMatch(code, /setAttribute\(\s*['"]style['"]/i,
      `${name} must never set inline style attribute`);
    assert.doesNotMatch(code, /\.style\./,
      `${name} must use CSS classes, never inline .style.* mutations`);
  }
});

test('overlay capability is least-privilege and excludes opener:allow-open-url', () => {
  assert.deepEqual(
    OVERLAY_CAP.windows,
    ['computer-canvas', 'computer-canvas-*', 'computer-hud', 'computer-confirm'],
  );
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

test('HUD Pause/Resume is localized in all 8 LOCALES, toggles trust state, and controls Privacy/Multi-Display chips', async () => {
  const emitted = [];
  const invoked = [];
  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.__TAURI__ = {
    event: {
      listen: async () => () => {},
      emit: async (name, payload) => { emitted.push({ name, payload }); },
    },
    core: {
      invoke: async (cmd, args) => { invoked.push({ cmd, args }); return {}; },
    },
  };
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  const capsule = window.document.getElementById('hudCapsule');
  const statusEl = window.document.getElementById('hudStatus');
  const pauseBtn = window.document.getElementById('hud-pause');
  const privacyChip = window.document.getElementById('hud-privacy');
  const elsewhereBadge = window.document.getElementById('hud-confirm-elsewhere');

  assert.ok(pauseBtn, '#hud-pause button missing');
  assert.ok(privacyChip, '#hud-privacy chip missing');
  assert.ok(elsewhereBadge, '#hud-confirm-elsewhere badge missing');
  assert.ok(privacyChip.classList.contains('is-hidden'), 'Privacy Shield must start hidden');
  assert.ok(elsewhereBadge.classList.contains('is-hidden'), 'Multi-display badge must start hidden');

  // Verify Pause, Resume, Deny (Esc), and 4 trust states exist in all 8 LOCALES.
  for (const code of ['en', 'ar', 'he', 'es', 'fr', 'de', 'ja', 'zh']) {
    const dict = hud.LOCALES[code];
    assert.ok(dict.pause && dict.pause.trim().length > 0, `${code} missing pause label`);
    assert.ok(dict.resume && dict.resume.trim().length > 0, `${code} missing resume label`);
    assert.ok(dict.deny.includes('Esc'), `${code} deny label must include (Esc)`);
    assert.ok(dict.stateGuide && dict.stateConfirm && dict.stateDrive && dict.statePaused,
      `${code} missing 4-state trust labels`);
    hud.setLocale(code);
    assert.equal(pauseBtn.textContent, dict.pause);
  }
  hud.setLocale('en');

  // Verify 4-state trust language transitions + Privacy Shield + Multi-Display badge.
  hud.updateHud({ trust_state: 'guide', session_sigil: 'A1B2' });
  assert.equal(hud.getTrustState(), 'guide');
  assert.ok(capsule.classList.contains('state-guide'));
  assert.equal(statusEl.textContent, "Observing · won't click");

  hud.updateHud({ trust_state: 'confirm', confirm_elsewhere_display: 2 });
  assert.equal(hud.getTrustState(), 'confirm');
  assert.ok(capsule.classList.contains('state-confirm'));
  assert.equal(statusEl.textContent, 'Waiting for approval');
  assert.ok(!elsewhereBadge.classList.contains('is-hidden'));
  assert.ok(elsewhereBadge.textContent.includes('2'));

  hud.updateHud({ trust_state: 'drive', privacy_masked: true });
  assert.equal(hud.getTrustState(), 'drive');
  assert.ok(capsule.classList.contains('state-drive'));
  assert.equal(statusEl.textContent, 'Acting');
  assert.ok(!privacyChip.classList.contains('is-hidden'));
  assert.ok(elsewhereBadge.classList.contains('is-hidden'));

  // Clicking #hud-pause pauses and emits computer-hud-pause + invokes computer_hud_pause.
  pauseBtn.click();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(hud.isPaused(), true);
  assert.equal(hud.getTrustState(), 'paused');
  assert.equal(pauseBtn.textContent, 'Resume');
  assert.equal(pauseBtn.getAttribute('aria-pressed'), 'true');
  assert.equal(statusEl.textContent, 'Paused — you have control');
  assert.equal(emitted[0].name, 'computer-hud-pause');
  assert.equal(invoked.some((c) => c.cmd === 'computer_hud_pause'), true);

  // Clicking #hud-pause again resumes and emits computer-hud-resume + invokes computer_hud_resume.
  pauseBtn.click();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(hud.isPaused(), false);
  assert.equal(hud.getTrustState(), 'drive');
  assert.equal(pauseBtn.textContent, 'Pause');
  assert.equal(pauseBtn.getAttribute('aria-pressed'), 'false');
  assert.equal(emitted[1].name, 'computer-hud-resume');
  assert.equal(invoked.some((c) => c.cmd === 'computer_hud_resume'), true);
  dom.window.close();
});

test('ConfirmPill anti-keyjacking guard blocks bare Enter and Space from approving while Escape denies', async () => {
  const invoked = [];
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
    core: {
      invoke: async (cmd, args) => { invoked.push({ cmd, args }); return null; },
    },
  };
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  const allowBtn = window.document.getElementById('confirmAllow');
  const denyBtn = window.document.getElementById('confirmDeny');
  assert.equal(denyBtn.textContent, 'Deny (Esc)');

  hud.showConfirm({
    action_id: 'act-keyjack-1',
    summary: 'Send wire transfer',
    reason: 'Financial transaction',
    target_app: 'Safari',
    session_sigil: 'K9P1',
    grace_ms: 300,
    timeout_s: 30,
  });

  // During 300ms grace window, .is-arming is active.
  assert.ok(allowBtn.classList.contains('is-arming'), 'Allow button must carry .is-arming during grace');
  const reasonEl = window.document.getElementById('confirm-reason');
  assert.equal(reasonEl.textContent, 'Financial transaction');
  assert.ok(!reasonEl.classList.contains('is-hidden'));

  // Wait past grace window so Allow is armed and focused.
  await new Promise((r) => setTimeout(r, 340));
  assert.equal(hud.isArmed(), true);
  assert.ok(!allowBtn.classList.contains('is-arming'), '.is-arming must clear once armed');
  allowBtn.focus();

  // Bare Enter and Space on document AND on focused Allow button must NEVER approve.
  for (const [target, key, code] of [
    [window.document, 'Enter', 'Enter'],
    [window.document, ' ', 'Space'],
    [allowBtn, 'Enter', 'Enter'],
    [allowBtn, ' ', 'Space'],
    [allowBtn, 'Spacebar', 'Space'],
  ]) {
    const ev = new window.KeyboardEvent('keydown', { key, code, bubbles: true, cancelable: true });
    target.dispatchEvent(ev);
    assert.equal(ev.defaultPrevented, true, `${key} must be defaultPrevented on ConfirmPill`);
  }

  await new Promise((r) => setTimeout(r, 15));
  const respondCalls = invoked.filter((c) => c.cmd === 'computer_confirm_respond');
  assert.equal(respondCalls.length, 0, 'Enter/Space must NEVER invoke computer_confirm_respond');
  assert.equal(emitted.length, 0, 'Enter/Space must NEVER emit computer-confirm-decision');

  // Escape denies cleanly.
  window.document.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
  await new Promise((r) => setTimeout(r, 15));
  const afterEsc = invoked.filter((c) => c.cmd === 'computer_confirm_respond');
  assert.equal(afterEsc.length, 1);
  assert.deepEqual(
    JSON.parse(JSON.stringify(afterEsc[0].args)),
    { actionId: 'act-keyjack-1', approved: false, reason: 'escape_key' },
  );
  dom.window.close();
});

test('ConfirmPill pulls computer_confirm_pending on mount and calls computer_confirm_respond (with emit fallback)', async () => {
  const invoked = [];
  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  // Simulate ConfirmPill window identified via window.name === 'computer-confirm'.
  window.name = 'computer-confirm';
  window.__TAURI__ = {
    event: {
      listen: async () => () => {},
      emit: async () => {},
    },
    core: {
      invoke: async (cmd, args) => {
        invoked.push({ cmd, args });
        if (cmd === 'computer_confirm_pending') {
          return {
            action_id: 'act-pending-99',
            summary: 'Click Confirm Purchase',
            reason: 'Sensitive action',
            target_app: 'Chrome',
            session_sigil: 'PEND',
            grace_ms: 300,
            timeout_s: 12,
          };
        }
        return {};
      },
    },
  };
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  await hud.pendingReady;

  assert.equal(invoked[0].cmd, 'computer_confirm_pending');
  assert.equal(window.document.getElementById('confirmSummary').textContent, 'Click Confirm Purchase');
  assert.equal(window.document.getElementById('confirm-reason').textContent, 'Sensitive action');
  // timeout_s: 12 <= 15s -> countdown urgency ramp .is-warn must be set.
  assert.ok(window.document.getElementById('confirmCountdown').classList.contains('is-warn'));

  // Wait past grace window and click Allow -> calls computer_confirm_respond.
  await new Promise((r) => setTimeout(r, 340));
  window.document.getElementById('confirmAllow').click();
  await new Promise((r) => setTimeout(r, 10));

  const respond = invoked.find((c) => c.cmd === 'computer_confirm_respond');
  assert.ok(respond, 'Allow click must invoke computer_confirm_respond');
  assert.deepEqual(
    JSON.parse(JSON.stringify(respond.args)),
    { actionId: 'act-pending-99', approved: true, reason: 'user_allow' },
  );

  // Also check urgent threshold (<= 5s -> .is-urgent) and graceful fallback when invoke is absent.
  const emittedFallback = [];
  const domFallback = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html?mode=confirm',
    runScripts: 'outside-only',
  });
  domFallback.window.__TAURI__ = {
    event: {
      listen: async () => () => {},
      emit: async (name, payload) => { emittedFallback.push({ name, payload }); },
    },
  };
  domFallback.window.eval(HUD_JS);
  const hudFallback = domFallback.window.__PRAISONAI_OVERLAY_HUD__;
  hudFallback.showConfirm({
    action_id: 'act-urgent-5',
    summary: 'Delete folder',
    target_app: 'Finder',
    session_sigil: 'URG5',
    grace_ms: 300,
    timeout_s: 4,
  });
  assert.ok(domFallback.window.document.getElementById('confirmCountdown').classList.contains('is-urgent'));
  domFallback.window.document.getElementById('confirmDeny').click();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(emittedFallback.length, 1);
  assert.deepEqual(
    JSON.parse(JSON.stringify(emittedFallback[0].payload)),
    { action_id: 'act-urgent-5', decision: 'deny' },
  );

  dom.window.close();
  domFallback.window.close();
});

test('overlay-canvas supports selective clear(annotation_id), per-display filtering, and 4-state perimeter border', () => {
  const borderStrokes = [];
  const dom = new JSDOM(CANVAS_HTML, {
    url: 'http://tauri.localhost/overlay-canvas.html?display_id=2',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  Object.defineProperty(window, 'innerWidth', { value: 1200, configurable: true });
  Object.defineProperty(window, 'innerHeight', { value: 800, configurable: true });

  const mockCtx = {
    strokeStyle: '',
    lineWidth: 0,
    globalAlpha: 1,
    setTransform() {},
    clearRect() {},
    save() {},
    restore() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    arcTo() {},
    arc() {},
    fill() {},
    stroke() {},
    strokeRect(x, y, w, h) {
      borderStrokes.push({
        x,
        y,
        w,
        h,
        strokeStyle: mockCtx.strokeStyle,
        lineWidth: mockCtx.lineWidth,
        globalAlpha: mockCtx.globalAlpha,
      });
    },
    measureText(t) { return { width: String(t).length * 8 }; },
    fillText() {},
  };
  window.HTMLCanvasElement.prototype.getContext = () => mockCtx;
  window.requestAnimationFrame = () => 1;
  window.eval(CANVAS_JS);

  const api = window.__PRAISONAI_OVERLAY_CANVAS__;
  assert.equal(api.getDisplayId(), '2');

  // Frame for another display (display_id: 1) must be ignored.
  api.applyAnnotation({ kind: 'box', annotation_id: 'other-disp', display_id: 1, x: 10, y: 10, width: 50, height: 50 });
  assert.equal(api.getAnnotations().length, 0, 'frame for display 1 must be filtered out on display 2');

  // Frames for display 2 and broadcast frames (no display_id) are accepted.
  api.applyAnnotation({ kind: 'box', annotation_id: 'keep-1', display_id: '2', x: 10, y: 10, width: 100, height: 100 });
  api.applyAnnotation({ kind: 'box', annotation_id: 'drop-2', x: 200, y: 200, width: 100, height: 100 });
  api.applyAnnotation({ kind: 'point', annotation_id: 'keep-3', display_id: 2, x: 500, y: 500 });
  assert.equal(api.getAnnotations().length, 3);

  // Selective clear removes ONLY 'drop-2', leaving 'keep-1' and 'keep-3' intact.
  api.clear('drop-2');
  assert.deepEqual(Array.from(api.getAnnotations(), (a) => a.id), ['keep-1', 'keep-3']);

  // Also test selective clear via applyAnnotation({ kind: 'clear', annotation_id: 'keep-1' }).
  api.applyAnnotation({ kind: 'clear', annotation_id: 'keep-1' });
  assert.deepEqual(Array.from(api.getAnnotations(), (a) => a.id), ['keep-3']);

  // Full clear with no ID removes everything.
  api.clear();
  assert.equal(api.getAnnotations().length, 0);

  // Idle state draws NO perimeter border.
  api.renderFrame(100);
  assert.equal(borderStrokes.length, 0);

  // Active 4 trust states draw 1.5px perimeter borders in their exact colors.
  const expectedColors = {
    guide: '#38bdf8',
    confirm: '#6366f1',
    drive: '#22c55e',
    paused: '#f59e0b',
  };
  for (const [state, color] of Object.entries(expectedColors)) {
    borderStrokes.length = 0;
    api.setTrustState(state);
    api.renderFrame(200);
    assert.equal(borderStrokes.length, 1, `expected 1.5px border for ${state}`);
    assert.equal(borderStrokes[0].strokeStyle, color);
    assert.equal(borderStrokes[0].lineWidth, 1.5);
  }
  dom.window.close();
});

test('overlay-canvas uses dt-normalized cursor damping, stops idle rAF on convergence, and honors reduced motion', () => {
  assert.match(CANVAS_JS, /1\s*-\s*Math\.exp\(/, 'overlay-canvas.js must use dt-normalized exponential damping');
  assert.doesNotMatch(CANVAS_JS, /\*\s*0\.28\b/, 'frame-rate-dependent * 0.28 lerp must be removed');

  let reducedMotion = false;
  const rafQueue = [];
  let nextRaf = 1;
  const dom = new JSDOM(CANVAS_HTML, {
    url: 'http://tauri.localhost/overlay-canvas.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  Object.defineProperty(window, 'innerWidth', { value: 1000, configurable: true });
  Object.defineProperty(window, 'innerHeight', { value: 800, configurable: true });
  window.matchMedia = (query) => ({
    matches: query.includes('prefers-reduced-motion') ? reducedMotion : false,
  });
  window.HTMLCanvasElement.prototype.getContext = () => ({
    setTransform() {},
    clearRect() {},
    save() {},
    restore() {},
    translate() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    arcTo() {},
    arc() {},
    fill() {},
    stroke() {},
    measureText(t) { return { width: String(t).length * 8 }; },
    fillText() {},
  });
  window.requestAnimationFrame = (cb) => {
    const id = nextRaf++;
    rafQueue.push({ id, cb });
    return id;
  };
  window.eval(CANVAS_JS);

  const api = window.__PRAISONAI_OVERLAY_CANVAS__;
  // Initially idle: no rAF loop running.
  assert.equal(api.isLoopRunning(), false);

  // Move cursor from (500, 500) to (900, 500): loop starts and converges at 120Hz (8.33ms steps).
  api.applyAnnotation({ type: 'cursor', point: { x: 900, y: 500 }, visible: true });
  assert.equal(api.isLoopRunning(), true);

  let tMs = 1000;
  let steps = 0;
  while (rafQueue.length > 0 && steps < 200) {
    const { cb } = rafQueue.shift();
    tMs += 1000 / 120;
    cb(tMs);
    steps += 1;
  }

  // Must have converged cleanly and STOPPED scheduling rAF (zero idle GPU burn).
  assert.ok(steps > 2 && steps < 120, `expected smooth convergence within <120 120Hz frames, got ${steps}`);
  assert.equal(api.isLoopRunning(), false, 'idle rAF must stop once cursor converges and annotations are empty');
  assert.equal(rafQueue.length, 0);
  assert.equal(api.getCursor().x, 900);

  // Next cursor event restarts rAF cleanly.
  api.applyAnnotation({ type: 'cursor', point: { x: 100, y: 100 }, visible: true });
  assert.equal(api.isLoopRunning(), true);

  // Under prefers-reduced-motion: reduce, cursor snaps immediately and stops rAF after 1 paint.
  reducedMotion = true;
  rafQueue.length = 0;
  api.applyAnnotation({ type: 'cursor', point: { x: 250, y: 750 }, visible: true });
  assert.equal(api.getCursor().x, 250);
  assert.equal(api.getCursor().y, 750);
  api.renderFrame(tMs + 16);
  assert.equal(api.isLoopRunning(), false);
  dom.window.close();
});

test('overlay.css includes prefers-reduced-motion, prefers-contrast: more, forced-colors: active, light theme, and 2-line clamp', () => {
  assert.match(OVERLAY_CSS, /@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)/);
  assert.match(OVERLAY_CSS, /@media\s*\(\s*prefers-contrast\s*:\s*more\s*\)/);
  assert.match(OVERLAY_CSS, /@media\s*\(\s*forced-colors\s*:\s*active\s*\)/);
  assert.match(OVERLAY_CSS, /@media\s*\(\s*prefers-color-scheme\s*:\s*light\s*\)/);
  assert.match(OVERLAY_CSS, /-webkit-line-clamp\s*:\s*2/);
  assert.match(OVERLAY_CSS, /:focus-visible/);
  assert.match(OVERLAY_CSS, /\.btn-allow\.is-arming/);
});

test('HUD Pause/Resume awaits invoke, disables button while in flight, and keeps prior label intact on rejection', async () => {
  const emitted = [];
  const listeners = {};
  let resolveInvoke = null;
  let rejectInvoke = null;
  const invokeCalls = [];

  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.__TAURI__ = {
    event: {
      listen: async (name, cb) => {
        (listeners[name] ||= []).push(cb);
        return () => {};
      },
      emit: async (name, payload) => { emitted.push({ name, payload }); },
    },
    core: {
      invoke: (cmd) => {
        if (cmd === 'computer_hud_current_state') {
          return Promise.resolve({});
        }
        invokeCalls.push(cmd);
        return new Promise((res, rej) => {
          resolveInvoke = res;
          rejectInvoke = rej;
        });
      },
    },
  };
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  const capsule = window.document.getElementById('hudCapsule');
  const statusEl = window.document.getElementById('hudStatus');
  const pauseBtn = window.document.getElementById('hud-pause');
  const privacyChip = window.document.getElementById('hud-privacy');

  hud.updateHud({ trust_state: 'drive' });
  assert.equal(hud.isPaused(), false);
  assert.equal(pauseBtn.textContent, 'Pause');

  // 1. Click Pause: must disable button and NOT flip label while invoke is pending.
  pauseBtn.click();
  assert.equal(invokeCalls.length, 1);
  assert.equal(invokeCalls[0], 'computer_hud_pause');
  assert.equal(pauseBtn.disabled, true);
  assert.equal(pauseBtn.getAttribute('aria-busy'), 'true');
  assert.equal(hud.isPaused(), false, 'must not flip paused state before invoke resolves');
  assert.equal(pauseBtn.textContent, 'Pause', 'label must stay Pause while in flight');
  assert.equal(emitted.length, 0);

  // Double-click while in flight is ignored.
  pauseBtn.click();
  assert.equal(invokeCalls.length, 1);

  // 2. Reject invoke: prior label & trust state remain intact, inline error surfaced safely.
  rejectInvoke(new Error('<b>engine down</b>'));
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(pauseBtn.disabled, false);
  assert.equal(pauseBtn.getAttribute('aria-busy'), null);
  assert.equal(hud.isPaused(), false);
  assert.equal(hud.getTrustState(), 'drive');
  assert.equal(pauseBtn.textContent, 'Pause');
  assert.equal(pauseBtn.getAttribute('aria-pressed'), 'false');
  assert.equal(emitted.length, 0, 'must not emit pause event when invoke rejects');
  assert.ok(statusEl.classList.contains('is-error'));
  assert.ok(capsule.classList.contains('has-error'));
  assert.ok(statusEl.textContent.includes('engine down'));
  assert.equal(statusEl.querySelectorAll('*').length, 0, 'error must render via textContent only');

  // 3. Resolve invoke with { ok: true }: now flips to Paused / Resume and clears error class.
  pauseBtn.click();
  assert.equal(invokeCalls.length, 2);
  resolveInvoke({ ok: true, paused: true, state: 'paused' });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(pauseBtn.disabled, false);
  assert.equal(hud.isPaused(), true);
  assert.equal(hud.getTrustState(), 'paused');
  assert.equal(pauseBtn.textContent, 'Resume');
  assert.equal(pauseBtn.getAttribute('aria-pressed'), 'true');
  assert.ok(!statusEl.classList.contains('is-error'));
  assert.equal(emitted.length, 1);
  assert.equal(emitted[0].name, 'computer-hud-pause');

  // 4. Resume returning { ok: false, error } must keep Resume label intact and show error.
  pauseBtn.click();
  assert.equal(invokeCalls[2], 'computer_hud_resume');
  resolveInvoke({ ok: false, error: 'session locked' });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(hud.isPaused(), true);
  assert.equal(pauseBtn.textContent, 'Resume');
  assert.ok(statusEl.textContent.includes('session locked'));

  // 5. computer-hud-state event updates HUD trust state, message, and privacy shield immediately.
  assert.ok(listeners['computer-hud-state']?.length >= 1);
  listeners['computer-hud-state'][0]({
    payload: {
      state: 'drive',
      message: 'Clicking Save',
      privacy_masked: true,
    },
  });
  assert.equal(hud.getTrustState(), 'drive');
  assert.equal(hud.isPaused(), false);
  assert.equal(statusEl.textContent, 'Clicking Save');
  assert.ok(!statusEl.classList.contains('is-error'));
  assert.ok(!privacyChip.classList.contains('is-hidden'));

  dom.window.close();
});

test('HUD red Stop button invokes computer_emergency_stop first and only falls back to computer_overlay_close', async () => {
  // 1) Primary path: computer_emergency_stop succeeds -> computer_overlay_close is NOT called
  const invokedPrimary = [];
  const emittedPrimary = [];
  const dom1 = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html',
    runScripts: 'outside-only',
  });
  dom1.window.__TAURI__ = {
    event: {
      listen: async () => () => {},
      emit: async (name, payload) => { emittedPrimary.push({ name, payload }); },
    },
    core: {
      invoke: async (cmd, args) => {
        if (cmd === 'computer_hud_current_state') return {};
        invokedPrimary.push({ cmd, args });
        return { ok: true };
      },
    },
  };
  dom1.window.eval(HUD_JS);
  dom1.window.document.getElementById('hudStop').click();
  await new Promise((r) => setTimeout(r, 15));

  assert.equal(invokedPrimary.length, 1);
  assert.equal(invokedPrimary[0].cmd, 'computer_emergency_stop');
  assert.deepEqual(
    JSON.parse(JSON.stringify(invokedPrimary[0].args)),
    { reason: 'hud_stop' },
  );
  assert.ok(emittedPrimary.some((e) => e.name === 'computer-overlay-stop'));
  dom1.window.close();

  // 2) Fallback path: computer_emergency_stop rejects -> falls back to computer_overlay_close
  const invokedFallback = [];
  const dom2 = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html',
    runScripts: 'outside-only',
  });
  dom2.window.__TAURI__ = {
    event: {
      listen: async () => () => {},
      emit: async () => {},
    },
    core: {
      invoke: async (cmd, args) => {
        if (cmd === 'computer_hud_current_state') return {};
        invokedFallback.push({ cmd, args });
        if (cmd === 'computer_emergency_stop') {
          throw new Error('command unavailable');
        }
        return {};
      },
    },
  };
  dom2.window.eval(HUD_JS);
  dom2.window.document.getElementById('hudStop').click();
  await new Promise((r) => setTimeout(r, 15));

  assert.deepEqual(
    invokedFallback.map((c) => c.cmd),
    ['computer_emergency_stop', 'computer_overlay_close'],
  );
  dom2.window.close();
});

test('ConfirmPill stops countdown on computer-confirm-reset and guards Deny double-click', async () => {
  const listeners = {};
  const invoked = [];
  const emitted = [];
  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html?mode=confirm',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.__TAURI__ = {
    event: {
      listen: async (name, cb) => {
        (listeners[name] ||= []).push(cb);
        return () => {};
      },
      emit: async (name, payload) => { emitted.push({ name, payload }); },
    },
    core: {
      invoke: async (cmd, args) => {
        invoked.push({ cmd, args });
        return {};
      },
    },
  };
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  const denyBtn = window.document.getElementById('confirmDeny');

  // 1) computer-confirm-reset stops 50ms countdownInterval immediately and prevents auto-deny
  assert.ok(listeners['computer-confirm-reset']?.length >= 1, 'must listen for computer-confirm-reset');
  hud.showConfirm({
    action_id: 'act-reset-1',
    summary: 'Delete temp file',
    target_app: 'Finder',
    session_sigil: 'RST1',
    grace_ms: 300,
    timeout_s: 0.15,
  });
  assert.equal(hud.isCountdownRunning(), true);
  listeners['computer-confirm-reset'][0]({ payload: {} });
  assert.equal(hud.isCountdownRunning(), false, 'computer-confirm-reset must stop countdownInterval immediately');

  await new Promise((r) => setTimeout(r, 220));
  assert.equal(emitted.length, 0, 'reset confirm must never auto-deny');

  // 2) Double-clicking Deny disables button and emits ONLY ONE decision (never actionId: null)
  hud.showConfirm({
    action_id: 'act-dbl-1',
    summary: 'Run command',
    target_app: 'Terminal',
    session_sigil: 'DBL1',
    grace_ms: 300,
    timeout_s: 30,
  });
  assert.equal(denyBtn.disabled, false);
  denyBtn.click();
  assert.equal(denyBtn.disabled, true, 'Deny button must disable immediately on click');
  denyBtn.click();
  await new Promise((r) => setTimeout(r, 15));

  const responds = invoked.filter((c) => c.cmd === 'computer_confirm_respond');
  assert.equal(responds.length, 1, 'double-clicking Deny must send exactly one response');
  assert.equal(responds[0].args.actionId, 'act-dbl-1');
  assert.equal(emitted.length, 1);
  dom.window.close();
});

test('overlay-canvas stale socket close does not reset newer socket auth and overlay.css defines HUD error/paused styles', () => {
  assert.match(OVERLAY_CSS, /\.hud-pause\.is-paused\b/);
  assert.match(OVERLAY_CSS, /\.hud-status\.is-error\b/);
  assert.match(OVERLAY_CSS, /\.hud-capsule\.has-error\b/);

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
    send() {}
    close() {}
    trigger(type, ev) {
      for (const fn of this.listeners[type] || []) fn(ev || {});
    }
  };
  window.eval(CANVAS_JS);

  const api = window.__PRAISONAI_OVERLAY_CANVAS__;
  const sock1 = api.connect('ws://127.0.0.1:9999/computer/overlay', 'tok-1');
  const sock2 = api.connect('ws://127.0.0.1:9999/computer/overlay', 'tok-2');
  sock2.trigger('open');
  sock2.trigger('message', { data: JSON.stringify({ type: 'auth_ok' }) });
  // Late close from stale sock1 must NOT de-authenticate active sock2
  sock1.trigger('close');
  sock2.trigger('message', { data: JSON.stringify({ kind: 'point', x: 500, y: 500 }) });
  assert.equal(api.getAnnotations().length, 1, 'stale socket close must not de-authenticate active socket');
  dom.window.close();
});

test('overlay-canvas renders labels on pulse/arrow, supports highlight alias, review/dry-run borders, and mount hydration', async () => {
  const drawOps = [];
  const borderStrokes = [];
  const dom = new JSDOM(CANVAS_HTML, {
    url: 'http://tauri.localhost/overlay-canvas.html?display_id=1&trust_state=review',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  Object.defineProperty(window, 'innerWidth', { value: 1200, configurable: true });
  Object.defineProperty(window, 'innerHeight', { value: 800, configurable: true });
  const mockCtx = {
    strokeStyle: '',
    fillStyle: '',
    lineWidth: 0,
    globalAlpha: 1,
    setTransform() {},
    clearRect() {},
    save() {},
    restore() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    arcTo() {},
    arc() {},
    fill() {},
    stroke() {},
    strokeRect(x, y, w, h) {
      borderStrokes.push({ strokeStyle: mockCtx.strokeStyle, lineWidth: mockCtx.lineWidth, x, y, w, h });
    },
    measureText(t) { return { width: String(t).length * 8 }; },
    fillText(text, x, y) { drawOps.push({ op: 'fillText', text, x, y }); },
  };
  window.HTMLCanvasElement.prototype.getContext = () => mockCtx;
  window.requestAnimationFrame = () => 1;
  window.eval(CANVAS_JS);

  const api = window.__PRAISONAI_OVERLAY_CANVAS__;
  // Query param ?trust_state=review hydrates border immediately on mount
  assert.equal(api.getTrustState(), 'review');
  api.renderFrame(100);
  assert.equal(borderStrokes.length, 1);
  assert.equal(borderStrokes[0].strokeStyle, '#6366f1');

  // dry-run border renders slate color
  borderStrokes.length = 0;
  api.setTrustState('dry-run');
  api.renderFrame(120);
  assert.equal(borderStrokes.length, 1);
  assert.equal(borderStrokes[0].strokeStyle, '#64748b');

  // pulse & arrow preserve label and draw via drawLabelPill -> fillText
  api.applyAnnotation({ kind: 'pulse', point: { x: 400, y: 300 }, label: 'Click Submit here' });
  api.applyAnnotation({ kind: 'arrow', point: { x: 100, y: 100 }, end_point: { x: 350, y: 250 }, label: 'Drag to folder' });
  // highlight alias maps rect -> box and point -> pulse
  api.applyAnnotation({ kind: 'highlight', rect: { x: 50, y: 50, width: 200, height: 100 }, label: 'Box Highlight' });
  api.applyAnnotation({ kind: 'highlight', point: { x: 600, y: 400 }, label: 'Point Highlight' });

  const anns = JSON.parse(JSON.stringify(api.getAnnotations()));
  assert.deepEqual(anns.map((a) => a.type), ['pulse', 'arrow', 'box', 'pulse']);
  assert.deepEqual(
    anns.map((a) => a.label),
    ['Click Submit here', 'Drag to folder', 'Box Highlight', 'Point Highlight'],
  );

  api.renderFrame(window.performance.now());
  const renderedTexts = drawOps.filter((d) => d.op === 'fillText').map((d) => d.text);
  for (const expectedLabel of ['Click Submit here', 'Drag to folder', 'Box Highlight', 'Point Highlight']) {
    assert.ok(renderedTexts.includes(expectedLabel), `expected label "${expectedLabel}" to render via drawLabelPill`);
  }
  dom.window.close();

  // Also test cold-mount hydration via invoke('computer_canvas_current_state')
  const domInvoke = new JSDOM(CANVAS_HTML, {
    url: 'http://tauri.localhost/overlay-canvas.html',
    runScripts: 'outside-only',
  });
  const invoked = [];
  domInvoke.window.HTMLCanvasElement.prototype.getContext = () => mockCtx;
  domInvoke.window.requestAnimationFrame = () => 1;
  domInvoke.window.__TAURI__ = {
    event: { listen: async () => () => {} },
    core: {
      invoke: async (cmd) => {
        invoked.push(cmd);
        if (cmd === 'computer_canvas_current_state') {
          return { display_id: '3', trust_state: 'guide' };
        }
        return {};
      },
    },
  };
  domInvoke.window.eval(CANVAS_JS);
  const api2 = domInvoke.window.__PRAISONAI_OVERLAY_CANVAS__;
  await api2.canvasStateReady;
  assert.ok(invoked.includes('computer_canvas_current_state'));
  assert.equal(api2.getDisplayId(), '3');
  assert.equal(api2.getTrustState(), 'guide');
  domInvoke.window.close();
});

test('HUD hydrates on mount via computer_hud_current_state, supports voice/caption & mic toggle, and deduplicates ConfirmPill reason', async () => {
  const invoked = [];
  const emitted = [];
  const listeners = {};
  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.__TAURI__ = {
    event: {
      listen: async (name, cb) => {
        (listeners[name] ||= []).push(cb);
        return () => {};
      },
      emit: async (name, payload) => { emitted.push({ name, payload }); },
    },
    core: {
      invoke: async (cmd, args) => {
        invoked.push({ cmd, args });
        if (cmd === 'computer_hud_current_state') {
          return { trust_state: 'review', session_sigil: 'HYDR' };
        }
        if (cmd === 'computer_voice_toggle') {
          return { active: true, voice_state: 'listening' };
        }
        return {};
      },
    },
  };
  window.eval(HUD_JS);

  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  await hud.hudStateReady;

  // Cold-mount hydration applied immediately
  assert.ok(invoked.some((c) => c.cmd === 'computer_hud_current_state'));
  assert.equal(hud.getTrustState(), 'review');
  assert.equal(window.document.getElementById('hudSigil').textContent, 'HYDR');

  // All 8 LOCALES include new trust/voice/mic keys
  for (const code of ['en', 'ar', 'he', 'es', 'fr', 'de', 'ja', 'zh']) {
    const dict = hud.LOCALES[code];
    for (const key of ['stateReview', 'stateDryRun', 'stateListening', 'stateThinking', 'stateSpeaking', 'mic', 'micOn']) {
      assert.ok(dict[key] && dict[key].trim().length > 0, `${code} missing ${key}`);
    }
  }

  // #hud-caption starts hidden when empty
  const captionEl = window.document.getElementById('hud-caption');
  const micBtn = window.document.getElementById('hud-mic');
  const capsule = window.document.getElementById('hudCapsule');
  assert.ok(captionEl.classList.contains('is-hidden'), '#hud-caption must stay hidden when empty');

  // Clicking #hud-mic invokes computer_voice_toggle WITHOUT double-emitting computer-voice-toggle
  micBtn.click();
  await new Promise((r) => setTimeout(r, 15));
  assert.ok(invoked.some((c) => c.cmd === 'computer_voice_toggle'));
  assert.equal(
    emitted.filter((e) => e.name === 'computer-voice-toggle').length,
    0,
    '#hud-mic must NOT double-fire computer-voice-toggle when invoke succeeded',
  );
  assert.equal(hud.isVoiceActive(), true);
  assert.equal(hud.getTrustState(), 'listening');
  assert.ok(capsule.classList.contains('state-listening'));
  assert.equal(micBtn.getAttribute('aria-pressed'), 'true');

  // computer-voice-transcript & computer-voice-state events update #hud-caption and voice dot safely
  assert.ok(listeners['computer-voice-transcript']?.length >= 1);
  assert.ok(listeners['computer-voice-state']?.length >= 1);
  listeners['computer-voice-transcript'][0]({ payload: { text: '<b>Open Settings</b>' } });
  assert.equal(captionEl.classList.contains('is-hidden'), false);
  assert.equal(captionEl.textContent, '<b>Open Settings</b>');
  assert.equal(captionEl.querySelectorAll('*').length, 0, '#hud-caption must use textContent only');

  listeners['computer-voice-state'][0]({ payload: { state: 'thinking' } });
  assert.equal(hud.getTrustState(), 'thinking');
  assert.ok(capsule.classList.contains('state-thinking'));

  listeners['computer-voice-state'][0]({ payload: { state: 'speaking' } });
  assert.equal(hud.getTrustState(), 'speaking');
  assert.ok(capsule.classList.contains('state-speaking'));

  listeners['computer-voice-transcript'][0]({ payload: { text: '' } });
  assert.equal(captionEl.classList.contains('is-hidden'), true);

  // ConfirmPill deduplicates identical summary vs reason
  const reasonEl = window.document.getElementById('confirm-reason');
  hud.showConfirm({
    action_id: 'act-dup-1',
    summary: 'Click Save',
    reason: 'Click Save',
    target_app: 'Notes',
    session_sigil: 'DUP1',
    grace_ms: 300,
  });
  assert.equal(reasonEl.classList.contains('is-hidden'), true, 'identical reason must be suppressed');

  hud.showConfirm({
    action_id: 'act-diff-2',
    summary: 'Click Save',
    reason: 'Modifies file on disk',
    target_app: 'Notes',
    session_sigil: 'DIF2',
    grace_ms: 300,
  });
  assert.equal(reasonEl.classList.contains('is-hidden'), false, 'distinct reason must remain visible');
  assert.equal(reasonEl.textContent, 'Modifies file on disk');

  dom.window.close();
});

test('HUD mic button emits fallback computer-voice-toggle ONLY when invoke is unavailable or fails', async () => {
  const emitted = [];
  const dom = new JSDOM(HUD_HTML, {
    url: 'http://tauri.localhost/overlay-hud.html',
    runScripts: 'outside-only',
  });
  const { window } = dom;
  window.__TAURI__ = {
    event: {
      listen: async () => () => {},
      emit: async (name, payload) => { emitted.push({ name, payload }); },
    },
    core: {
      invoke: async (cmd) => {
        if (cmd === 'computer_voice_toggle') {
          throw new Error('command unavailable');
        }
        return {};
      },
    },
  };
  window.eval(HUD_JS);
  const hud = window.__PRAISONAI_OVERLAY_HUD__;
  await hud.hudStateReady;

  const micBtn = window.document.getElementById('hud-mic');
  micBtn.click();
  await new Promise((r) => setTimeout(r, 15));

  const voiceEmits = emitted.filter((e) => e.name === 'computer-voice-toggle');
  assert.equal(voiceEmits.length, 1, 'fallback emit must fire exactly once when invoke fails');
  assert.equal(voiceEmits[0].payload.active, true);
  assert.equal(hud.isVoiceActive(), true);
  dom.window.close();
});
