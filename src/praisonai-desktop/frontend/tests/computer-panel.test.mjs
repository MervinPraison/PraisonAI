/**
 * End-to-end tests for the externalized Computer Use panel
 * (ui/computer-panel.js + ui/computer-panel.css + minimal ui/index.html hook).
 */
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname } from 'node:path';
import { JSDOM } from 'jsdom';
import assert from 'node:assert/strict';
import test from 'node:test';

const HTML = readFileSync(new URL('../../ui/index.html', import.meta.url), 'utf8');
const PANEL_JS = readFileSync(new URL('../../ui/computer-panel.js', import.meta.url), 'utf8');
const PANEL_CSS = readFileSync(new URL('../../ui/computer-panel.css', import.meta.url), 'utf8');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.png': 'image/png',
};

const SRV = createServer((req, res) => {
  const f = req.url === '/' ? '/index.html' : req.url.split('?')[0];
  try {
    const b = readFileSync(new URL('../../ui' + f, import.meta.url));
    res.writeHead(200, { 'content-type': MIME[extname(f)] || 'application/octet-stream' });
    res.end(b);
  } catch {
    res.writeHead(404);
    res.end();
  }
});
await new Promise((r) => SRV.listen(0, r));
SRV.unref();
const ORIGIN = 'http://127.0.0.1:' + SRV.address().port;
process.on('exit', () => SRV.close());
const PORT = 65123;

const DEFAULT_DOCTOR = {
  hardware: { ram_gb: 32, recommended_vlm: 'qwen2.5vl:7b', vlm_tier: 'balanced' },
  ollama: { installed: true, running: true, recommended_model: 'qwen2.5vl:7b', tier: '7B' },
  local_only: true,
  redaction: { masked_passwords: 4, scrubbed_secrets: 2 },
  routing: { active_tier: 'mcp', gui_bypass_percent: 78 },
  sandboxes: {
    docker: { available: false, reason: 'Docker daemon is not running' },
    lume: { available: false, reason: 'Lume is not installed on this Mac' },
  },
  permissions: {
    screen_recording: 'denied',
    accessibility: 'denied',
  },
  retention: '24h',
};

function createNdjsonStream(chunks, opts) {
  const enc = new TextEncoder();
  let idx = 0;
  let aborted = false;
  let abortReject = null;
  const abortError = () => {
    const err = new Error('Aborted');
    err.name = 'AbortError';
    return err;
  };
  const triggerAbort = () => {
    aborted = true;
    if (abortReject) {
      const fn = abortReject;
      abortReject = null;
      fn(abortError());
    }
  };
  if (opts && opts.signal) {
    if (opts.signal.aborted) aborted = true;
    else opts.signal.addEventListener('abort', triggerAbort, { once: true });
  }
  return {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            if (aborted) throw abortError();
            if (idx >= chunks.length) return { done: true, value: undefined };
            const item = chunks[idx++];
            if (item && typeof item.delayMs === 'number') {
              await new Promise((resolve, reject) => {
                abortReject = reject;
                const t = setTimeout(() => {
                  abortReject = null;
                  resolve();
                }, item.delayMs);
                if (opts && opts.signal) {
                  opts.signal.addEventListener('abort', () => { clearTimeout(t); }, { once: true });
                }
              });
            }
            if (aborted) throw abortError();
            const payload = item && item.data ? item.data : item;
            return { done: false, value: enc.encode(JSON.stringify(payload) + '\n') };
          },
          async cancel() {
            triggerAbort();
          },
        };
      },
    },
  };
}

function createSseStream(events, opts) {
  const enc = new TextEncoder();
  let idx = 0;
  let aborted = false;
  let abortReject = null;
  const abortError = () => {
    const err = new Error('Aborted');
    err.name = 'AbortError';
    return err;
  };
  const triggerAbort = () => {
    aborted = true;
    if (abortReject) {
      const fn = abortReject;
      abortReject = null;
      fn(abortError());
    }
  };
  if (opts && opts.signal) {
    if (opts.signal.aborted) aborted = true;
    else opts.signal.addEventListener('abort', triggerAbort, { once: true });
  }
  return {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            if (aborted) throw abortError();
            if (idx >= events.length) return { done: true, value: undefined };
            const item = events[idx++];
            if (item && typeof item.delayMs === 'number') {
              await new Promise((resolve, reject) => {
                abortReject = reject;
                const t = setTimeout(() => {
                  abortReject = null;
                  resolve();
                }, item.delayMs);
                if (opts && opts.signal) {
                  opts.signal.addEventListener('abort', () => { clearTimeout(t); }, { once: true });
                }
              });
            }
            if (aborted) throw abortError();
            const evName = item && item.event ? `event: ${item.event}\n` : '';
            const payload = item && item.data !== undefined ? item.data : item;
            return { done: false, value: enc.encode(`${evName}data: ${JSON.stringify(payload)}\n\n`) };
          },
          async cancel() {
            triggerAbort();
          },
        };
      },
    },
  };
}

async function boot({
  doctor = DEFAULT_DOCTOR,
  runs = [],
  replays = {},
  permissionsResponses = null,
  providerHandler = null,
  pullChunks = null,
  workWithAppsResponse = null,
  sessionHandler = null,
  taskEvents = null,
  voiceStartHandler = null,
  voiceEvents = null,
  micRequestHandler = null,
  mcpBridgeHandler = null,
  mcpBridgeVerifyResponses = null,
  token = 'computer-secret-token-99',
  tauriHandler = null,
  engineStatus = null,
  engineStatusDelay = 0,
  savedView = null,
  waitForReady = true,
} = {}) {
  const calls = [];
  const tauriCalls = [];
  const tauriListeners = {};
  const createdUrls = [];
  const revokedUrls = [];
  const copiedTexts = [];
  let urlSeq = 0;
  let permCallIdx = 0;
  let verifyCallIdx = 0;
  let provisioned = false;

  const dom = new JSDOM(HTML, {
    runScripts: 'dangerously',
    resources: 'usable',
    url: ORIGIN + '/',
    beforeParse(w) {
      if (savedView) {
        try { w.localStorage.setItem('view', savedView); } catch {}
      }
      w.URL.createObjectURL = (blob) => {
        const u = `blob:mock-frame-${++urlSeq}`;
        createdUrls.push({ url: u, size: blob ? blob.size : 0, type: blob ? blob.type : '' });
        return u;
      };
      w.URL.revokeObjectURL = (u) => {
        revokedUrls.push(u);
      };
      w.__TAURI__ = {
        core: {
          invoke: async (cmd, args) => {
            tauriCalls.push({ cmd, args });
            if (cmd === 'engine_status') {
              if (engineStatusDelay) await new Promise((r) => setTimeout(r, engineStatusDelay));
              if (engineStatus) {
                return typeof engineStatus === 'function' ? engineStatus(provisioned) : engineStatus;
              }
              return { state: 'ready', port: PORT, python: '/py', token };
            }
            if (cmd === 'provision_engine') {
              provisioned = true;
              return '/venv/bin/python3';
            }
            if (tauriHandler) return tauriHandler(cmd, args);
            return null;
          },
        },
        event: {
          listen: async (name, cb) => {
            (tauriListeners[name] ||= []).push(cb);
            return () => {};
          },
        },
      };

      w.fetch = async (url, opts = {}) => {
        const rawUrl = String(url);
        const path = rawUrl.replace(`http://127.0.0.1:${PORT}`, '');
        const method = opts.method || 'GET';
        let parsedBody = null;
        if (opts.body && typeof opts.body === 'string') {
          try { parsedBody = JSON.parse(opts.body); } catch { parsedBody = opts.body; }
        }
        calls.push({ method, path, url: rawUrl, headers: { ...(opts.headers || {}) }, body: parsedBody });

        if (path === '/computer/doctor') {
          const data = typeof doctor === 'function' ? doctor() : doctor;
          return { ok: true, status: 200, json: async () => data };
        }
        if (path === '/computer/permissions') {
          if (permissionsResponses) {
            const resp = permissionsResponses[Math.min(permCallIdx++, permissionsResponses.length - 1)];
            return { ok: true, status: 200, json: async () => resp };
          }
          const d = typeof doctor === 'function' ? doctor() : doctor;
          return { ok: true, status: 200, json: async () => ({ permissions: d.permissions || {} }) };
        }
        if (path === '/computer/permissions/open') {
          return { ok: true, status: 200, json: async () => ({ ok: true }) };
        }
        if (path === '/computer/permissions/microphone/request' && method === 'POST') {
          if (micRequestHandler) return micRequestHandler(parsedBody);
          return { ok: true, status: 200, json: async () => ({ ok: true, microphone: 'granted' }) };
        }
        if (path === '/computer/task' && method === 'POST') {
          const evs = taskEvents || [
            { event: 'step', data: { task_id: 'task-1', label: 'Inspect screen', thought: 'Reading active window' } },
            { event: 'done', data: { task_id: 'task-1', summary: 'Completed task.' } },
          ];
          return createSseStream(evs, opts);
        }
        if (path === '/computer/task/cancel' && method === 'POST') {
          return { ok: true, status: 200, json: async () => ({ ok: true, cancelled: true }) };
        }
        if (path === '/computer/voice/start' && method === 'POST') {
          if (voiceStartHandler) return voiceStartHandler(parsedBody);
          return { ok: true, status: 200, json: async () => ({ ok: true, voice_mode: parsedBody.voice_mode, state: 'listening' }) };
        }
        if (path === '/computer/voice/stop' && method === 'POST') {
          return { ok: true, status: 200, json: async () => ({ ok: true, state: 'off' }) };
        }
        if (path === '/computer/voice/ptt' && method === 'POST') {
          return { ok: true, status: 200, json: async () => ({ ok: true, active: parsedBody.active, state: parsedBody.active ? 'listening' : 'thinking' }) };
        }
        if (path === '/computer/voice/events' && method === 'GET') {
          const evs = voiceEvents || [];
          return createSseStream(evs, opts);
        }
        if (path === '/computer/relaunch') {
          return { ok: true, status: 200, json: async () => ({ ok: true }) };
        }
        if (path === '/computer/session' && method === 'GET') {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              ok: true,
              mode: 'guide',
              app_scope: [],
              local_only: true,
              execution_target: 'host',
              state: 'idle',
              smart_route_stats: {},
              redaction_count: 0,
            }),
          };
        }
        if (path === '/computer/session' && method === 'POST') {
          if (sessionHandler) return sessionHandler(parsedBody);
          return {
            ok: true,
            status: 200,
            json: async () => ({
              ok: true,
              session_id: 'sess-1',
              state: parsedBody.state || (parsedBody.action === 'stop' ? 'idle'
                : parsedBody.action === 'pause' ? 'paused' : 'running'),
              local_only: typeof parsedBody.local_only === 'boolean' ? parsedBody.local_only : true,
              route_tier: 'browser_cdp',
              gui_bypass_percent: 85,
              masked_passwords: 6,
              scrubbed_secrets: 3,
            }),
          };
        }
        if (path === '/computer/mode' && method === 'POST') {
          return {
            ok: true,
            status: 200,
            json: async () => ({ ok: true, mode: parsedBody.mode, state: 'idle' }),
          };
        }
        if (path === '/computer/privacy' && method === 'POST') {
          return { ok: true, status: 200, json: async () => ({ ok: true, local_only: parsedBody.local_only }) };
        }
        if (path === '/computer/ollama/pull' && method === 'POST') {
          const chunks = pullChunks || [
            { status: 'pulling manifest', completed: 10, total: 100 },
            { status: 'downloading layers', completed: 60, total: 100 },
            { status: 'verifying sha256', completed: 100, total: 100 },
          ];
          return createNdjsonStream(chunks, opts);
        }
        if (path === '/computer/provider/test' && method === 'POST') {
          if (providerHandler) return providerHandler(parsedBody);
          return { ok: true, status: 200, json: async () => ({ ok: true, latency_ms: 142 }) };
        }
        if (path === '/computer/work-with-apps' && method === 'POST') {
          const payload = workWithAppsResponse || {
            ok: true,
            app_name: 'VS Code',
            context: 'Active file: app.py (API key redacted: [REDACTED])',
            masked_passwords: 2,
            scrubbed_secrets: 1,
          };
          return { ok: true, status: 200, json: async () => payload };
        }
        if (path === '/computer/runs' && method === 'GET') {
          return { ok: true, status: 200, json: async () => ({ runs }) };
        }
        if (path === '/computer/runs?all=1' && method === 'DELETE') {
          return { ok: true, status: 200, json: async () => ({ ok: true, deleted: runs.length }) };
        }
        if (path.startsWith('/computer/runs/') && path.endsWith('/replay')) {
          const runId = decodeURIComponent(path.split('/')[3]);
          const data = replays[runId] || { id: runId, title: runId, steps: [] };
          return { ok: true, status: 200, json: async () => data };
        }
        if (path.includes('/frames/')) {
          return {
            ok: true,
            status: 200,
            blob: async () => new w.Blob([new Uint8Array([137, 80, 78, 71])], { type: 'image/png' }),
          };
        }
        if (path === '/computer/retention' && method === 'POST') {
          return { ok: true, status: 200, json: async () => ({ ok: true, retention: parsedBody.retention }) };
        }
        if (path === '/computer/diagnostics' && method === 'GET') {
          return { ok: true, status: 200, json: async () => ({ ok: true, version: '0.1.0', redacted: true }) };
        }
        if (path.startsWith('/computer/mcp-bridge') && method === 'GET') {
          if (mcpBridgeHandler) return mcpBridgeHandler(path);
          const urlObj = new URL(path, 'http://127.0.0.1');
          const mode = urlObj.searchParams.get('mode') || 'guide';
          const tools = [
            'computer_observe', 'computer_guide', 'computer_act',
            'computer_annotate', 'computer_stop', 'computer_decide', 'computer_set_mode',
          ];
          const mkClient = (id, name, pathHint, containerKey) => ({
            id,
            name,
            config_path_hint: pathHint,
            snippet_json: JSON.stringify({
              [containerKey]: {
                'praisonai-computer': {
                  command: 'praisonai',
                  args: ['mcp', 'serve', '--computer', '--mode', mode],
                },
              },
            }, null, 2),
            cli_command: `praisonai mcp serve --computer --mode ${mode}`,
            deep_link: id === 'cursor' ? 'cursor://anysphere.cursor-deeplink/mcp/install?name=praisonai-computer' : null,
            tools,
            default_mode: mode,
          });
          return {
            ok: true,
            status: 200,
            json: async () => ({
              ok: true,
              default_mode: mode,
              mode,
              tools,
              clients: [
                mkClient('cursor', 'Cursor', '~/.cursor/mcp.json', 'mcpServers'),
                mkClient('claude-code', 'Claude Code', '~/.claude.json', 'mcpServers'),
                mkClient('windsurf', 'Windsurf', '~/.config/devin/mcp_config.json', 'mcpServers'),
                mkClient('vscode', 'VS Code', '~/.copilot/mcp-config.json', 'mcpServers'),
                mkClient('zed', 'Zed', '~/.config/zed/settings.json', 'context_servers'),
                mkClient('codex', 'Codex', '~/.codex/config.toml', 'mcp_servers'),
              ],
            }),
          };
        }
        if (path === '/computer/mcp-bridge/verify' && method === 'POST') {
          if (mcpBridgeVerifyResponses) {
            const resp = mcpBridgeVerifyResponses[
              Math.min(verifyCallIdx++, mcpBridgeVerifyResponses.length - 1)
            ];
            return { ok: true, status: 200, json: async () => resp };
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({
              ok: true,
              tools_count: 7,
              bridge_socket_configured: true,
              message: 'MCP bridge ready: 7 computer tools available. Desktop bridge socket is configured.',
            }),
          };
        }

        const body = path.includes('/settings')
          ? { model: 'gpt-6-luna', theme: 'system' }
          : path.includes('/chats')
            ? { chats: [] }
            : path.includes('/update')
              ? { checked: false, update_available: false }
              : { ok: true };
        return { ok: true, status: 200, json: async () => body, text: async () => '' };
      };

      w.requestAnimationFrame = (cb) => setTimeout(cb, 0);
      w.navigator.clipboard = {
        writeText: async (text) => {
          copiedTexts.push(String(text));
        },
      };
      w.confirm = () => { throw new Error('native confirm() is forbidden'); };
      w.alert = () => { throw new Error('native alert() is forbidden'); };
      w.prompt = () => { throw new Error('native prompt() is forbidden'); };
      w.scrollTo = () => {};
      w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
      Object.defineProperty(w.HTMLElement.prototype, 'scrollIntoView', { value() {} });
      Object.defineProperty(w.HTMLAnchorElement.prototype, 'click', { value() {} });
    },
  });

  const { window } = dom;
  if (waitForReady) {
    for (let i = 0; i < 80; i++) {
      await new Promise((r) => setTimeout(r, 20));
      if (window.document.getElementById('p') && !window.document.getElementById('p').disabled) break;
    }
  } else {
    await new Promise((r) => setTimeout(r, 250));
  }
  await new Promise((r) => setTimeout(r, 60));

  return {
    window,
    doc: window.document,
    calls,
    tauriCalls,
    tauriListeners,
    createdUrls,
    revokedUrls,
    copiedTexts,
    close: () => {
      window.__PRAISONAI_COMPUTER_PANEL__?.setActive(false);
      window.close();
    },
  };
}

const click = (el) => el.dispatchEvent(new el.ownerDocument.defaultView.MouseEvent('click', { bubbles: true }));
const settle = (ms = 100) => new Promise((r) => setTimeout(r, ms));

// --- 1. Static CSP, Security & Layout Guardrails ---

test('computer-panel.js and computer-panel.css satisfy CSP, zero-innerHTML, zero-raw-fetch, and rem-unit rules', () => {
  const jsCode = PANEL_JS
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|[^:])\/\/[^\n]*/g, '$1');

  assert.doesNotMatch(jsCode, /\binnerHTML\b|\bouterHTML\b|\binsertAdjacentHTML\b/,
    'computer-panel.js must never use innerHTML/outerHTML/insertAdjacentHTML');
  assert.doesNotMatch(jsCode, /\.style\./,
    'computer-panel.js must never mutate .style.* directly');
  assert.doesNotMatch(jsCode, /setAttribute\(\s*['"]style['"]/i,
    'computer-panel.js must never call setAttribute("style", ...)');
  assert.doesNotMatch(jsCode, /createElement\(\s*['"]style['"]/i,
    'computer-panel.js must never create a <style> element');
  assert.doesNotMatch(jsCode, /(?<!engine)\bfetch\s*\(/i,
    'computer-panel.js must never call raw fetch(); use window.engineFetch()');
  assert.doesNotMatch(jsCode, /(^|[^a-zA-Z.])(?:confirm|alert|prompt)\s*\(/,
    'computer-panel.js must never call native confirm/alert/prompt');

  const cssStripped = PANEL_CSS.replace(/\/\*[\s\S]*?\*\//g, '');
  const pxOffenders = [];
  for (const m of cssStripped.matchAll(
    /(width|height|min-width|max-width|font-size|font|top|left|right|bottom):\s*([^;}]*?(\d+(?:\.\d+)?)px[^;}]*)/g,
  )) {
    const [, prop, value, num] = m;
    if (Number(num) <= 3) continue;
    pxOffenders.push(`${prop}: ${value.trim()}`);
  }
  assert.deepEqual(pxOffenders, [], `computer-panel.css has raw px chrome dimensions: ${pxOffenders.join(', ')}`);
});

// --- 2. Tab Switching, ARIA Semantics & First-Run Blocking ---

test('Computer tab switches cleanly, carries proper ARIA attributes, and authenticates engine fetches', async (t) => {
  const b = await boot();
  t.after(() => b.close());

  const tab = b.doc.getElementById('tab-computer');
  const view = b.doc.getElementById('view-computer');
  assert.ok(tab, '#tab-computer missing');
  assert.ok(view, '#view-computer missing');
  assert.equal(tab.getAttribute('role'), 'tab');
  assert.equal(tab.getAttribute('aria-controls'), 'view-computer');
  assert.equal(tab.getAttribute('aria-selected'), 'false');
  assert.equal(view.getAttribute('role'), 'tabpanel');
  assert.equal(view.classList.contains('is-hidden'), true);

  // Zero computer API calls before the user opens the Computer tab.
  assert.equal(b.calls.filter((c) => c.path.startsWith('/computer/')).length, 0);

  click(tab);
  await settle();

  assert.equal(tab.getAttribute('aria-selected'), 'true');
  assert.equal(view.classList.contains('is-hidden'), false);
  assert.equal(view.classList.contains('on'), true);
  assert.equal(b.doc.body.classList.contains('view-computer'), true);

  const doctorCall = b.calls.find((c) => c.path === '/computer/doctor');
  assert.ok(doctorCall, 'opening Computer tab did not fetch /computer/doctor');
  assert.equal(doctorCall.headers.Authorization, 'Bearer computer-secret-token-99');

  // Switch back to Chat
  click(b.doc.getElementById('viewChat'));
  await settle();
  assert.equal(tab.getAttribute('aria-selected'), 'false');
  assert.equal(view.classList.contains('is-hidden'), true);
  assert.equal(b.doc.body.classList.contains('view-computer'), false);
});

test('Computer tab cannot hide first-run setup while engine is unavailable or pending, and restores after setup', async (t) => {
  const b = await boot({
    savedView: 'computer',
    waitForReady: false,
    engineStatus: (provisioned) => (provisioned
      ? { state: 'ready', port: PORT, python: '/venv/bin/python3', token: 'tok-after' }
      : { state: 'failed', reason: 'No usable Python', detail: 'missing python', tail: '' }),
  });
  t.after(() => b.close());

  assert.ok(b.doc.querySelector('.setup'), 'first-run setup screen must remain visible');
  assert.equal(b.doc.body.classList.contains('view-computer'), false,
    'saved Computer view must not hide first-run setup');
  assert.equal(b.window.localStorage.getItem('view'), 'computer',
    'engine gate must preserve saved Computer view preference');

  // Clicking Computer tab while setup is active must keep setup visible
  click(b.doc.getElementById('tab-computer'));
  await settle();
  assert.ok(b.doc.querySelector('.setup'), 'clicking Computer tab hid first-run setup');
  assert.equal(b.doc.body.classList.contains('view-computer'), false);

  // Completing setup restores the saved Computer view
  click(b.doc.querySelector('.setup .go'));
  await settle(350);
  assert.equal(b.doc.querySelector('.setup'), null, 'setup screen should clear after provisioning');
  assert.equal(b.doc.body.classList.contains('view-computer'), true,
    'saved Computer view should restore once engine is ready');
});

// --- 3. Session Control Bar + Smart Route Transparency Pill ---

test('Session Start/Pause/Resume/Stop calls POST /computer/session and updates Smart Route pill', async (t) => {
  const b = await boot();
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Initial Smart Route pill from doctor
  assert.equal(b.doc.getElementById('cp-route-tier').textContent, 'MCP');
  assert.equal(b.doc.getElementById('cp-route-bypass').textContent, '78% steps bypassed slow GUI clicks');

  b.doc.getElementById('cp-mode').value = 'review';
  b.doc.getElementById('cp-mode').dispatchEvent(new b.window.Event('change', { bubbles: true }));
  b.doc.getElementById('cp-app-scope').value = 'Safari';

  click(b.doc.getElementById('cp-btn-start'));
  await settle();

  const startCall = b.calls.find((c) => c.path === '/computer/session' && c.body?.action === 'start');
  assert.ok(startCall, 'Start did not POST /computer/session');
  assert.equal(startCall.body.mode, 'review');
  assert.deepEqual(startCall.body.app_scope, ['Safari']);
  assert.equal(startCall.body.state, 'running');
  assert.equal(startCall.body.local_only, true);
  assert.equal(startCall.body.execution_target, 'host');
  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Running');
  assert.equal(b.doc.getElementById('cp-route-tier').textContent, 'Browser CDP');
  assert.equal(b.doc.getElementById('cp-route-bypass').textContent, '85% steps bypassed slow GUI clicks');

  click(b.doc.getElementById('cp-btn-pause'));
  await settle();
  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Paused');
  assert.equal(b.doc.getElementById('cp-btn-pause').textContent, 'Resume');

  click(b.doc.getElementById('cp-btn-stop'));
  await settle();
  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Stopped');
  assert.equal(b.doc.getElementById('cp-btn-stop').disabled, true);
});

// --- 4. Quick Win #2: Local-Only Privacy Lock + Ollama Auto-Pilot + BYOK Tester ---

test('Local-Only Privacy Lock toggles verifiable badge and displays live redaction counter', async (t) => {
  const b = await boot();
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const toggle = b.doc.getElementById('cp-local-only-toggle');
  const badge = b.doc.getElementById('cp-local-only-badge');
  const counter = b.doc.getElementById('cp-redaction-counter');

  assert.equal(toggle.getAttribute('aria-checked'), 'true');
  assert.equal(badge.textContent, '100% Local · 0 KB Cloud Egress');
  assert.equal(counter.textContent, 'Masked 4 password fields · Scrubbed 2 secrets');

  click(toggle);
  await settle();
  assert.equal(toggle.getAttribute('aria-checked'), 'false');
  assert.match(badge.textContent, /Cloud \+ Local/i);
  assert.ok(b.calls.some((c) => c.path === '/computer/session' && c.method === 'POST' && c.body?.local_only === false));

  click(toggle);
  await settle();
  assert.equal(toggle.getAttribute('aria-checked'), 'true');
  assert.equal(badge.textContent, '100% Local · 0 KB Cloud Egress');
});

test('Ollama Auto-Pilot streams download progress into <progress> and supports Cancel', async (t) => {
  const b = await boot({
    pullChunks: [
      { delayMs: 20, data: { status: 'pulling manifest', completed: 25, total: 100 } },
      { delayMs: 20, data: { status: 'downloading weights', completed: 75, total: 100 } },
      { delayMs: 20, data: { status: 'done', completed: 100, total: 100 } },
    ],
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  assert.equal(b.doc.getElementById('cp-hw-ram').textContent, '32 GB');
  assert.match(b.doc.getElementById('cp-hw-vlm').textContent, /qwen2\.5vl:7b/);
  assert.equal(b.doc.getElementById('cp-ollama-status').textContent, 'Ollama Running');

  const pullBtn = b.doc.getElementById('cp-ollama-pull-btn');
  const progress = b.doc.getElementById('cp-ollama-progress');
  const status = b.doc.getElementById('cp-ollama-pull-status');

  click(pullBtn);
  await settle(160);

  const pullCall = b.calls.find((c) => c.path === '/computer/ollama/pull');
  assert.ok(pullCall, 'Download Model did not POST /computer/ollama/pull');
  assert.equal(pullCall.body.model, 'qwen2.5vl:7b');
  assert.equal(progress.value, 100);
  assert.match(status.textContent, /ready/i);

  // Also test Cancel aborting an in-flight download
  const bCancel = await boot({
    pullChunks: [
      { delayMs: 10, data: { status: 'downloading', completed: 20, total: 100 } },
      { delayMs: 200, data: { status: 'still downloading', completed: 80, total: 100 } },
    ],
  });
  t.after(() => bCancel.close());
  click(bCancel.doc.getElementById('tab-computer'));
  await settle();
  click(bCancel.doc.getElementById('cp-ollama-pull-btn'));
  await settle(40);
  assert.equal(bCancel.doc.getElementById('cp-ollama-cancel-btn').classList.contains('is-hidden'), false);
  click(bCancel.doc.getElementById('cp-ollama-cancel-btn'));
  await settle(80);
  assert.match(bCancel.doc.getElementById('cp-ollama-pull-status').textContent, /cancelled/i);
});

test('BYOK connection tester maps 401/403/429/offline/traceback errors to plain-English hints', async (t) => {
  const responses = [
    { ok: false, status: 401, json: async () => ({ error: 'Traceback (most recent call last):\n  File "x.py", line 1\nUnauthorized' }) },
    { ok: false, status: 403, json: async () => ({ error: 'Forbidden' }) },
    { ok: false, status: 429, json: async () => ({ error: 'Rate limit exceeded' }) },
    'THROW_OFFLINE',
    { ok: true, status: 200, json: async () => ({ ok: true, latency_ms: 95 }) },
  ];
  let idx = 0;
  const b = await boot({
    providerHandler: async () => {
      const next = responses[idx++];
      if (next === 'THROW_OFFLINE') throw new TypeError('Failed to fetch');
      return next;
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const provider = b.doc.getElementById('cp-byok-provider');
  const key = b.doc.getElementById('cp-byok-key');
  const btn = b.doc.getElementById('cp-byok-test-btn');
  const feedback = b.doc.getElementById('cp-byok-feedback');

  provider.value = 'openai';
  key.value = 'sk-test-123';

  click(btn);
  await settle();
  assert.match(feedback.textContent, /Invalid API key for OpenAI/i);
  assert.doesNotMatch(feedback.textContent, /Traceback/i);

  provider.value = 'anthropic';
  click(btn);
  await settle();
  assert.match(feedback.textContent, /Access denied by Anthropic/i);

  provider.value = 'gemini';
  click(btn);
  await settle();
  assert.match(feedback.textContent, /Rate limit or quota exceeded for Gemini/i);

  provider.value = 'openrouter';
  click(btn);
  await settle();
  assert.match(feedback.textContent, /Cannot reach OpenRouter/i);

  click(btn);
  await settle();
  assert.match(feedback.textContent, /OpenRouter connected \(95 ms\)/i);
});

// --- 5. Quick Win #3: Cross-OS "Work with Apps" Read-Only Context Button ---

test('Work with Apps attaches privacy-redacted context into Chat composer and updates redaction counts', async (t) => {
  const b = await boot();
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  click(b.doc.getElementById('cp-work-with-apps-btn'));
  await settle();

  const call = b.calls.find((c) => c.path === '/computer/work-with-apps');
  assert.ok(call, 'Work with Apps did not POST /computer/work-with-apps');
  assert.equal(call.body.read_only, true);

  const composerVal = b.doc.getElementById('p').value;
  assert.match(composerVal, /\[Read-only context from VS Code\]/);
  assert.match(composerVal, /app\.py/);
  // Redaction counter incremented from 4/2 to 6/3
  assert.equal(b.doc.getElementById('cp-redaction-counter').textContent,
    'Masked 6 password fields · Scrubbed 3 secrets');
});

// --- 6. Quick Win #5: Opt-In Execution Target Selector ---

test('Execution Target defaults to Host Desktop and disables unavailable sandboxes with tooltips', async (t) => {
  const b = await boot({
    doctor: {
      ...DEFAULT_DOCTOR,
      sandboxes: {
        docker: { available: false, reason: 'Install Docker Desktop to enable GUI Sandbox' },
        lume: { available: true, reason: '' },
      },
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const hostRadio = b.doc.getElementById('cp-target-host');
  const dockerRadio = b.doc.getElementById('cp-target-docker');
  const lumeRadio = b.doc.getElementById('cp-target-lume');

  assert.equal(hostRadio.checked, true);
  assert.equal(dockerRadio.disabled, true);
  assert.match(b.doc.getElementById('cp-target-card-docker').title, /Docker Desktop/);
  assert.equal(lumeRadio.disabled, false);

  lumeRadio.checked = true;
  lumeRadio.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().executionTarget, 'lume');
});

// --- 7. Progressive Permissions Onboarding Wizard ---

test('Progressive Permissions Wizard scales by mode, shows macOS GrantedNeedsRestart CTA and GNOME Wayland Tier-2 pill', async (t) => {
  const b = await boot({
    doctor: {
      ...DEFAULT_DOCTOR,
      display_server: 'wayland',
      compositor: 'gnome-shell',
      wayland_tier: 2,
      permissions: {
        screen_recording: 'GrantedNeedsRestart',
        accessibility: 'denied',
      },
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Default mode = guide -> 1 permission (Screen Recording)
  assert.equal(b.doc.querySelectorAll('#cp-perm-steps .cp-perm-item').length, 1);
  assert.equal(b.doc.getElementById('cp-relaunch-banner').classList.contains('is-hidden'), false,
    'GrantedNeedsRestart must reveal 1-click Relaunch to Apply banner');

  // GNOME Wayland Tier-2 info pill visible & dismissible
  const waylandPill = b.doc.getElementById('cp-wayland-pill');
  assert.equal(waylandPill.classList.contains('is-hidden'), false);
  click(b.doc.getElementById('cp-wayland-dismiss'));
  assert.equal(waylandPill.classList.contains('is-hidden'), true);

  // Clicking Relaunch to Apply invokes Tauri relaunch_app
  click(b.doc.getElementById('cp-relaunch-btn'));
  await settle();
  assert.ok(b.tauriCalls.some((c) => c.cmd === 'relaunch_app'),
    'Relaunch CTA should invoke Tauri relaunch_app');

  // Switch to dry-run -> 0 permissions
  const modeSel = b.doc.getElementById('cp-mode');
  modeSel.value = 'dry-run';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  assert.equal(b.doc.querySelectorAll('#cp-perm-steps .cp-perm-item').length, 0);
  assert.equal(b.doc.getElementById('cp-relaunch-banner').classList.contains('is-hidden'), true);

  // Switch to drive -> 2 permissions (Screen Recording + Accessibility)
  modeSel.value = 'drive';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  assert.equal(b.doc.querySelectorAll('#cp-perm-steps .cp-perm-item').length, 2);
  assert.equal(b.doc.getElementById('cp-relaunch-banner').classList.contains('is-hidden'), false);

  // Deep-link button calls POST /computer/permissions/open
  const openBtn = b.doc.querySelector('[data-open-perm="accessibility"]');
  assert.ok(openBtn, 'Accessibility open-settings button missing');
  click(openBtn);
  await settle();
  assert.ok(b.calls.some((c) => c.path === '/computer/permissions/open' && c.body?.permission === 'accessibility'));
});

test('Permissions polling runs while focused on Computer tab and pauses on blur', async (t) => {
  const b = await boot({
    permissionsResponses: [
      { permissions: { screen_recording: 'denied', accessibility: 'denied' } },
      { permissions: { screen_recording: 'granted', accessibility: 'denied' } },
    ],
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Polling timer active while focused
  assert.notEqual(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().pollTimer, null);

  // Blur pauses timer
  b.window.dispatchEvent(new b.window.Event('blur'));
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().pollTimer, null);

  // Focus resumes timer
  b.window.dispatchEvent(new b.window.Event('focus'));
  assert.notEqual(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().pollTimer, null);

  // Explicit poll updates permission state cleanly
  await b.window.__PRAISONAI_COMPUTER_PANEL__.pollPermissionsNow();
  await b.window.__PRAISONAI_COMPUTER_PANEL__.pollPermissionsNow();
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().permissions.screen_recording, 'granted');
});

// --- 8. Privacy-Visible Replay Viewer (Authenticated Blob Frames + Revoke) & Storage Controls ---

test('Replay Viewer loads frames via authenticated engineFetch -> createObjectURL and revokes prevUrl on switch/close', async (t) => {
  const b = await boot({
    runs: [
      { id: 'run-alpha', title: 'Book flight in Safari', mode: 'review', steps_count: 2, masked_fields_count: 1 },
      { id: 'run-beta', title: 'Update spreadsheet', mode: 'guide', steps_count: 1, masked_fields_count: 0 },
    ],
    replays: {
      'run-alpha': {
        id: 'run-alpha',
        title: 'Book flight in Safari',
        steps: [
          {
            summary: '<img src=x onerror=alert(1)> Click Checkout',
            route_tier: 'browser_cdp',
            masked_fields: ['Password field'],
            scrubbed_secrets: 1,
            frame_id: 'frame-001.png',
          },
          {
            summary: 'Confirm booking',
            route_tier: 'native_gui',
            frame_id: 'frame-002.png',
          },
        ],
      },
      'run-beta': {
        id: 'run-beta',
        title: 'Update spreadsheet',
        steps: [
          { summary: 'Highlight column B', route_tier: 'native_tool', frame_id: 'frame-b1.png' },
        ],
      },
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Search filters runs
  assert.equal(b.doc.querySelectorAll('#cp-runs-list .cp-run-item').length, 2);
  const search = b.doc.getElementById('cp-runs-search');
  search.value = 'flight';
  search.dispatchEvent(new b.window.Event('input', { bubbles: true }));
  assert.equal(b.doc.querySelectorAll('#cp-runs-list .cp-run-item').length, 1);
  search.value = '';
  search.dispatchEvent(new b.window.Event('input', { bubbles: true }));
  assert.equal(b.doc.querySelectorAll('#cp-runs-list .cp-run-item').length, 2);

  // Open run-alpha -> auto-loads frame 1 via authenticated engineFetch
  click(b.doc.querySelector('[data-run-id="run-alpha"]'));
  await settle();

  // XSS check: summary rendered via textContent only, zero injected <img> inside timeline
  const step0 = b.doc.querySelector('[data-step-index="0"]');
  assert.equal(step0.querySelectorAll('img').length, 0);
  assert.match(step0.textContent, /<img src=x onerror=alert\(1\)> Click Checkout/);
  assert.match(step0.textContent, /Browser CDP/);
  assert.match(step0.textContent, /Masked: Password field/);

  const frameImg = b.doc.getElementById('cp-frame-img');
  assert.equal(frameImg.classList.contains('is-hidden'), false);
  assert.match(frameImg.getAttribute('src'), /^blob:/, 'frame img src MUST be a blob: URL');
  assert.doesNotMatch(frameImg.getAttribute('src'), /^https?:/, 'frame img src must NEVER be an http:// URL');

  const frame1Call = b.calls.find((c) => c.path === '/computer/runs/run-alpha/frames/frame-001.png');
  assert.ok(frame1Call, 'frame 1 was not fetched through engineFetch');
  assert.equal(frame1Call.headers.Authorization, 'Bearer computer-secret-token-99');
  const firstBlobUrl = frameImg.getAttribute('src');

  // Switch to step 2 -> revokes first blob URL and creates second
  click(b.doc.querySelector('[data-step-index="1"]'));
  await settle();
  assert.ok(b.revokedUrls.includes(firstBlobUrl), 'switching frames did not revoke previous object URL');
  const secondBlobUrl = frameImg.getAttribute('src');
  assert.notEqual(secondBlobUrl, firstBlobUrl);
  assert.match(secondBlobUrl, /^blob:/);

  // Switch to run-beta -> revokes second blob URL
  click(b.doc.querySelector('[data-run-id="run-beta"]'));
  await settle();
  assert.ok(b.revokedUrls.includes(secondBlobUrl), 'switching runs did not revoke previous object URL');
  const thirdBlobUrl = frameImg.getAttribute('src');
  assert.match(thirdBlobUrl, /^blob:/);

  // Close replay -> revokes third blob URL and removes src
  click(b.doc.getElementById('cp-replay-close'));
  assert.ok(b.revokedUrls.includes(thirdBlobUrl), 'closing replay did not revoke active object URL');
  assert.equal(frameImg.hasAttribute('src'), false);
});

test('Retention policy, Delete All Recordings, and Export Diagnostic Bundle (Tauri + HTTP fallback) work cleanly', async (t) => {
  let failTauriDiag = false;
  const b = await boot({
    runs: [{ id: 'r1', title: 'Run 1', mode: 'guide', steps_count: 1 }],
    tauriHandler: async (cmd) => {
      if (cmd === 'export_diagnostic_bundle') {
        if (failTauriDiag) throw new Error('not supported');
        return { path: '/tmp/praisonai-diag.zip' };
      }
      return null;
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Retention change -> POST /computer/retention
  const retention = b.doc.getElementById('cp-retention-select');
  retention.value = '7d';
  retention.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  assert.ok(b.calls.some((c) => c.path === '/computer/retention' && c.body?.retention === '7d'));

  // Export diagnostics via Tauri invoke
  click(b.doc.getElementById('cp-export-diag-btn'));
  await settle();
  assert.ok(b.tauriCalls.some((c) => c.cmd === 'export_diagnostic_bundle'));
  assert.match(b.doc.getElementById('cp-storage-feedback').textContent, /praisonai-diag\.zip/);

  // Export diagnostics HTTP fallback when Tauri throws (revokes blob URL after 1s delay)
  failTauriDiag = true;
  const revokedBefore = b.revokedUrls.length;
  click(b.doc.getElementById('cp-export-diag-btn'));
  await settle();
  assert.ok(b.calls.some((c) => c.path === '/computer/diagnostics'));
  assert.equal(b.revokedUrls.length, revokedBefore, 'diagnostic blob URL should not be revoked synchronously before download starts');
  await settle(1050);
  assert.ok(b.revokedUrls.length > revokedBefore, 'diagnostic download did not revoke temporary blob URL after delay');

  // Delete All Recordings -> uses in-app askConfirm, then DELETE /computer/runs?all=1
  click(b.doc.getElementById('cp-delete-runs-btn'));
  await settle();
  const confirmOk = b.doc.querySelector('.confirm-back .ok');
  assert.ok(confirmOk, 'Delete All Recordings must show in-app confirmation dialog');
  click(confirmOk);
  await settle();
  assert.ok(b.calls.some((c) => c.method === 'DELETE' && c.path === '/computer/runs?all=1'));
  assert.equal(b.doc.querySelectorAll('#cp-runs-list .cp-run-item').length, 0);
});

test('handles exact engine/computer.py response shapes (run_id, timeline, tier2_gnome, context_text)', async (t) => {
  const b = await boot({
    doctor: {
      ok: true,
      available: true,
      ram_gb: 16,
      profile_tier: 'lean_16gb',
      recommended_vlm: 'qwen3-vl:4b',
      ollama_status: 'missing_vision_model',
      installed_vision_models: [],
      sandboxes: {
        docker: { available: false, installed: true, running: false },
        lume: { available: false, supported: true, installed: false },
      },
    },
    permissionsResponses: [
      {
        ok: true,
        screen_recording: 'denied',
        accessibility: 'denied',
        wayland_tier: 'tier2_gnome',
        needs_restart: true,
      },
    ],
    workWithAppsResponse: {
      ok: true,
      read_only: true,
      app_name: 'Terminal',
      context_text: '[Untrusted screen data only.]\nActive App: Terminal\n$ pytest',
      redacted_count: 3,
    },
    runs: [
      {
        run_id: 'run-py-1',
        mode: 'guide',
        redaction_summary: { total_redactions: 2, password_fields_masked: 1, secrets_scrubbed: 1 },
        route_summary: { counts: { mcp: 4, desktop_gui: 1 }, primary_target: 'mcp', total_actions: 5 },
      },
    ],
    replays: {
      'run-py-1': {
        ok: true,
        run_id: 'run-py-1',
        timeline: [
          {
            seq: 1,
            kind: 'action',
            payload: { verb: 'click', frame_file: 'f001.png' },
            route_target: 'mcp',
            redaction_summary: { password_fields_masked: 1, secrets_scrubbed: 2 },
          },
        ],
        route_summary: { counts: { mcp: 4, desktop_gui: 1 }, primary_target: 'mcp', total_actions: 5 },
      },
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  assert.equal(b.doc.getElementById('cp-hw-ram').textContent, '16 GB');
  assert.match(b.doc.getElementById('cp-hw-vlm').textContent, /qwen3-vl:4b/);
  assert.match(b.doc.getElementById('cp-ollama-status').textContent, /VLM Needed/i);
  assert.equal(b.doc.getElementById('cp-wayland-pill').classList.contains('is-hidden'), false);
  assert.equal(b.doc.getElementById('cp-relaunch-banner').classList.contains('is-hidden'), false);

  click(b.doc.querySelector('[data-run-id="run-py-1"]'));
  await settle();
  assert.equal(b.doc.getElementById('cp-route-tier').textContent, 'MCP');
  assert.equal(b.doc.getElementById('cp-route-bypass').textContent, '80% steps bypassed slow GUI clicks');
  assert.match(b.doc.getElementById('cp-frame-img').getAttribute('src'), /^blob:/);

  click(b.doc.getElementById('cp-work-with-apps-btn'));
  await settle();
  assert.match(b.doc.getElementById('p').value, /Active App: Terminal/);
});

// --- 9. Quick Win #1: 1-Click MCP Bridge Card ---

test('1-Click MCP Bridge card renders safe modes, switches clients/modes, copies snippet, verifies bridge, and leaks zero secrets', async (t) => {
  const b = await boot({
    mcpBridgeVerifyResponses: [
      {
        ok: true,
        tools_count: 7,
        bridge_socket_configured: true,
        message: 'MCP bridge ready: 7 computer tools available. Desktop bridge socket is configured.',
      },
      {
        ok: false,
        tools_count: 0,
        bridge_socket_configured: false,
        message: 'praisonai-mcp computer tools not importable. Install praisonai-mcp.',
      },
    ],
  });
  t.after(() => b.close());

  click(b.doc.getElementById('tab-computer'));
  await settle();

  const card = b.doc.getElementById('cp-mcp-bridge-card');
  assert.ok(card, '#cp-mcp-bridge-card missing');
  assert.match(card.textContent, /1-Click MCP Bridge/);

  // Authenticated GET /computer/mcp-bridge?mode=guide fetched via engineFetch
  const initBridgeCall = b.calls.find((c) => c.path === '/computer/mcp-bridge?mode=guide');
  assert.ok(initBridgeCall, 'activating Computer tab did not fetch /computer/mcp-bridge?mode=guide');
  assert.equal(initBridgeCall.headers.Authorization, 'Bearer computer-secret-token-99');

  // Safe mode selector defaults to guide and NEVER exposes auto/drive
  const modeSel = b.doc.getElementById('cp-mcp-bridge-mode');
  const modeValues = [...modeSel.options].map((o) => o.value);
  assert.deepEqual(modeValues, ['guide', 'assist']);
  assert.equal(modeSel.value, 'guide');

  // Client picker chips include Cursor, Claude Code, Windsurf, VS Code, Zed, Codex
  const chips = [...b.doc.querySelectorAll('#cp-mcp-client-chips .cp-client-chip')];
  assert.deepEqual(
    chips.map((c) => c.getAttribute('data-mcp-client')),
    ['cursor', 'claude-code', 'windsurf', 'vscode', 'zed', 'codex'],
  );
  assert.equal(chips[0].getAttribute('aria-selected'), 'true');

  const snippetCode = b.doc.getElementById('cp-mcp-snippet-code');
  const parsedCursor = JSON.parse(snippetCode.textContent);
  assert.ok(parsedCursor.mcpServers['praisonai-computer']);
  assert.deepEqual(
    parsedCursor.mcpServers['praisonai-computer'].args,
    ['mcp', 'serve', '--computer', '--mode', 'guide'],
  );

  // Switch client chip -> Zed (updates container key & config path hint)
  const zedChip = b.doc.querySelector('[data-mcp-client="zed"]');
  click(zedChip);
  assert.equal(zedChip.getAttribute('aria-selected'), 'true');
  assert.equal(chips[0].getAttribute('aria-selected'), 'false');
  assert.match(b.doc.getElementById('cp-mcp-config-path').textContent, /zed\/settings\.json/);
  const parsedZed = JSON.parse(snippetCode.textContent);
  assert.ok(parsedZed.context_servers['praisonai-computer']);

  // Switch mode -> assist -> fetches /computer/mcp-bridge?mode=assist and updates snippet
  modeSel.value = 'assist';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  const assistCall = b.calls.find((c) => c.path === '/computer/mcp-bridge?mode=assist');
  assert.ok(assistCall, 'switching bridge mode did not fetch /computer/mcp-bridge?mode=assist');
  assert.equal(assistCall.headers.Authorization, 'Bearer computer-secret-token-99');
  assert.match(snippetCode.textContent, /"assist"/);

  // Copy MCP Config copies snippet via navigator.clipboard.writeText & confirms cleanly
  click(b.doc.getElementById('cp-mcp-copy-btn'));
  await settle();
  assert.equal(b.copiedTexts.length, 1);
  assert.equal(b.copiedTexts[0], snippetCode.textContent);
  assert.match(b.doc.getElementById('cp-mcp-bridge-feedback').textContent, /Copied Zed MCP config \(assist mode\)/i);

  // Zero secret tokens in DOM or copied snippet
  const combined = card.textContent + '\n' + b.copiedTexts.join('\n');
  assert.doesNotMatch(combined, /PRAISONAI_COMPUTER_TOKEN/);
  assert.doesNotMatch(combined, /PRAISONAI_ENGINE_TOKEN/);
  assert.doesNotMatch(combined, /computer-secret-token-99/);

  // Verify Bridge -> green (.is-ok) on ready, amber (.is-warn) on setup needed
  const verifyBtn = b.doc.getElementById('cp-mcp-verify-btn');
  const statusPill = b.doc.getElementById('cp-mcp-bridge-status');

  click(verifyBtn);
  await settle();
  const verifyCall = b.calls.find((c) => c.method === 'POST' && c.path === '/computer/mcp-bridge/verify');
  assert.ok(verifyCall, 'Verify Bridge did not POST /computer/mcp-bridge/verify');
  assert.equal(verifyCall.headers.Authorization, 'Bearer computer-secret-token-99');
  assert.equal(statusPill.classList.contains('is-ok'), true);
  assert.match(statusPill.textContent, /Bridge Ready · 7 Tools/);

  click(verifyBtn);
  await settle();
  assert.equal(statusPill.classList.contains('is-warn'), true);
  assert.equal(statusPill.classList.contains('is-ok'), false);
  assert.match(statusPill.textContent, /Setup Needed/);
});

test('handles stopped session state, retention pruned_count, and permissions/open fallback cleanly', async (t) => {
  const b = await boot({
    sessionHandler: (body) => ({
      ok: true,
      status: 200,
      json: async () => ({
        ok: true,
        session_id: body.action === 'stop' ? null : 'sess-live-1',
        state: body.action === 'stop' ? 'stopped' : 'running',
        mode: body.mode || 'guide',
      }),
    }),
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Start then stop with engine returning state="stopped" clears sessionId cleanly
  click(b.doc.getElementById('cp-btn-start'));
  await settle();
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().sessionId, 'sess-live-1');

  click(b.doc.getElementById('cp-btn-stop'));
  await settle();
  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Stopped');
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().sessionId, null);

  // Retention update returning pruned_count surfaces count and refreshes /computer/runs
  const origFetch = b.window.fetch;
  b.window.fetch = async (url, opts) => {
    if (String(url).endsWith('/computer/retention') && opts?.method === 'POST') {
      return { ok: true, status: 200, json: async () => ({ ok: true, retention: '24h', pruned_count: 2 }) };
    }
    if (String(url).endsWith('/computer/permissions/open') && opts?.method === 'POST') {
      return { ok: false, status: 500, json: async () => ({ ok: false, opened: false, error: 'failed' }) };
    }
    return origFetch(url, opts);
  };

  const runsBefore = b.calls.filter((c) => c.path === '/computer/runs' && c.method === 'GET').length;
  const retention = b.doc.getElementById('cp-retention-select');
  retention.value = '24h';
  retention.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  assert.match(b.doc.getElementById('cp-storage-feedback').textContent, /Pruned 2 expired recordings/i);
  const runsAfter = b.calls.filter((c) => c.path === '/computer/runs' && c.method === 'GET').length;
  assert.ok(runsAfter > runsBefore, 'pruned retention update should refresh runs list');

  // Permissions open failure falls back to Tauri open_permission_settings
  const openBtn = b.doc.querySelector('[data-open-perm="screen_recording"]');
  assert.ok(openBtn);
  click(openBtn);
  await settle();
  assert.ok(
    b.tauriCalls.some((c) => c.cmd === 'open_permission_settings' && c.args?.permission === 'screen_recording'),
    'failed /computer/permissions/open should fall back to Tauri open_permission_settings',
  );
});

// --- 10. QA Hardening Regressions ---

test('Replay prefers payload.filename over extensionless frame_id, reads nested metadata, and sets aria-current', async (t) => {
  const b = await boot({
    runs: [
      {
        run_id: 'run-journal-real',
        metadata: { mode: 'review', app_scope: ['Safari', 'Mail'], title: 'Real journal run' },
        event_count: 2,
      },
    ],
    replays: {
      'run-journal-real': {
        ok: true,
        run_id: 'run-journal-real',
        timeline: [
          {
            seq: 1,
            kind: 'frame',
            frame_id: 'f0001',
            payload: { frame_id: 'f0001', filename: 'f0001.png' },
          },
          {
            seq: 2,
            kind: 'action',
            payload: { verb: 'click', frame_id: 'f0002', filename: 'f0002.webp' },
          },
        ],
      },
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Nested metadata.mode & metadata.app_scope are rendered and searchable
  const runBtn = b.doc.querySelector('[data-run-id="run-journal-real"]');
  assert.ok(runBtn);
  assert.match(runBtn.textContent, /review/);
  assert.match(runBtn.textContent, /Safari, Mail/);

  const search = b.doc.getElementById('cp-runs-search');
  search.value = 'safari';
  search.dispatchEvent(new b.window.Event('input', { bubbles: true }));
  assert.equal(b.doc.querySelectorAll('#cp-runs-list .cp-run-item').length, 1);

  // Clicking run loads f0001.png (NOT extensionless f0001) and marks aria-current="true"
  click(runBtn);
  await settle();
  assert.equal(b.doc.querySelector('[data-run-id="run-journal-real"]').getAttribute('aria-current'), 'true');
  assert.equal(b.doc.querySelector('[data-step-index="0"]').getAttribute('aria-current'), 'true');
  assert.equal(b.doc.querySelector('[data-step-index="1"]').getAttribute('aria-current'), null);
  assert.ok(
    b.calls.some((c) => c.path === '/computer/runs/run-journal-real/frames/f0001.png'),
    'must prefer payload.filename over extensionless frame_id',
  );
  assert.ok(
    !b.calls.some((c) => c.path === '/computer/runs/run-journal-real/frames/f0001'),
    'must not request extensionless frame_id when payload.filename is present',
  );
});

test('Ollama pull reads pct, surfaces mid-stream error without overwriting with ready, and refreshes doctor on success', async (t) => {
  let doctorCalls = 0;
  let modelReady = false;
  const bErr = await boot({
    doctor: () => {
      doctorCalls += 1;
      return {
        ok: true,
        ram_gb: 16,
        recommended_vlm: 'qwen3-vl:4b',
        ollama_status: modelReady ? 'ready' : 'missing_vision_model',
        sandboxes: { docker: { available: false }, lume: { available: false } },
      };
    },
    pullChunks: [
      { delayMs: 10, data: { status: 'downloading', pct: 42 } },
      { delayMs: 10, data: { status: 'error', error: 'disk full while pulling model' } },
    ],
  });
  t.after(() => bErr.close());
  click(bErr.doc.getElementById('tab-computer'));
  await settle();

  click(bErr.doc.getElementById('cp-ollama-pull-btn'));
  await settle(120);
  const errStatus = bErr.doc.getElementById('cp-ollama-pull-status');
  assert.match(errStatus.textContent, /disk full/i);
  assert.doesNotMatch(errStatus.textContent, /ready/i);
  assert.ok(errStatus.classList.contains('is-err') || errStatus.classList.contains('is-error'));
  assert.equal(bErr.doc.getElementById('cp-ollama-progress').value, 42);

  // Clean success reads pct and triggers refreshDoctor() so VLM Needed clears
  doctorCalls = 0;
  modelReady = false;
  const bOk = await boot({
    doctor: () => {
      doctorCalls += 1;
      return {
        ok: true,
        ram_gb: 16,
        recommended_vlm: 'qwen3-vl:4b',
        ollama_status: modelReady ? 'ready' : 'missing_vision_model',
        sandboxes: { docker: { available: false }, lume: { available: false } },
      };
    },
    pullChunks: [
      { delayMs: 10, data: { status: 'downloading', pct: 65 } },
      { delayMs: 10, data: { status: 'success', pct: 100 } },
    ],
  });
  t.after(() => bOk.close());
  click(bOk.doc.getElementById('tab-computer'));
  await settle();
  assert.match(bOk.doc.getElementById('cp-ollama-status').textContent, /VLM Needed/i);

  const callsBeforePull = doctorCalls;
  modelReady = true;
  click(bOk.doc.getElementById('cp-ollama-pull-btn'));
  await settle(150);
  assert.equal(bOk.doc.getElementById('cp-ollama-progress').value, 100);
  assert.ok(doctorCalls > callsBeforePull, 'clean pull success must call refreshDoctor()');
  assert.equal(bOk.doc.getElementById('cp-ollama-status').textContent, 'Ollama Running');
});

test('Wayland tier2 is not clobbered by /computer/doctor, prompt renders neutral pill, and Tauri events sync session', async (t) => {
  const b = await boot({
    doctor: {
      ok: true,
      ram_gb: 16,
      recommended_vlm: 'qwen3-vl:4b',
      ollama_status: 'ready',
      sandboxes: {
        docker: { available: true },
        lume: { available: false },
      },
    },
    permissionsResponses: [
      {
        ok: true,
        screen_recording: 'prompt',
        accessibility: 'denied',
        wayland_tier: 'tier2_gnome',
        needs_restart: false,
      },
    ],
    tauriHandler: async (cmd) => {
      if (cmd === 'relaunch_app') throw new Error('not available');
      return null;
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Re-running refreshDoctor() without wayland fields must NOT clobber tier2_gnome
  await b.window.__PRAISONAI_COMPUTER_PANEL__.refreshDoctor();
  assert.equal(b.doc.getElementById('cp-wayland-pill').classList.contains('is-hidden'), false);

  // Wayland "prompt" renders neutral "Prompt on Connect" pill (not red error)
  const srPill = b.doc.querySelector('[data-permission="screen_recording"] [data-perm-state]');
  assert.ok(srPill);
  assert.equal(srPill.getAttribute('data-perm-state'), 'prompt');
  assert.equal(srPill.textContent, 'Prompt on Connect');
  assert.equal(srPill.classList.contains('is-error'), false);

  // Tauri event listeners registered for emergency stop, toggle guide, toggle pause, stop, confirm decision
  for (const evName of [
    'computer-emergency-stop',
    'computer-toggle-guide',
    'computer-toggle-pause',
    'computer-stop',
    'computer-confirm-decision',
  ]) {
    assert.ok(
      Array.isArray(b.tauriListeners[evName]) && b.tauriListeners[evName].length >= 1,
      `missing Tauri event listener for ${evName}`,
    );
  }

  // Trigger computer-emergency-stop -> stops session UI and refreshes session
  const sessCallsBefore = b.calls.filter((c) => c.path === '/computer/session' && c.method === 'GET').length;
  b.tauriListeners['computer-emergency-stop'][0]({ payload: { reason: 'hotkey' } });
  await settle();
  const sessCallsAfter = b.calls.filter((c) => c.path === '/computer/session' && c.method === 'GET').length;
  assert.ok(sessCallsAfter > sessCallsBefore, 'computer-emergency-stop must call refreshSession()');

  // Local-only toggle & retention revert cleanly when engine rejects POST
  const origFetch = b.window.fetch;
  b.window.fetch = async (url, opts) => {
    if (String(url).endsWith('/computer/session') && opts?.method === 'POST') {
      return { ok: false, status: 500, json: async () => ({ ok: false, error: 'write failed' }) };
    }
    if (String(url).endsWith('/computer/retention') && opts?.method === 'POST') {
      return { ok: false, status: 500, json: async () => ({ ok: false, error: 'retention failed' }) };
    }
    if (String(url).endsWith('/computer/relaunch') && opts?.method === 'POST') {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: false,
          requires_shell_relaunch: true,
          error: 'Relaunch must be triggered by the desktop shell.',
        }),
      };
    }
    return origFetch(url, opts);
  };

  const localToggle = b.doc.getElementById('cp-local-only-toggle');
  const prevLocal = localToggle.getAttribute('aria-checked');
  click(localToggle);
  await settle();
  assert.equal(localToggle.getAttribute('aria-checked'), prevLocal, 'failed local_only POST must revert toggle');

  const retentionSel = b.doc.getElementById('cp-retention-select');
  const prevRet = retentionSel.value;
  retentionSel.value = 'off';
  retentionSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  assert.equal(retentionSel.value, prevRet, 'failed retention POST must revert select');

  // Relaunch fallback surfaces honest error instead of staying stuck on "Relaunching..."
  click(b.doc.getElementById('cp-relaunch-btn'));
  await settle();
  assert.match(b.doc.getElementById('cp-perm-feedback').textContent, /desktop shell/i);
});

test('localOnly defaults to false before sync and pendingExecutionTarget survives session-before-doctor race', async (t) => {
  let resolveDoctor = null;
  const b = await boot({
    doctor: {
      ok: true,
      ram_gb: 32,
      recommended_vlm: 'qwen3-vl:8b',
      ollama_status: 'ready',
      sandboxes: {
        docker: { available: true },
        lume: { available: false },
      },
    },
  });
  t.after(() => b.close());

  // Before opening Computer tab, default state.localOnly matches engine/computer.py (false)
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().localOnly, false);

  // Intercept /computer/doctor so /computer/session resolves first with execution_target: 'docker'
  const origFetch = b.window.fetch;
  b.window.fetch = async (url, opts) => {
    const u = String(url);
    if (u.endsWith('/computer/doctor')) {
      return new Promise((res) => {
        resolveDoctor = () => res(origFetch(url, opts));
      });
    }
    if (u.endsWith('/computer/session') && (!opts || !opts.method || opts.method === 'GET')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          mode: 'guide',
          app_scope: [],
          local_only: false,
          execution_target: 'docker',
          state: 'running',
          session_id: 'sess-race-1',
          redaction_count: 5,
        }),
      };
    }
    return origFetch(url, opts);
  };

  click(b.doc.getElementById('tab-computer'));
  await settle();
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().sessionId, 'sess-race-1');
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().scrubbedSecrets, 5);
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().pendingExecutionTarget, 'docker');

  // Now doctor resolves with docker.available = true -> persisted docker target is restored!
  assert.ok(resolveDoctor, 'expected /computer/doctor call');
  resolveDoctor();
  await settle();
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().executionTarget, 'docker');
  assert.equal(b.doc.getElementById('cp-target-docker').checked, true);
});

test('computer-panel.css and overlay.css ensure .is-hidden overrides component display rules', () => {
  const overlayCss = readFileSync(new URL('../../ui/overlay.css', import.meta.url), 'utf8');
  assert.match(
    PANEL_CSS,
    /#view-computer\s+\.is-hidden[\s\S]*?display:\s*none\s*!important/,
    'computer-panel.css must hide descendant .is-hidden banners/progress bars over component display:flex rules',
  );
  assert.match(
    overlayCss,
    /\.is-hidden\s*\{\s*display:\s*none\s*!important;/,
    'overlay.css must mark .is-hidden display:none !important over later display:flex rules',
  );
});

// --- 11. Live Mode Sync, Task Runner SSE, Voice Controls, Mic Permission & Tray Sync ---

test('Mode clarity banner updates on mode change and syncs live mode via POST /computer/session when active', async (t) => {
  const b = await boot();
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const modeSel = b.doc.getElementById('cp-mode');
  const hint = b.doc.getElementById('cp-mode-hint');
  assert.ok(hint, '#cp-mode-hint missing');
  assert.match(hint.textContent, /never moves your mouse/i);

  // While idle, changing mode updates hint without posting /computer/session
  const postsBefore = b.calls.filter((c) => c.path === '/computer/session' && c.method === 'POST').length;
  modeSel.value = 'review';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  assert.match(hint.textContent, /ConfirmPill/i);
  assert.equal(b.calls.filter((c) => c.path === '/computer/session' && c.method === 'POST').length, postsBefore);

  // Start session -> now changing mode immediately POSTs /computer/session with { mode }
  click(b.doc.getElementById('cp-btn-start'));
  await settle();
  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Running');

  modeSel.value = 'drive';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  assert.match(hint.textContent, /autonomously/i);
  const liveModePost = b.calls.find(
    (c) => c.path === '/computer/session' && c.method === 'POST' && c.body?.mode === 'drive' && !c.body?.action,
  );
  assert.ok(liveModePost, 'changing mode while session active must immediately POST /computer/session { mode }');

  modeSel.value = 'dry-run';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  assert.match(hint.textContent, /without moving your mouse/i);
});

test('Live Task runner auto-starts idle session, streams SSE events into #cp-live-feed, supports Enter, Clear, and Cancel', async (t) => {
  const b = await boot({
    taskEvents: [
      { delayMs: 10, event: 'step', data: { task_id: 't-101', label: 'Observe', thought: 'Looking at Safari' } },
      { delayMs: 10, event: 'annotation', data: { label: 'Highlight Submit', detail: 'Drawing pulse ring' } },
      { delayMs: 10, event: 'action', data: { verb: 'click', summary: '<img src=x> Click Submit', route_tier: 'browser_cdp' } },
      { delayMs: 10, event: 'transcript', data: { speaker: 'Assistant', text: 'Click the blue button.' } },
      { delayMs: 10, event: 'done', data: { summary: 'All done.' } },
    ],
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const input = b.doc.getElementById('cp-task-input');
  const feed = b.doc.getElementById('cp-live-feed');
  assert.ok(input, '#cp-task-input missing');
  assert.ok(feed, '#cp-live-feed missing');

  input.value = 'Help me submit the form';
  input.dispatchEvent(new b.window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
  await settle(220);

  // Auto-started session first, then called POST /computer/task
  const startCall = b.calls.find((c) => c.path === '/computer/session' && c.body?.action === 'start');
  const taskCall = b.calls.find((c) => c.path === '/computer/task' && c.method === 'POST');
  assert.ok(startCall, 'running task from idle should auto-start session first');
  assert.ok(taskCall, 'running task did not POST /computer/task');
  assert.equal(taskCall.headers.Authorization, 'Bearer computer-secret-token-99');
  assert.equal(taskCall.body.goal, 'Help me submit the form');

  // Feed rendered safely via textContent only
  assert.equal(feed.querySelectorAll('img').length, 0, 'live feed must never render HTML tags');
  assert.match(feed.textContent, /Looking at Safari/);
  assert.match(feed.textContent, /Highlight Submit/);
  assert.match(feed.textContent, /<img src=x> Click Submit/);
  assert.match(feed.textContent, /Click the blue button/);
  assert.match(feed.textContent, /All done/);

  // Clear button resets feed
  click(b.doc.getElementById('cp-live-feed-clear'));
  assert.equal(feed.querySelectorAll('.cp-feed-item').length, 0);

  // Cancel aborts in-flight task stream and calls POST /computer/task/cancel
  const bCancel = await boot({
    taskEvents: [
      { delayMs: 10, event: 'step', data: { task_id: 't-cancel-9', label: 'Planning', thought: 'Working…' } },
      { delayMs: 400, event: 'done', data: { summary: 'Should not finish' } },
    ],
  });
  t.after(() => bCancel.close());
  click(bCancel.doc.getElementById('tab-computer'));
  await settle();

  bCancel.doc.getElementById('cp-task-input').value = 'Long task';
  click(bCancel.doc.getElementById('cp-task-run-btn'));
  await settle(70);

  const cancelBtn = bCancel.doc.getElementById('cp-task-cancel-btn');
  assert.equal(cancelBtn.classList.contains('is-hidden'), false, 'Cancel button must appear while task is running');
  click(cancelBtn);
  await settle(80);

  const cancelCall = bCancel.calls.find((c) => c.path === '/computer/task/cancel' && c.method === 'POST');
  assert.ok(cancelCall, 'Cancel did not POST /computer/task/cancel');
  assert.equal(cancelCall.body.task_id, 't-cancel-9');
  assert.equal(cancelBtn.classList.contains('is-hidden'), true);
});

test('Voice controls start/stop/PTT, stream audio meter classes and transcripts, and expose Microphone permission row', async (t) => {
  const b = await boot({
    voiceEvents: [
      { delayMs: 10, event: 'level', data: { level: 0.75 } },
      { delayMs: 10, event: 'state', data: { state: 'listening' } },
      { delayMs: 10, event: 'transcript', data: { text: 'Open System Settings', final: true } },
      { delayMs: 10, event: 'state', data: { state: 'speaking' } },
    ],
    permissionsResponses: [
      { permissions: { screen_recording: 'granted', accessibility: 'denied', microphone: 'denied' } },
    ],
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const voiceModeSel = b.doc.getElementById('cp-voice-mode');
  const voiceToggle = b.doc.getElementById('cp-voice-toggle-btn');
  const voiceStatus = b.doc.getElementById('cp-voice-status');
  const voiceMeter = b.doc.getElementById('cp-voice-meter');
  const voiceTranscript = b.doc.getElementById('cp-voice-transcript');

  assert.equal(voiceModeSel.value, 'off');
  assert.equal(voiceToggle.disabled, true);
  assert.equal(voiceStatus.textContent, 'Voice Off');
  assert.ok(voiceMeter.classList.contains('level-0'));
  // Microphone row hidden while voice is off
  assert.equal(b.doc.querySelector('[data-permission="microphone"]'), null);

  // Switch to hands-free -> Microphone permission row appears with Request Access + Open Settings
  voiceModeSel.value = 'hands-free';
  voiceModeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();

  const micRow = b.doc.querySelector('[data-permission="microphone"]');
  assert.ok(micRow, 'Microphone row must appear when voice mode != off');
  const reqMicBtn = b.doc.querySelector('[data-request-perm="microphone"]');
  const openMicBtn = b.doc.querySelector('[data-open-perm="microphone"]');
  assert.ok(reqMicBtn, 'Microphone Request Access button missing');
  assert.ok(openMicBtn, 'Microphone Open Settings button missing');

  // Open Settings calls POST /computer/permissions/open { permission: 'microphone' }
  click(openMicBtn);
  await settle();
  assert.ok(b.calls.some((c) => c.path === '/computer/permissions/open' && c.body?.permission === 'microphone'));

  // Request Access calls POST /computer/permissions/microphone/request and updates pill to Granted
  click(reqMicBtn);
  await settle();
  assert.ok(b.calls.some((c) => c.path === '/computer/permissions/microphone/request' && c.method === 'POST'));
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().permissions.microphone, 'granted');

  // Start Listening -> POST /computer/voice/start + GET /computer/voice/events SSE
  assert.equal(voiceToggle.disabled, false);
  click(voiceToggle);
  await settle(150);

  const voiceStartCall = b.calls.find((c) => c.path === '/computer/voice/start' && c.method === 'POST');
  const voiceEventsCall = b.calls.find((c) => c.path === '/computer/voice/events' && c.method === 'GET');
  assert.ok(voiceStartCall, 'Start Listening did not POST /computer/voice/start');
  assert.equal(voiceStartCall.body.voice_mode, 'hands-free');
  assert.ok(voiceEventsCall, 'Start Listening did not open GET /computer/voice/events SSE');
  assert.equal(voiceEventsCall.headers.Authorization, 'Bearer computer-secret-token-99');

  // Audio meter updated via CSS class level-6 (0.75 * 8 = 6) with zero inline styles
  assert.ok(voiceMeter.classList.contains('level-6'), 'expected .level-6 class on #cp-voice-meter');
  assert.equal(voiceMeter.getAttribute('aria-valuenow'), '6');
  assert.equal(voiceStatus.textContent, 'Speaking');
  assert.equal(voiceTranscript.textContent, 'Open System Settings');
  assert.match(b.doc.getElementById('cp-live-feed').textContent, /Open System Settings/);
  assert.equal(voiceToggle.textContent, 'Stop Listening');

  // Stop Listening -> POST /computer/voice/stop and resets UI
  click(voiceToggle);
  await settle();
  assert.ok(b.calls.some((c) => c.path === '/computer/voice/stop' && c.method === 'POST'));
  assert.equal(voiceStatus.textContent, 'Voice Off');
  assert.ok(voiceMeter.classList.contains('level-0'));

  // Push-to-Talk -> mousedown / mouseup sends POST /computer/voice/ptt { active: true/false }
  voiceModeSel.value = 'ptt';
  voiceModeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();
  assert.equal(voiceToggle.textContent, 'Hold to Talk');

  voiceToggle.dispatchEvent(new b.window.MouseEvent('mousedown', { bubbles: true }));
  await settle(80);
  voiceToggle.dispatchEvent(new b.window.MouseEvent('mouseup', { bubbles: true }));
  await settle(80);

  assert.ok(b.calls.some((c) => c.path === '/computer/voice/ptt' && c.body?.active === true));
  assert.ok(b.calls.some((c) => c.path === '/computer/voice/ptt' && c.body?.active === false));
});

test('Tray/hotkey events map observing/acting to running cleanly and sync engine via POST /computer/session', async (t) => {
  const b = await boot();
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // Tray triggers Start Live Guide with status="observing"
  b.tauriListeners['computer-toggle-guide'][0]({
    payload: { action: 'start', active: true, source: 'tray', status: 'observing' },
  });
  await settle();

  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Running');
  assert.equal(b.doc.getElementById('cp-btn-pause').disabled, false, 'Pause must be enabled for observing state');
  assert.equal(b.doc.getElementById('cp-btn-stop').disabled, false, 'Stop must be enabled for observing state');
  assert.ok(
    b.calls.some((c) => c.path === '/computer/session' && c.method === 'POST' && c.body?.action === 'start'),
    'computer-toggle-guide must POST /computer/session when engine is not yet in sync',
  );

  // Tray triggers Pause then Resume with status="acting"
  b.tauriListeners['computer-toggle-pause'][0]({
    payload: { action: 'pause', paused: true, source: 'tray', status: 'paused' },
  });
  await settle();
  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Paused');
  assert.ok(
    b.calls.some((c) => c.path === '/computer/session' && c.method === 'POST' && c.body?.action === 'pause'),
    'computer-toggle-pause must POST /computer/session pause',
  );

  b.tauriListeners['computer-toggle-pause'][0]({
    payload: { action: 'resume', paused: false, source: 'tray', status: 'acting' },
  });
  await settle();
  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Running');
  assert.equal(b.doc.getElementById('cp-btn-pause').disabled, false, 'Pause must stay enabled for acting state');
  assert.equal(b.doc.getElementById('cp-btn-stop').disabled, false, 'Stop must stay enabled for acting state');
  assert.ok(
    b.calls.some((c) => c.path === '/computer/session' && c.method === 'POST' && c.body?.action === 'resume'),
    'computer-toggle-pause must POST /computer/session resume',
  );
});

test('Hardening: local_only 403 error mapping, Accessibility pre-flight warning, computer-preempt listener, and PTT ready/transient voice error state', async (t) => {
  const b = await boot({
    permissionsResponses: [
      { permissions: { screen_recording: 'granted', accessibility: 'denied', microphone: 'granted' } },
    ],
    voiceEvents: [
      { delayMs: 10, event: 'state', data: { state: 'ready', active: true, voice_mode: 'ptt' } },
      { delayMs: 10, event: 'error', data: { error: 'Transient planner timeout' } },
    ],
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const panel = b.window.__PRAISONAI_COMPUTER_PANEL__;

  // 1) Local-Only 403 provider error displays real Local-Only message (not "Access denied by OpenAI")
  const loErr = panel.mapProviderError('openai', 403, {
    ok: false,
    error: 'Local-Only Privacy Lock is enabled. Disable Local-Only to test cloud providers.',
  });
  assert.match(loErr, /Local-Only Privacy Lock/i);
  assert.doesNotMatch(loErr, /Access denied by OpenAI/i);

  const generic403 = panel.mapProviderError('openai', 403, { ok: false, error: 'Forbidden' });
  assert.match(generic403, /Access denied by OpenAI/i);

  // 2) Drive mode with Accessibility denied warns immediately in #cp-perm-feedback and #cp-live-feed without calling /computer/task
  const modeSel = b.doc.getElementById('cp-mode');
  modeSel.value = 'drive';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();

  b.doc.getElementById('cp-task-input').value = 'Click Submit';
  click(b.doc.getElementById('cp-task-run-btn'));
  await settle();

  assert.match(b.doc.getElementById('cp-perm-feedback').textContent, /Accessibility/i);
  assert.match(b.doc.getElementById('cp-live-feed').textContent, /Accessibility/i);
  assert.equal(
    b.calls.some((c) => c.path === '/computer/task' && c.method === 'POST'),
    false,
    'Drive mode must not call /computer/task when Accessibility is known denied',
  );

  // 3) computer-preempt Tauri event pauses session, appends live-feed notice, and calls GET /computer/session
  b.tauriListeners['computer-toggle-guide'][0]({
    payload: { action: 'start', active: true, source: 'tray', status: 'running' },
  });
  await settle();
  const callsBeforePreempt = b.calls.filter((c) => c.path === '/computer/session' && c.method === 'GET').length;

  assert.ok(b.tauriListeners['computer-preempt']?.length >= 1, 'computer-preempt listener must be registered');
  b.tauriListeners['computer-preempt'][0]({ payload: { reason: 'mouse_move' } });
  assert.equal(b.doc.getElementById('cp-session-status').textContent, 'Paused');
  assert.match(b.doc.getElementById('cp-live-feed').textContent, /Preempted by user input — session paused/);
  await settle();
  const callsAfterPreempt = b.calls.filter((c) => c.path === '/computer/session' && c.method === 'GET').length;
  assert.ok(callsAfterPreempt > callsBeforePreempt, 'computer-preempt must call refreshSession()');

  // 4) PTT ready pill shows "PTT Ready — Hold to Talk" and transient voice error keeps voiceActive=true
  const voiceModeSel = b.doc.getElementById('cp-voice-mode');
  voiceModeSel.value = 'ptt';
  voiceModeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();

  await panel.startVoice('ptt');
  await settle(100);
  assert.equal(panel.getState().voiceActive, true, 'transient voice error must keep voiceActive=true');
  assert.equal(b.doc.getElementById('cp-voice-status').textContent, 'PTT Ready — Hold to Talk');
  assert.match(b.doc.getElementById('cp-voice-transcript').textContent, /Transient planner timeout/);
});

test('Polish regressions: PTT quick press/release race, voice/task computer_resume + paused resume, and replay auto-selects first frame step', async (t) => {
  let resolveVoiceStart = null;
  const b = await boot({
    runs: [
      {
        run_id: 'run-session-first',
        metadata: { mode: 'guide', goal: 'Inspect Settings' },
      },
    ],
    replays: {
      'run-session-first': {
        run_id: 'run-session-first',
        metadata: { run_id: 'run-session-first', metadata: { goal: 'Inspect Settings' } },
        timeline: [
          { seq: 1, kind: 'session_start', payload: { session_id: 'run-session-first', mode: 'guide' } },
          { seq: 2, kind: 'frame', payload: { filename: 'frame-0002.png', width: 1280, height: 800 } },
          { seq: 3, kind: 'annotation', payload: { label: 'Highlight Wi-Fi' } },
        ],
      },
    },
    voiceStartHandler: async () => new Promise((resolve) => {
      resolveVoiceStart = () => resolve({
        ok: true,
        status: 200,
        json: async () => ({ ok: true, active: true, voice_mode: 'ptt', voice_state: 'ready' }),
      });
    }),
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  // 1) Replay Viewer auto-selects step index 1 (first step with a frame) instead of step 0 (session_start)
  click(b.doc.querySelector('#cp-runs-list .cp-run-item[data-run-id="run-session-first"]'));
  await settle(80);
  assert.equal(
    b.window.__PRAISONAI_COMPUTER_PANEL__.getState().selectedStepIndex,
    1,
    'Replay Viewer must auto-select the first step containing a screenshot frame instead of session_start',
  );
  assert.ok(
    b.calls.some((c) => c.path === '/computer/runs/run-session-first/frames/frame-0002.png'),
    'Replay Viewer must fetch frame from the first frame-bearing step automatically',
  );
  const frameImg = b.doc.getElementById('cp-frame-img');
  assert.equal(frameImg.classList.contains('is-hidden'), false);
  assert.match(frameImg.getAttribute('src'), /^blob:/);

  // 2) PTT quick press & release while /computer/voice/start is in flight:
  //    - invokes computer_resume via Tauri IPC when starting from idle
  //    - does NOT send POST /computer/voice/ptt { active: true } after early release
  const voiceModeSel = b.doc.getElementById('cp-voice-mode');
  const voiceToggle = b.doc.getElementById('cp-voice-toggle-btn');
  voiceModeSel.value = 'ptt';
  voiceModeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();

  const resumesBeforeVoice = b.tauriCalls.filter((c) => c.cmd === 'computer_resume').length;
  voiceToggle.dispatchEvent(new b.window.MouseEvent('mousedown', { bubbles: true }));
  await settle(20);
  // Release BEFORE /computer/voice/start finishes
  voiceToggle.dispatchEvent(new b.window.MouseEvent('mouseup', { bubbles: true }));
  await settle(20);
  assert.ok(resolveVoiceStart, 'expected /computer/voice/start to be in flight');
  resolveVoiceStart();
  await settle(80);

  const resumesAfterVoice = b.tauriCalls.filter((c) => c.cmd === 'computer_resume').length;
  assert.ok(
    resumesAfterVoice > resumesBeforeVoice,
    'startVoiceSession from idle must invoke computer_resume to clear any prior emergency stop',
  );
  assert.equal(
    b.calls.some((c) => c.path === '/computer/voice/ptt' && c.body?.active === true),
    false,
    'PTT quick press/release must abort sending { active: true } when released during startVoiceSession',
  );
  assert.equal(
    b.window.__PRAISONAI_COMPUTER_PANEL__.getState().voiceState,
    'ready',
    'PTT state must settle to ready (not stuck in listening)',
  );

  // 3) Running a task while session is paused calls sendSessionAction("resume") + computer_resume before /computer/task
  click(b.doc.getElementById('cp-btn-start'));
  await settle();
  click(b.doc.getElementById('cp-btn-pause'));
  await settle();
  assert.equal(b.window.__PRAISONAI_COMPUTER_PANEL__.getState().sessionStatus, 'paused');

  const resumesBeforeTask = b.tauriCalls.filter((c) => c.cmd === 'computer_resume').length;
  b.doc.getElementById('cp-task-input').value = 'Continue after pause';
  click(b.doc.getElementById('cp-task-run-btn'));
  await settle(120);

  const resumesAfterTask = b.tauriCalls.filter((c) => c.cmd === 'computer_resume').length;
  assert.ok(resumesAfterTask > resumesBeforeTask, 'running a task from paused must invoke computer_resume');
  const resumeIdx = b.calls.findIndex((c) => c.path === '/computer/session' && c.body?.action === 'resume');
  const taskIdx = b.calls.findIndex((c) => c.path === '/computer/task' && c.body?.goal === 'Continue after pause');
  assert.ok(resumeIdx >= 0, 'running a task while paused must POST /computer/session { action: "resume" }');
  assert.ok(taskIdx > resumeIdx, 'POST /computer/session resume must precede POST /computer/task');
});

// --- 12. macOS Self-Healing Permissions, Wayland Guard & Immediate Focus Polling ---

test('macOS permissions: Wayland banner hidden on macOS, applyDoctorData reads doctor.permissions, revoked_but_cached preserved, native grant/reset & immediate focus poll', async (t) => {
  const b = await boot({
    doctor: {
      ok: true,
      os: 'Darwin',
      platform: 'macos',
      wayland_tier: 'tier2_gnome',
      ram_gb: 32,
      recommended_vlm: 'qwen3-vl:8b',
      ollama_status: 'ready',
      sandboxes: { docker: { available: false }, lume: { available: false } },
      doctor: {
        permissions: {
          screen_recording: 'revoked_but_cached',
          accessibility: 'denied',
          microphone: 'restricted',
        },
        needs_restart: true,
        signing: {
          is_adhoc: true,
          cdhash: 'cdhash-v2',
          last_granted_cdhash: 'cdhash-v1',
          stale_tcc_likely: true,
          duplicate_bundles: [
            '/Applications/PraisonAI.app',
            '/Users/tester/Downloads/PraisonAI.app',
          ],
        },
      },
    },
    permissionsResponses: [
      {
        ok: true,
        os: 'Darwin',
        platform: 'macos',
        wayland_tier: 'tier2_gnome',
        screen_recording: 'revoked_but_cached',
        accessibility: 'denied',
        microphone: 'restricted',
        needs_restart: true,
        signing: {
          is_adhoc: true,
          cdhash: 'cdhash-v2',
          last_granted_cdhash: 'cdhash-v1',
          stale_tcc_likely: true,
          duplicate_bundles: [
            '/Applications/PraisonAI.app',
            '/Users/tester/Downloads/PraisonAI.app',
          ],
        },
      },
      {
        ok: true,
        os: 'Darwin',
        platform: 'macos',
        screen_recording: 'granted',
        accessibility: 'granted',
        microphone: 'unavailable',
        needs_restart: false,
      },
      {
        ok: true,
        os: 'Darwin',
        platform: 'macos',
        screen_recording: 'revoked_but_cached',
        accessibility: 'unknown',
        microphone: 'unknown',
        needs_restart: true,
      },
    ],
    tauriHandler: async (cmd, args) => {
      if (cmd === 'request_permission') return { ok: true, kind: args?.kind, opened_settings: true, message: 'Native prompt opened.' };
      if (cmd === 'reset_permission') return { ok: true, kind: args?.kind, message: 'Reset done.' };
      return null;
    },
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const panel = b.window.__PRAISONAI_COMPUTER_PANEL__;

  // 1) GNOME Wayland banner MUST stay strictly hidden on macOS (both class and hidden attr)
  const waylandPill = b.doc.getElementById('cp-wayland-pill');
  assert.equal(waylandPill.classList.contains('is-hidden'), true, 'Wayland pill must be hidden on macOS');
  assert.equal(waylandPill.hidden, true, 'Wayland pill hidden attribute must be true on macOS');

  // 2) applyDoctorData extracted nested doc.doctor.permissions & signing and preserved revoked_but_cached
  assert.equal(panel.getState().permissions.screen_recording, 'revoked_but_cached');
  assert.equal(panel.getState().permissions.microphone, 'restricted');
  const srPill = b.doc.querySelector('[data-permission="screen_recording"] [data-perm-state]');
  assert.equal(srPill.getAttribute('data-perm-state'), 'revoked_but_cached');

  // 3) Relaunch banner shows accurate revoked message
  const relaunchBanner = b.doc.getElementById('cp-relaunch-banner');
  assert.equal(relaunchBanner.classList.contains('is-hidden'), false);
  assert.match(b.doc.getElementById('cp-relaunch-text').textContent, /revoked in System Settings/i);

  // 4) Self-healing macOS TCC recovery banner is visible, emphasized, lists duplicate bundles, and calls reset_permission
  const tccBanner = b.doc.getElementById('cp-tcc-recovery-banner');
  assert.equal(tccBanner.classList.contains('is-hidden'), false);
  assert.equal(tccBanner.classList.contains('is-warn'), true);
  assert.match(b.doc.getElementById('cp-tcc-recovery-detail').textContent, /\/Users\/tester\/Downloads\/PraisonAI\.app/);

  // Switch to Drive mode so both Screen Recording & Accessibility rows render with Grant Permission buttons
  const modeSel = b.doc.getElementById('cp-mode');
  modeSel.value = 'drive';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();

  const grantSrBtn = b.doc.querySelector('[data-grant-perm="screen_recording"]');
  const grantAxBtn = b.doc.querySelector('[data-grant-perm="accessibility"]');
  assert.ok(grantSrBtn, 'Grant Permission button missing for screen_recording');
  assert.ok(grantAxBtn, 'Grant Permission button missing for accessibility');

  // 5) Grant Permission prefers Tauri invoke('request_permission', { kind }) over Python HTTP
  const pyReqBefore = b.calls.filter((c) => c.path === '/computer/permissions/request' || c.path === '/computer/permissions/open').length;
  click(grantAxBtn);
  await settle();
  assert.ok(
    b.tauriCalls.some((c) => c.cmd === 'request_permission' && c.args?.kind === 'accessibility'),
    'Grant Permission must invoke Tauri request_permission first',
  );
  const pyReqAfter = b.calls.filter((c) => c.path === '/computer/permissions/request' || c.path === '/computer/permissions/open').length;
  assert.equal(pyReqAfter, pyReqBefore, 'When Tauri request_permission succeeds, Python permission routes must not be called');

  // Now permissions transitioned to all granted (from poll triggered after request) -> relaunch & TCC banners hide!
  assert.equal(panel.getState().permissions.screen_recording, 'granted');
  assert.equal(panel.getState().permissions.accessibility, 'granted');
  assert.equal(panel.getState().permissions.microphone, 'unavailable');
  assert.equal(b.doc.getElementById('cp-relaunch-banner').classList.contains('is-hidden'), true,
    'Relaunch banner must hide when cleanly granted');
  assert.equal(b.doc.getElementById('cp-tcc-recovery-banner').classList.contains('is-hidden'), true,
    'TCC recovery banner must hide when cleanly granted');

  // 6) Immediate focus polling fires with zero 1.5s delay EVEN when previously all granted -> picks up revocation!
  const permCallsBeforeFocus = b.calls.filter((c) => c.path === '/computer/permissions').length;
  b.window.dispatchEvent(new b.window.Event('focus'));
  await settle(60);
  const permCallsAfterFocus = b.calls.filter((c) => c.path === '/computer/permissions').length;
  assert.ok(permCallsAfterFocus > permCallsBeforeFocus, 'window focus must immediately poll /computer/permissions');
  assert.equal(panel.getState().permissions.screen_recording, 'revoked_but_cached');
  assert.equal(panel.getState().permissions.accessibility, 'unknown');

  // 7) Clicking Reset & Re-grant invokes Tauri reset_permission and immediately refreshes permissions
  const permCallsBeforeReset = b.calls.filter((c) => c.path === '/computer/permissions').length;
  click(b.doc.getElementById('cp-tcc-reset-btn'));
  await settle(80);
  assert.ok(
    b.tauriCalls.some((c) => c.cmd === 'reset_permission' && c.args?.kind === 'all'),
    'Reset & Re-grant button must invoke Tauri reset_permission',
  );
  const permCallsAfterReset = b.calls.filter((c) => c.path === '/computer/permissions').length;
  assert.ok(permCallsAfterReset > permCallsBeforeReset, 'Reset & Re-grant must refresh /computer/permissions immediately');
});

test('Permissions hardening: 1-element duplicate_bundles, granted pill text, single-perm reset, structured reset error, and cross-OS opened_settings fallback', async (t) => {
  // Part A: macOS with 1 duplicate bundle, screen_recording granted + accessibility denied (ad-hoc build),
  // structured reset_permission { ok: false, error } must NOT double-invoke engine HTTP.
  const bMac = await boot({
    doctor: {
      ...DEFAULT_DOCTOR,
      os: 'Darwin',
      platform: 'macos',
      doctor: {
        permissions: {
          screen_recording: 'granted',
          accessibility: 'denied',
          microphone: 'unknown',
        },
        needs_restart: false,
        signing: {
          is_adhoc: true,
          cdhash: 'cdhash-1',
          stale_tcc_likely: true,
          duplicate_bundles: ['/Users/tester/Downloads/PraisonAI.app'],
        },
      },
    },
    permissionsResponses: [
      {
        ok: true,
        os: 'Darwin',
        platform: 'macos',
        screen_recording: 'granted',
        accessibility: 'denied',
        microphone: 'unknown',
        needs_restart: false,
        signing: {
          is_adhoc: true,
          cdhash: 'cdhash-1',
          stale_tcc_likely: true,
          duplicate_bundles: ['/Users/tester/Downloads/PraisonAI.app'],
        },
      },
      {
        ok: true,
        os: 'Darwin',
        platform: 'macos',
        screen_recording: 'granted',
        accessibility: 'granted',
        microphone: 'unknown',
        needs_restart: false,
      },
    ],
    tauriHandler: async (cmd, args) => {
      if (cmd === 'reset_permission') {
        return { ok: false, kind: args?.kind, error: 'tccutil exited 1: permission denied' };
      }
      return null;
    },
  });
  t.after(() => bMac.close());
  click(bMac.doc.getElementById('tab-computer'));
  await settle();

  // In default Guide mode, only screen_recording is required and it IS granted -> pill says 'All required permissions granted'
  const reqPill = bMac.doc.getElementById('cp-perms-req-pill');
  assert.equal(reqPill.textContent, 'All required permissions granted');
  assert.equal(reqPill.classList.contains('is-ok'), true);

  // Switch to Drive mode: screen_recording is granted, accessibility is denied -> missing pill lists only Accessibility
  const modeSel = bMac.doc.getElementById('cp-mode');
  modeSel.value = 'drive';
  modeSel.dispatchEvent(new bMac.window.Event('change', { bubbles: true }));
  await settle();

  assert.equal(reqPill.textContent, '1 permission required: Accessibility');
  assert.equal(reqPill.classList.contains('is-ok'), false);

  // 1-element duplicate_bundles shows duplicate copy warning in TCC recovery banner
  const tccDetail = bMac.doc.getElementById('cp-tcc-recovery-detail');
  assert.equal(tccDetail.classList.contains('is-hidden'), false);
  assert.match(tccDetail.textContent, /\/Users\/tester\/Downloads\/PraisonAI\.app/);

  // Single-permission failure when other perm is granted targets ONLY the broken perm (accessibility), NOT 'all'
  const resetBtn = bMac.doc.getElementById('cp-tcc-reset-btn');
  assert.equal(resetBtn.getAttribute('data-reset-perm'), 'accessibility');

  // Clicking Reset invokes Tauri reset_permission('accessibility'); structured { ok: false, error } surfaces error
  // and MUST NOT fall through to POST /computer/permissions/reset (no duplicate tccutil invocation)
  const pyResetBefore = bMac.calls.filter((c) => c.path === '/computer/permissions/reset').length;
  click(resetBtn);
  await settle();
  assert.ok(
    bMac.tauriCalls.some((c) => c.cmd === 'reset_permission' && c.args?.kind === 'accessibility'),
    'Reset button must pass single broken permission kind=accessibility',
  );
  const pyResetAfter = bMac.calls.filter((c) => c.path === '/computer/permissions/reset').length;
  assert.equal(pyResetAfter, pyResetBefore, 'Structured Tauri { ok: false } must not double-invoke engine /permissions/reset');
  assert.match(bMac.doc.getElementById('cp-perm-feedback').textContent, /tccutil exited 1/i);
  assert.equal(bMac.doc.getElementById('cp-perm-feedback').classList.contains('is-error'), true);

  // Part B: Windows/Linux cross-OS fallback when Tauri request_permission returns opened_settings: false
  const bWin = await boot({
    doctor: {
      ...DEFAULT_DOCTOR,
      os: 'Windows',
      platform: 'windows',
      doctor: {
        permissions: {
          screen_recording: 'denied',
          accessibility: 'denied',
          microphone: 'unknown',
        },
        needs_restart: false,
      },
    },
    permissionsResponses: [
      {
        ok: true,
        os: 'Windows',
        platform: 'windows',
        screen_recording: 'denied',
        accessibility: 'denied',
        microphone: 'unknown',
        needs_restart: false,
      },
    ],
    tauriHandler: async (cmd, args) => {
      if (cmd === 'request_permission') {
        return { ok: true, kind: args?.kind, opened_settings: false };
      }
      if (cmd === 'open_permission_settings') {
        return { ok: true, permission: args?.permission };
      }
      return null;
    },
  });
  t.after(() => bWin.close());
  click(bWin.doc.getElementById('tab-computer'));
  await settle();

  // Switch to Drive mode so both Grant and Open Settings buttons are visible
  const winModeSel = bWin.doc.getElementById('cp-mode');
  winModeSel.value = 'drive';
  winModeSel.dispatchEvent(new bWin.window.Event('change', { bubbles: true }));
  await settle();

  // Clicking Grant Permission falls through from request_permission (opened_settings: false) -> open_permission_settings
  const grantBtn = bWin.doc.querySelector('[data-grant-perm="screen_recording"]');
  assert.ok(grantBtn, 'Grant button missing on Windows');
  click(grantBtn);
  await settle();
  assert.ok(
    bWin.tauriCalls.some((c) => c.cmd === 'request_permission' && c.args?.kind === 'screen_recording'),
    'Grant Permission should try request_permission first',
  );
  assert.ok(
    bWin.tauriCalls.some((c) => c.cmd === 'open_permission_settings' && c.args?.permission === 'screen_recording'),
    'Grant Permission must fall through to open_permission_settings when opened_settings is false',
  );
  assert.doesNotMatch(
    bWin.doc.getElementById('cp-perm-feedback').textContent,
    /macOS/i,
    'Non-macOS requestOsPermission feedback must not hardcode macOS',
  );

  // Clicking Open Settings also falls through from request_permission (opened_settings: false) -> open_permission_settings
  const openBtn = bWin.doc.querySelector('[data-open-perm="accessibility"]');
  assert.ok(openBtn, 'Open Settings button missing on Windows');
  click(openBtn);
  await settle();
  assert.ok(
    bWin.tauriCalls.some((c) => c.cmd === 'open_permission_settings' && c.args?.permission === 'accessibility'),
    'Open Settings must fall through to open_permission_settings when request_permission returns opened_settings: false',
  );

  // Part C: relaunchResetBtn syncs selective resetKind (data-reset-perm) with tccResetBtn
  // when screen_recording is revoked_but_cached while accessibility is granted
  const bRev = await boot({
    doctor: {
      ...DEFAULT_DOCTOR,
      os: 'Darwin',
      platform: 'macos',
      doctor: {
        permissions: {
          screen_recording: 'revoked_but_cached',
          accessibility: 'granted',
          microphone: 'unknown',
        },
        needs_restart: true,
        signing: {
          is_adhoc: true,
          cdhash: 'cdhash-rev-1',
          stale_tcc_likely: true,
          duplicate_bundles: [],
        },
      },
    },
    permissionsResponses: [
      {
        ok: true,
        os: 'Darwin',
        platform: 'macos',
        screen_recording: 'revoked_but_cached',
        accessibility: 'granted',
        microphone: 'unknown',
        needs_restart: true,
        signing: {
          is_adhoc: true,
          cdhash: 'cdhash-rev-1',
          stale_tcc_likely: true,
          duplicate_bundles: [],
        },
      },
    ],
    tauriHandler: async (cmd, args) => {
      if (cmd === 'reset_permission') {
        return { ok: true, kind: args?.kind, message: 'Reset screen_recording only.' };
      }
      return null;
    },
  });
  t.after(() => bRev.close());
  click(bRev.doc.getElementById('tab-computer'));
  await settle();

  const revTccResetBtn = bRev.doc.getElementById('cp-tcc-reset-btn');
  const revRelaunchResetBtn = bRev.doc.getElementById('cp-relaunch-reset-btn');
  assert.equal(revRelaunchResetBtn.classList.contains('is-hidden'), false);
  assert.equal(revTccResetBtn.getAttribute('data-reset-perm'), 'screen_recording');
  assert.equal(
    revRelaunchResetBtn.getAttribute('data-reset-perm'),
    'screen_recording',
    'relaunchResetBtn must share selective reset target with tccResetBtn',
  );
  click(revRelaunchResetBtn);
  await settle();
  assert.ok(
    bRev.tauriCalls.some((c) => c.cmd === 'reset_permission' && c.args?.kind === 'screen_recording'),
    'Clicking relaunchResetBtn must invoke reset_permission with selective kind=screen_recording (not all)',
  );
});

test('Voice stream events surface done completions and errors in #cp-live-feed and #cp-session-feedback', async (t) => {
  const b = await boot({
    permissionsResponses: [
      { permissions: { screen_recording: 'granted', accessibility: 'granted', microphone: 'granted' } },
    ],
    voiceEvents: [
      { delayMs: 10, event: 'done', data: { summary: '   ' } },
      { delayMs: 10, event: 'done', data: { summary: 'Opened System Settings via voice.' } },
      { delayMs: 10, event: 'error', data: { error: 'Privacy pause: password field detected' } },
    ],
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const panel = b.window.__PRAISONAI_COMPUTER_PANEL__;
  await panel.startVoice('hands-free');
  await settle(120);

  const feed = b.doc.getElementById('cp-live-feed');
  const doneItems = feed.querySelectorAll('li[data-feed-kind="done"]');
  assert.equal(doneItems.length, 1, 'non-empty voice done event must append exactly one done item (empty done ignored)');
  assert.equal(doneItems[0].classList.contains('is-done'), true);
  assert.match(doneItems[0].textContent, /Opened System Settings via voice\./);

  const errorItems = feed.querySelectorAll('li[data-feed-kind="error"]');
  assert.equal(errorItems.length, 1, 'voice error event must append an error item to #cp-live-feed');
  assert.equal(errorItems[0].classList.contains('is-error'), true);
  assert.match(errorItems[0].textContent, /Privacy pause: password field detected/);
  assert.equal(errorItems[0].querySelector('.cp-feed-status')?.textContent, 'error');

  assert.equal(
    b.doc.getElementById('cp-voice-transcript').textContent,
    'Privacy pause: password field detected',
  );

  const feedback = b.doc.getElementById('cp-session-feedback');
  assert.equal(feedback.textContent, 'Privacy pause: password field detected');
  assert.equal(feedback.classList.contains('is-error'), true);
  assert.equal(feedback.classList.contains('is-ok'), false);

  // Also verify traceback payloads are scrubbed to plain-English fallback in feed and session feedback
  const bScrub = await boot({
    permissionsResponses: [
      { permissions: { screen_recording: 'granted', accessibility: 'granted', microphone: 'granted' } },
    ],
    voiceEvents: [
      { delayMs: 10, event: 'error', data: { message: 'Traceback (most recent call last):\n  File "voice.py", line 9\nRuntimeError: boom' } },
      { delayMs: 10, event: 'error', data: {} },
    ],
  });
  t.after(() => bScrub.close());
  click(bScrub.doc.getElementById('tab-computer'));
  await settle();

  await bScrub.window.__PRAISONAI_COMPUTER_PANEL__.startVoice('hands-free');
  await settle(120);

  const scrubErrs = bScrub.doc.querySelectorAll('#cp-live-feed li[data-feed-kind="error"]');
  assert.equal(scrubErrs.length, 2, 'scrubbed and empty voice errors must both append to #cp-live-feed');
  assert.match(scrubErrs[0].textContent, /Voice session error\./);
  assert.doesNotMatch(scrubErrs[0].textContent, /Traceback/i);
  assert.match(scrubErrs[1].textContent, /Voice session error\./);
  assert.equal(bScrub.doc.getElementById('cp-session-feedback').textContent, 'Voice session error.');
  assert.equal(bScrub.doc.getElementById('cp-session-feedback').classList.contains('is-error'), true);
});

test('Mode dropdown syncs to backend via POST /computer/mode when voice is active while idle, and voice stream renders confirm & syncs session', async (t) => {
  const b = await boot({
    permissionsResponses: [
      { permissions: { screen_recording: 'granted', accessibility: 'granted', microphone: 'granted' } },
    ],
    voiceEvents: [
      { delayMs: 15, event: 'task_start', data: { goal: 'Delete file', mode: 'drive' } },
      { delayMs: 15, event: 'confirm', data: { summary: 'Delete <img src=x> report.pdf', app_name: 'Finder' } },
      { delayMs: 15, event: 'done', data: { summary: 'Cancelled.' } },
    ],
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const panel = b.window.__PRAISONAI_COMPUTER_PANEL__;
  const modeSel = b.doc.getElementById('cp-mode');
  const sessionStatus = b.doc.getElementById('cp-session-status');
  assert.equal(sessionStatus.textContent, 'Idle');

  // Start voice first while sessionStatus === 'idle' (exact desync repro!)
  await panel.startVoice('hands-free');
  assert.equal(panel.getState().voiceActive, true);

  // Switch mode dropdown to 'drive' while sessionStatus is still 'idle'
  modeSel.value = 'drive';
  modeSel.dispatchEvent(new b.window.Event('change', { bubbles: true }));
  await settle();

  const modeSyncCall = b.calls.find(
    (c) => c.path === '/computer/mode' && c.method === 'POST' && c.body?.mode === 'drive',
  );
  assert.ok(
    modeSyncCall,
    'Changing Mode dropdown while voice is active and sessionStatus is idle must sync mode via POST /computer/mode',
  );
  assert.equal(modeSyncCall.headers.Authorization, 'Bearer computer-secret-token-99');

  // Wait for voice SSE events (task_start, confirm, done)
  await settle(150);

  const feed = b.doc.getElementById('cp-live-feed');
  const confirmItems = feed.querySelectorAll('li[data-feed-kind="confirm"]');
  assert.equal(confirmItems.length, 1, 'confirm voice event must render in #cp-live-feed');
  assert.equal(confirmItems[0].classList.contains('is-confirm'), true);
  assert.match(confirmItems[0].textContent, /Waiting for confirmation \(Finder\): Delete <img src=x> report\.pdf/);
  assert.equal(confirmItems[0].querySelector('img'), null, 'confirm feed item must never parse HTML');

  // Verify refreshSession() was called on voice task lifecycle events
  const sessionGets = b.calls.filter((c) => c.path === '/computer/session' && c.method === 'GET');
  assert.ok(
    sessionGets.length >= 2,
    `Expected refreshSession() GET /computer/session calls on voice lifecycle events, got ${sessionGets.length}`,
  );
});

test('startVoiceSession preserves microphone=unavailable and voiceState=error on mic_unavailable (and prompt on mic_prompt)', async (t) => {
  let voiceResponse = {
    ok: false,
    status: 400,
    json: async () => ({
      ok: false,
      code: 'mic_unavailable',
      voice_state: 'error',
      microphone: 'unavailable',
      error: 'No microphone device is available. Connect a microphone and try again.',
    }),
  };
  const b = await boot({
    permissionsResponses: [
      { permissions: { screen_recording: 'granted', accessibility: 'granted', microphone: 'unavailable' } },
    ],
    voiceStartHandler: async () => voiceResponse,
  });
  t.after(() => b.close());
  click(b.doc.getElementById('tab-computer'));
  await settle();

  const panel = b.window.__PRAISONAI_COMPUTER_PANEL__;
  const startedUnavail = await panel.startVoice('hands-free');
  await settle();
  assert.equal(startedUnavail, false);
  assert.equal(panel.getState().voiceState, 'error');
  assert.equal(panel.getState().permissions.microphone, 'unavailable');
  assert.equal(
    b.doc.querySelector('[data-permission="microphone"] [data-perm-state]')?.getAttribute('data-perm-state'),
    'unavailable',
  );
  assert.match(b.doc.getElementById('cp-voice-transcript').textContent, /No microphone device is available/);

  // Also ensure mic_prompt does not overwrite microphone permission with denied.
  voiceResponse = {
    ok: false,
    status: 400,
    json: async () => ({
      ok: false,
      code: 'mic_prompt',
      voice_state: 'off',
      microphone: 'prompt',
      error: 'Microphone permission prompt is pending.',
    }),
  };
  const startedPrompt = await panel.startVoice('hands-free');
  await settle();
  assert.equal(startedPrompt, false);
  assert.equal(panel.getState().voiceState, 'off');
  assert.equal(panel.getState().permissions.microphone, 'prompt');
  assert.equal(
    b.doc.querySelector('[data-permission="microphone"] [data-perm-state]')?.getAttribute('data-perm-state'),
    'prompt',
  );
});
