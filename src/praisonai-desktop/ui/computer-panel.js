/* Externalized PraisonAI Desktop Computer Use Panel.
 * Zero inline styles, zero .style.* mutations, zero innerHTML, zero raw fetch().
 * All engine requests route strictly through window.engineFetch(). */
(function initComputerPanel() {
  'use strict';

  const ROUTE_TIER_LABELS = {
    native_tool: 'Native Tool',
    'native-tool': 'Native Tool',
    tool: 'Native Tool',
    mcp: 'MCP',
    coding_cli: 'Coding CLI',
    'coding-cli': 'Coding CLI',
    cli: 'Coding CLI',
    browser_cdp: 'Browser CDP',
    'browser-cdp': 'Browser CDP',
    cdp: 'Browser CDP',
    browser: 'Browser CDP',
    native_gui: 'Native GUI',
    'native-gui': 'Native GUI',
    desktop_gui: 'Native GUI',
    gui: 'Native GUI',
  };

  const PROVIDER_LABELS = {
    openai: 'OpenAI',
    anthropic: 'Anthropic',
    gemini: 'Gemini',
    openrouter: 'OpenRouter',
  };

  const MCP_BRIDGE_TOOLS_FALLBACK = [
    'computer_observe',
    'computer_guide',
    'computer_act',
    'computer_annotate',
    'computer_stop',
    'computer_decide',
    'computer_set_mode',
  ];

  const MCP_BRIDGE_CHIP_LABELS = {
    cursor: 'Cursor',
    'claude-code': 'Claude Code',
    windsurf: 'Windsurf',
    vscode: 'VS Code',
    zed: 'Zed',
    codex: 'Codex',
    'claude-desktop': 'Claude Desktop',
    antigravity: 'Antigravity',
  };

  function buildFallbackMcpBridgeClients(mode) {
    const safeMode = mode === 'assist' ? 'assist' : 'guide';
    const args = ['mcp', 'serve', '--computer', '--mode', safeMode];
    const mk = (id, name, pathHint, containerKey, shape) => {
      const entry = shape === 'copilot'
        ? { type: 'stdio', command: 'praisonai', args, tools: ['*'] }
        : shape === 'typed'
          ? { type: 'stdio', command: 'praisonai', args }
          : { command: 'praisonai', args };
      const doc = { [containerKey]: { 'praisonai-computer': entry } };
      return {
        id,
        name,
        config_path_hint: pathHint,
        snippet_json: JSON.stringify(doc, null, 2),
        cli_command: `praisonai ${args.join(' ')}`,
        deep_link: null,
        tools: [...MCP_BRIDGE_TOOLS_FALLBACK],
        default_mode: safeMode,
      };
    };
    return [
      mk('cursor', 'Cursor', '~/.cursor/mcp.json', 'mcpServers', 'mcpServers'),
      mk('claude-code', 'Claude Code', '~/.claude.json', 'mcpServers', 'typed'),
      mk('windsurf', 'Windsurf', '~/.config/devin/mcp_config.json', 'mcpServers', 'mcpServers'),
      mk('vscode', 'VS Code', '~/.copilot/mcp-config.json', 'mcpServers', 'copilot'),
      mk('zed', 'Zed', '~/.config/zed/settings.json', 'context_servers', 'zed'),
      mk('codex', 'Codex', '~/.codex/config.toml', 'mcp_servers', 'codex'),
    ];
  }

  const MODE_PERMISSIONS = {
    chat: [],
    'dry-run': [],
    guide: ['screen_recording'],
    review: ['screen_recording', 'accessibility'],
    drive: ['screen_recording', 'accessibility'],
  };

  const MODE_HINTS = {
    guide: 'Guide mode observes and draws highlights/arrows only — it never moves your mouse or clicks.',
    review: 'Review mode asks for 1-click confirmation (ConfirmPill) before every click or keystroke.',
    drive: 'Drive mode controls mouse & keyboard autonomously (ConfirmPill for high-risk actions; press Esc twice or move mouse to take over).',
    'dry-run': 'Dry Run plans steps without moving your mouse or clicking.',
  };

  const VOICE_STATUS_LABELS = {
    off: 'Voice Off',
    ready: 'PTT Ready — Hold to Talk',
    listening: 'Listening',
    thinking: 'Thinking',
    speaking: 'Speaking',
    mic_denied: 'Mic Denied',
    no_stt: 'No STT',
    error: 'Voice Error',
  };

  const PERM_META = {
    screen_recording: {
      title: 'Screen Recording',
      desc: 'Allows PraisonAI to read what is on screen and draw guidance overlays.',
      macLabel: 'Open Screen Recording Settings',
      winLabel: 'Open Capture Privacy Settings',
      linuxLabel: 'Open Desktop Portal Permissions',
    },
    accessibility: {
      title: 'Accessibility / Input Control',
      desc: 'Allows PraisonAI to inspect UI trees and execute approved clicks or keystrokes.',
      macLabel: 'Open Accessibility Settings',
      winLabel: 'Open Input & Accessibility Settings',
      linuxLabel: 'Open Remote Desktop Portal Settings',
    },
    microphone: {
      title: 'Microphone',
      desc: 'Allows hands-free and push-to-talk voice commands during Computer Use sessions.',
      macLabel: 'Open Microphone Settings',
      winLabel: 'Open Microphone Privacy Settings',
      linuxLabel: 'Open Audio Input Permissions',
    },
  };

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === undefined || v === null || v === false) continue;
        if (k === 'className') node.className = String(v);
        else if (k === 'disabled') node.disabled = Boolean(v);
        else if (k === 'checked') node.checked = Boolean(v);
        else if (k === 'hidden') node.hidden = Boolean(v);
        else if (k === 'value') node.value = String(v);
        else node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function clearChildren(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function formatRouteTier(raw) {
    if (!raw) return 'Native Tool';
    const key = String(raw).trim().toLowerCase();
    return ROUTE_TIER_LABELS[key] || String(raw).trim();
  }

  function sanitizePlainError(msg, fallback) {
    const s = String(msg || '').trim();
    if (!s) return fallback;
    if (/Traceback \(most recent call last\)|File "[^"]+", line \d+|\n\s+at\s+/i.test(s)) {
      return fallback;
    }
    return s.split('\n')[0].slice(0, 180);
  }

  function mapProviderError(providerKey, status, payload, err) {
    const name = PROVIDER_LABELS[providerKey] || providerKey || 'Provider';
    const rawMsg = payload && (payload.hint || payload.error || payload.message || payload.detail);
    const lowMsg = String(rawMsg || '').toLowerCase();
    const isLocalOnlyBlocked = Boolean(
      (payload && (
        payload.local_only === true
        || String(payload.code || '').toLowerCase() === 'local_only_blocked'
        || String(payload.code || '').toLowerCase() === 'local_only_locked'
        || String(payload.kind || '').toLowerCase() === 'local_only'
      ))
      || lowMsg.includes('local-only')
      || lowMsg.includes('local_only')
      || lowMsg.includes('privacy lock'),
    );
    if (isLocalOnlyBlocked) {
      return sanitizePlainError(
        rawMsg,
        'Local-Only Privacy Lock is enabled. Disable Local-Only to test cloud providers.',
      );
    }
    if (status === 401) {
      return `Invalid API key for ${name}. Check your key and try again.`;
    }
    if (status === 403) {
      return `Access denied by ${name}. Verify your API key permissions or model access.`;
    }
    if (status === 429) {
      return `Rate limit or quota exceeded for ${name}. Wait a moment or check your billing limits.`;
    }
    if (status >= 500) {
      return `${name} service is temporarily unavailable (HTTP ${status}). Try again shortly.`;
    }
    if (status === 0 || (err && err.name === 'TypeError')) {
      return `Cannot reach ${name}. Check your internet connection or local engine status.`;
    }
    return sanitizePlainError(rawMsg, `Connection test failed for ${name}. Verify your credentials and try again.`);
  }

  function normalizeSessionStatus(raw) {
    const s = String(raw || '').trim().toLowerCase();
    if (s === 'observing' || s === 'acting' || s === 'active' || s === 'running') {
      return 'running';
    }
    if (s === 'paused') return 'paused';
    if (s === 'starting') return 'starting';
    if (s === 'stopped') return 'stopped';
    if (s === 'error' || s === 'failed') return 'error';
    return 'idle';
  }

  function normalizeVoiceState(raw) {
    const s = String(raw || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
    if (s === 'ready' || s === 'armed') return 'ready';
    if (s === 'listening' || s === 'recording' || s === 'active') return 'listening';
    if (s === 'thinking' || s === 'processing' || s === 'transcribing') return 'thinking';
    if (s === 'speaking' || s === 'tts') return 'speaking';
    if (s === 'mic_denied' || s === 'microphone_denied' || s === 'permission_denied' || s === 'denied') return 'mic_denied';
    if (s === 'no_stt' || s === 'stt_unavailable' || s === 'no_provider') return 'no_stt';
    if (s === 'error' || s === 'failed') return 'error';
    return 'off';
  }

  function normalizeVoiceLevel(raw) {
    const n = Number(raw);
    if (!Number.isFinite(n) || n <= 0) return 0;
    if (n <= 1) return Math.max(0, Math.min(8, Math.round(n * 8)));
    return Math.max(0, Math.min(8, Math.round(n)));
  }

  function normalizePermState(raw) {
    if (raw === true) return 'granted';
    if (raw === false || raw === null || raw === undefined) return 'denied';
    if (typeof raw === 'object') {
      if (raw.needs_restart === true || raw.granted_needs_restart === true) return 'granted_needs_restart';
      if (typeof raw.state === 'string') return normalizePermState(raw.state);
      if (typeof raw.status === 'string') return normalizePermState(raw.status);
      if (raw.granted === true) return 'granted';
      return 'denied';
    }
    const s = String(raw).trim().toLowerCase().replace(/[\s-]+/g, '_');
    if (s === 'grantedneedsrestart' || s === 'granted_needs_restart' || s === 'needs_restart' || s === 'restart_required') {
      return 'granted_needs_restart';
    }
    if (s === 'revokedbutcached' || s === 'revoked_but_cached') {
      return 'revoked_but_cached';
    }
    if (s === 'granted' || s === 'authorized' || s === 'ok' || s === 'true') {
      return 'granted';
    }
    if (s === 'restricted') {
      return 'restricted';
    }
    if (s === 'unavailable' || s === 'unsupported') {
      return 'unavailable';
    }
    if (s === 'prompt' || s === 'portal_prompt' || s === 'prompt_on_connect' || s === 'not_determined' || s === 'notdetermined') {
      return 'prompt';
    }
    if (s === 'unknown') {
      return 'unknown';
    }
    if (s === 'checking' || s === 'pending') {
      return 'checking';
    }
    return 'denied';
  }

  function normalizePlatformName(raw) {
    const s = String(raw || '').trim().toLowerCase();
    if (!s) return '';
    if (s === 'darwin' || s === 'macos' || s === 'mac' || s.startsWith('mac')) return 'mac';
    if (s === 'win32' || s === 'windows' || s === 'win' || s.startsWith('win')) return 'win';
    if (s === 'linux' || s.startsWith('linux')) return 'linux';
    return s;
  }

  function hasWaylandFields(obj) {
    if (!obj || typeof obj !== 'object') return false;
    return (
      'wayland_tier' in obj
      || 'tier2_gnome' in obj
      || 'gnome_wayland_tier2' in obj
      || 'desktop_session' in obj
      || 'display_server' in obj
      || 'session_type' in obj
      || 'platform_tier' in obj
    );
  }

  function detectGnomeWaylandTier2(doctor) {
    if (!doctor || typeof doctor !== 'object') return false;
    const nested = doctor.doctor && typeof doctor.doctor === 'object' ? doctor.doctor : null;
    const plat = normalizePlatformName(
      doctor.os || doctor.platform || (nested && (nested.os || nested.platform)),
    );
    if (plat && plat !== 'linux') return false;
    if (doctor.gnome_wayland_tier2 === true || doctor.tier2_gnome === true) return true;
    const wtStr = String(doctor.wayland_tier || '').toLowerCase();
    if (wtStr === 'tier2_gnome' || wtStr.includes('gnome')) return true;
    if (String(doctor.platform_tier || '').toLowerCase() === 'gnome_wayland_tier2') return true;
    const ds = String(doctor.display_server || doctor.session_type || '').toLowerCase();
    const comp = String(doctor.compositor || doctor.desktop || doctor.desktop_session || '').toLowerCase();
    const tier = Number(doctor.wayland_tier || doctor.tier || 0);
    if (ds.includes('wayland') && (tier === 2 || comp.includes('gnome') || comp.includes('mutter'))) {
      return true;
    }
    return false;
  }

  function computeBypassPercentFromCounts(counts) {
    if (!counts || typeof counts !== 'object') return null;
    let total = 0;
    let gui = 0;
    for (const [k, v] of Object.entries(counts)) {
      const n = Number(v);
      if (!Number.isFinite(n) || n < 0) continue;
      total += n;
      const low = String(k).toLowerCase();
      if (low === 'desktop_gui' || low === 'native_gui' || low === 'gui') {
        gui += n;
      }
    }
    if (total <= 0) return null;
    return Math.round(((total - gui) / total) * 100);
  }

  function pickPrimaryRouteFromCounts(counts) {
    if (!counts || typeof counts !== 'object') return null;
    let bestKey = null;
    let bestVal = 0;
    for (const [k, v] of Object.entries(counts)) {
      const n = Number(v);
      if (Number.isFinite(n) && n > bestVal) {
        bestVal = n;
        bestKey = k;
      }
    }
    return bestKey;
  }

  function extractSandboxAvailability(doctor, kind) {
    const sandboxes = (doctor && (doctor.sandboxes || doctor.execution_targets)) || {};
    const entry = sandboxes[kind];
    if (entry && typeof entry === 'object') {
      return {
        available: Boolean(entry.available),
        reason: entry.reason || entry.hint || '',
      };
    }
    if (kind === 'docker' && doctor && typeof doctor.docker_available === 'boolean') {
      return {
        available: doctor.docker_available,
        reason: doctor.docker_reason || '',
      };
    }
    if (kind === 'lume' && doctor && typeof doctor.lume_available === 'boolean') {
      return {
        available: doctor.lume_available,
        reason: doctor.lume_reason || '',
      };
    }
    return { available: false, reason: '' };
  }

  function resolveFramePath(runId, step) {
    if (!step) return '';
    const payload = (step.payload && typeof step.payload === 'object') ? step.payload : {};
    const candidate = step.frame_url || step.frame_path || payload.frame_url || payload.frame_path || '';
    if (candidate) {
      if (candidate.startsWith('/computer/')) return candidate;
      try {
        const parsed = new URL(candidate, 'http://127.0.0.1');
        if (parsed.pathname.startsWith('/computer/')) return parsed.pathname + parsed.search;
      } catch {}
    }
    const frameId = payload.filename || payload.frame_file || step.filename || step.frame || step.frame_id || payload.frame_id || '';
    if (runId && frameId) {
      return `/computer/runs/${encodeURIComponent(runId)}/frames/${encodeURIComponent(frameId)}`;
    }
    return '';
  }

  function createComputerPanel(mount) {
    const state = {
      active: false,
      focused: typeof document.hasFocus === 'function' ? document.hasFocus() : true,
      mode: 'guide',
      appScope: '',
      sessionStatus: 'idle',
      sessionId: null,
      localOnly: false,
      maskedPasswords: 0,
      scrubbedSecrets: 0,
      routeTier: 'Native Tool',
      bypassPercent: 0,
      executionTarget: 'host',
      pendingExecutionTarget: null,
      sandboxStatus: {
        docker: { available: false, reason: 'Docker GUI Sandbox unavailable until detected by /computer/doctor.' },
        lume: { available: false, reason: 'macOS Lume VM unavailable until detected by /computer/doctor.' },
      },
      doctor: null,
      recommendedModel: 'qwen2.5vl:7b',
      pullController: null,
      pullReader: null,
      pulling: false,
      permissions: {
        screen_recording: 'checking',
        accessibility: 'checking',
        microphone: 'checking',
      },
      taskRunning: false,
      taskId: null,
      taskController: null,
      taskReader: null,
      liveFeed: [],
      voiceMode: 'off',
      voiceActive: false,
      voiceState: 'off',
      voiceLevel: 0,
      voiceTranscript: '',
      voicePttPressed: false,
      pttHeld: false,
      pttSeq: 0,
      voiceController: null,
      voiceReader: null,
      needsRestart: false,
      platform: '',
      signing: null,
      waylandTier2: false,
      waylandDismissed: false,
      pollTimer: null,
      runs: [],
      runsQuery: '',
      selectedRunId: null,
      selectedRunSteps: [],
      selectedStepIndex: -1,
      currentFrameUrl: null,
      frameRequestSeq: 0,
      retention: '24h',
      mcpBridgeMode: 'guide',
      mcpBridgeClientId: 'cursor',
      mcpBridgeClients: buildFallbackMcpBridgeClients('guide'),
      mcpBridgeVerify: null,
    };

    function getHost() {
      return window.PraisonAIComputerHost || {};
    }

    function getEngineFetch() {
      return window.engineFetch;
    }

    function isEngineReady() {
      const host = getHost();
      if (typeof host.isEngineReady === 'function') return host.isEngineReady();
      if (typeof host.getEngineOrigin === 'function') return Boolean(host.getEngineOrigin());
      return typeof getEngineFetch() === 'function';
    }

    function currentOs() {
      const host = getHost();
      if (typeof host.getOs === 'function') return host.getOs();
      return document.documentElement.dataset.os || 'mac';
    }

    function notifyToast(msg) {
      const host = getHost();
      if (typeof host.toast === 'function') host.toast(msg);
    }

    async function safeEngineJson(path, opts) {
      const ef = getEngineFetch();
      if (typeof ef !== 'function') {
        return { ok: false, status: 0, data: null, error: new TypeError('engineFetch unavailable') };
      }
      try {
        const res = await ef(path, opts);
        let data = null;
        try {
          data = await res.json();
        } catch {
          data = null;
        }
        return { ok: Boolean(res && res.ok), status: (res && res.status) || 0, data, error: null };
      } catch (err) {
        return { ok: false, status: 0, data: null, error: err };
      }
    }

    // ---- Build DOM (strictly createElement + textContent; zero innerHTML, zero .style.*) ----
    clearChildren(mount);
    const shell = el('div', { className: 'cp-shell' });

    // 1. Header + Status Pill + Smart Route Transparency Pill
    const header = el('header', { className: 'cp-header' });
    const titleGroup = el('div', { className: 'cp-title-group' });
    const titleRow = el('div', { className: 'cp-title-row' });
    const titleH2 = el('h2', { className: 'cp-title' }, 'Computer Use');
    const sessionStatusPill = el('span', {
      id: 'cp-session-status',
      className: 'cp-pill',
      role: 'status',
      'aria-live': 'polite',
    }, 'Idle');
    titleRow.append(titleH2, sessionStatusPill);
    const subtitle = el('p', { className: 'cp-subtitle' },
      'Local-first desktop copilot with smart routing, visual privacy shielding, and audited replays.');
    titleGroup.append(titleRow, subtitle);

    const headerPills = el('div', { className: 'cp-header-pills' });
    const routePill = el('span', {
      id: 'cp-route-pill',
      className: 'cp-pill is-route',
      role: 'status',
      'aria-live': 'polite',
    });
    const routeTierSpan = el('span', { id: 'cp-route-tier' }, 'Native Tool');
    const routeSep = el('span', { 'aria-hidden': 'true' }, '·');
    const routeBypassSpan = el('span', { id: 'cp-route-bypass' }, '0% steps bypassed slow GUI clicks');
    routePill.append(routeTierSpan, routeSep, routeBypassSpan);
    headerPills.append(routePill);
    header.append(titleGroup, headerPills);

    // 2. Session Control Bar Card
    const controlCard = el('section', { className: 'cp-card', 'aria-label': 'Session controls' });
    const controlsRow = el('div', { className: 'cp-controls-row' });

    const modeField = el('div', { className: 'cp-field cp-field-compact' });
    modeField.append(el('label', { className: 'cp-label', for: 'cp-mode' }, 'Mode'));
    const modeSelect = el('select', { id: 'cp-mode', className: 'cp-select' });
    for (const [val, label] of [
      ['guide', 'Guide — Observe & annotate'],
      ['review', 'Review — Confirm each action'],
      ['drive', 'Drive — Autonomous control'],
      ['dry-run', 'Dry Run — Plan only (no clicks)'],
    ]) {
      modeSelect.append(el('option', { value: val }, label));
    }
    modeField.append(modeSelect);

    const scopeField = el('div', { className: 'cp-field' });
    scopeField.append(el('label', { className: 'cp-label', for: 'cp-app-scope' }, 'App Scope'));
    const appScopeInput = el('input', {
      id: 'cp-app-scope',
      className: 'cp-input',
      type: 'text',
      placeholder: 'e.g. Safari, VS Code (blank = active app)',
    });
    scopeField.append(appScopeInput);

    const sessionBtns = el('div', { className: 'cp-btn-row' });
    const startBtn = el('button', { id: 'cp-btn-start', className: 'cp-btn', type: 'button' }, 'Start');
    const pauseBtn = el('button', {
      id: 'cp-btn-pause',
      className: 'cp-btn cp-btn-secondary',
      type: 'button',
      disabled: true,
    }, 'Pause');
    const stopBtn = el('button', {
      id: 'cp-btn-stop',
      className: 'cp-btn cp-btn-danger',
      type: 'button',
      disabled: true,
    }, 'Stop');
    sessionBtns.append(startBtn, pauseBtn, stopBtn);

    controlsRow.append(modeField, scopeField, sessionBtns);

    const modeHint = el('p', {
      id: 'cp-mode-hint',
      className: 'cp-mode-hint',
      role: 'note',
      'data-mode': state.mode,
    }, MODE_HINTS[state.mode]);

    // 2b. Live Task / Goal Runner Bar
    const taskRow = el('div', { className: 'cp-task-row' });
    const taskInput = el('input', {
      id: 'cp-task-input',
      className: 'cp-input cp-task-input',
      type: 'text',
      'aria-label': 'Task or question for Computer Use',
      placeholder: 'Tell PraisonAI what to do or ask about your screen…',
    });
    const taskRunBtn = el('button', {
      id: 'cp-task-run-btn',
      className: 'cp-btn cp-btn-sm',
      type: 'button',
    }, 'Run');
    const taskCancelBtn = el('button', {
      id: 'cp-task-cancel-btn',
      className: 'cp-btn cp-btn-secondary cp-btn-sm is-hidden',
      type: 'button',
    }, 'Cancel');
    taskRow.append(taskInput, taskRunBtn, taskCancelBtn);

    // 2c. Live Voice / Microphone Controls
    const voiceBar = el('div', { className: 'cp-voice-bar', 'aria-label': 'Voice controls' });
    const voiceControlsRow = el('div', { className: 'cp-voice-controls' });
    const voiceModeSelect = el('select', {
      id: 'cp-voice-mode',
      className: 'cp-select cp-voice-select',
      'aria-label': 'Voice mode',
    });
    for (const [val, label] of [
      ['off', 'Voice: Off'],
      ['hands-free', 'Voice: Hands-Free'],
      ['ptt', 'Voice: Push-to-Talk'],
    ]) {
      voiceModeSelect.append(el('option', { value: val }, label));
    }
    voiceModeSelect.value = state.voiceMode;

    const voiceToggleBtn = el('button', {
      id: 'cp-voice-toggle-btn',
      className: 'cp-btn cp-btn-secondary cp-btn-sm',
      type: 'button',
      disabled: true,
    }, 'Start Listening');

    const voiceStatusPill = el('span', {
      id: 'cp-voice-status',
      className: 'cp-pill',
      role: 'status',
      'aria-live': 'polite',
    }, VOICE_STATUS_LABELS.off);

    const voiceMeter = el('div', {
      id: 'cp-voice-meter',
      className: 'cp-voice-meter level-0',
      role: 'meter',
      'aria-label': 'Microphone input level',
      'aria-valuemin': '0',
      'aria-valuemax': '8',
      'aria-valuenow': '0',
    });
    for (let i = 1; i <= 8; i += 1) {
      voiceMeter.append(el('span', { className: `cp-meter-bar cp-meter-bar-${i}`, 'aria-hidden': 'true' }));
    }
    voiceControlsRow.append(voiceModeSelect, voiceToggleBtn, voiceStatusPill, voiceMeter);

    const voiceTranscriptEl = el('div', {
      id: 'cp-voice-transcript',
      className: 'cp-voice-transcript is-hidden',
      role: 'status',
      'aria-live': 'polite',
    }, '');
    voiceBar.append(voiceControlsRow, voiceTranscriptEl);

    // 2d. Compact Live Step / Transcript Feed
    const liveFeedWrap = el('div', { id: 'cp-live-feed-wrap', className: 'cp-live-feed-wrap' });
    const liveFeedHead = el('div', { className: 'cp-live-feed-head' });
    liveFeedHead.append(el('span', { className: 'cp-label' }, 'Live Activity'));
    const liveFeedClearBtn = el('button', {
      id: 'cp-live-feed-clear',
      className: 'cp-btn cp-btn-secondary cp-btn-sm',
      type: 'button',
    }, 'Clear');
    liveFeedHead.append(liveFeedClearBtn);
    const liveFeedList = el('ol', {
      id: 'cp-live-feed',
      className: 'cp-live-feed',
      role: 'log',
      'aria-live': 'polite',
      'aria-label': 'Live task and voice feed',
    });
    liveFeedWrap.append(liveFeedHead, liveFeedList);

    const sessionFeedback = el('div', {
      id: 'cp-session-feedback',
      className: 'cp-feedback',
      role: 'status',
      'aria-live': 'polite',
    }, '');
    controlCard.append(controlsRow, modeHint, taskRow, voiceBar, liveFeedWrap, sessionFeedback);

    // 3. Cross-OS "Work with Apps" Read-Only Context Strip (Quick Win #3)
    const workAppsCard = el('section', { className: 'cp-card', 'aria-label': 'Work with Apps read-only context' });
    const workAppsRow = el('div', { className: 'cp-work-apps-row' });
    const workAppsText = el('div', { className: 'cp-title-group' });
    workAppsText.append(
      el('h3', { className: 'cp-card-title' }, 'Work with Apps (Read-Only)'),
      el('p', { className: 'cp-card-hint' },
        'Capture privacy-redacted context from your active window into the Chat composer without moving the mouse.'),
    );
    const workAppsBtn = el('button', {
      id: 'cp-work-with-apps-btn',
      className: 'cp-btn cp-btn-secondary',
      type: 'button',
    }, 'Attach Active App Context (Read-Only)');
    workAppsRow.append(workAppsText, workAppsBtn);
    const workAppsStatus = el('div', {
      id: 'cp-work-with-apps-status',
      className: 'cp-feedback',
      role: 'status',
      'aria-live': 'polite',
    }, '');
    workAppsCard.append(workAppsRow, workAppsStatus);

    // 3b. 1-Click MCP Bridge Card (Quick Win #1)
    const mcpBridgeCard = el('section', {
      id: 'cp-mcp-bridge-card',
      className: 'cp-card',
      'aria-label': '1-Click MCP Bridge',
    });
    const mcpBridgeHead = el('div', { className: 'cp-card-head' });
    mcpBridgeHead.append(
      el('h3', { className: 'cp-card-title' },
        '1-Click MCP Bridge (Cursor · Claude Code · Windsurf · Zed · Codex)'),
    );
    const mcpBridgeStatusPill = el('span', {
      id: 'cp-mcp-bridge-status',
      className: 'cp-pill',
      role: 'status',
      'aria-live': 'polite',
    }, 'Not Verified');
    mcpBridgeHead.append(mcpBridgeStatusPill);

    const mcpBridgeHint = el('p', { className: 'cp-card-hint' },
      'Expose PraisonAI Desktop computer tools to your editor over local stdio MCP. Zero tokens or API keys are ever exported.');

    const mcpBridgeControls = el('div', { className: 'cp-controls-row' });
    const mcpBridgeModeField = el('div', { className: 'cp-field cp-field-compact' });
    mcpBridgeModeField.append(
      el('label', { className: 'cp-label', for: 'cp-mcp-bridge-mode' }, 'Default Mode'),
    );
    const mcpBridgeModeSelect = el('select', {
      id: 'cp-mcp-bridge-mode',
      className: 'cp-select',
    });
    for (const [val, label] of [
      ['guide', 'Guide — watch & highlight only'],
      ['assist', 'Assist — ConfirmPill required'],
    ]) {
      mcpBridgeModeSelect.append(el('option', { value: val }, label));
    }
    mcpBridgeModeSelect.value = state.mcpBridgeMode;
    mcpBridgeModeField.append(mcpBridgeModeSelect);

    const mcpBridgeActions = el('div', { className: 'cp-btn-row' });
    const mcpCopyBtn = el('button', {
      id: 'cp-mcp-copy-btn',
      className: 'cp-btn cp-btn-sm',
      type: 'button',
    }, 'Copy MCP Config');
    const mcpVerifyBtn = el('button', {
      id: 'cp-mcp-verify-btn',
      className: 'cp-btn cp-btn-secondary cp-btn-sm',
      type: 'button',
    }, 'Verify Bridge');
    mcpBridgeActions.append(mcpCopyBtn, mcpVerifyBtn);
    mcpBridgeControls.append(mcpBridgeModeField, mcpBridgeActions);

    const mcpClientChips = el('div', {
      id: 'cp-mcp-client-chips',
      className: 'cp-chip-picker',
      role: 'tablist',
      'aria-label': 'Target MCP client',
    });

    const mcpMetaRow = el('div', { className: 'cp-mcp-meta' });
    const mcpConfigPath = el('span', { id: 'cp-mcp-config-path', className: 'cp-mcp-meta-item' }, '');
    const mcpToolsCount = el('span', { id: 'cp-mcp-tools-count', className: 'cp-mcp-meta-item' }, '');
    mcpMetaRow.append(mcpConfigPath, mcpToolsCount);

    const mcpSnippetPre = el('pre', {
      id: 'cp-mcp-snippet-pre',
      className: 'cp-code-pre',
    });
    const mcpSnippetCode = el('code', { id: 'cp-mcp-snippet-code' }, '');
    mcpSnippetPre.append(mcpSnippetCode);

    const mcpBridgeFeedback = el('div', {
      id: 'cp-mcp-bridge-feedback',
      className: 'cp-feedback',
      role: 'status',
      'aria-live': 'polite',
    }, '');

    mcpBridgeCard.append(
      mcpBridgeHead,
      mcpBridgeHint,
      mcpBridgeControls,
      mcpClientChips,
      mcpMetaRow,
      mcpSnippetPre,
      mcpBridgeFeedback,
    );

    // 4. Two-column grid: Local-Only Privacy Lock + Ollama Auto-Pilot (Quick Win #2)
    const privacyOllamaGrid = el('div', { className: 'cp-grid-2' });

    // 4a. Local-Only Privacy Lock Card
    const privacyCard = el('section', { className: 'cp-card', 'aria-label': 'Local-Only Privacy Lock' });
    const privacyHead = el('div', { className: 'cp-card-head' });
    privacyHead.append(el('h3', { className: 'cp-card-title' }, 'Privacy Shield'));
    const localBadge = el('span', {
      id: 'cp-local-only-badge',
      className: 'cp-pill is-cloud-enabled',
      role: 'status',
      'aria-live': 'polite',
    }, 'Cloud + Local · BYOK Enabled');
    privacyHead.append(localBadge);

    const switchRow = el('div', { className: 'cp-switch-row' });
    const localToggle = el('button', {
      id: 'cp-local-only-toggle',
      className: 'cp-switch',
      type: 'button',
      role: 'switch',
      'aria-checked': 'false',
      'aria-label': 'Local-Only Privacy Lock',
    });
    const switchTrack = el('span', { className: 'cp-switch-track', 'aria-hidden': 'true' });
    switchTrack.append(el('span', { className: 'cp-switch-thumb' }));
    const switchLabel = el('span', null, 'Local-Only Privacy Lock');
    localToggle.append(switchTrack, switchLabel);
    switchRow.append(localToggle);

    const privacyHint = el('p', { className: 'cp-card-hint' },
      'Blocks all cloud VLM calls and scrubs password fields, tokens, and API keys before any model sees them.');
    const redactionCounter = el('div', {
      id: 'cp-redaction-counter',
      className: 'cp-redaction-counter',
      role: 'status',
      'aria-live': 'polite',
    }, 'Masked 0 password fields · Scrubbed 0 secrets');
    privacyCard.append(privacyHead, switchRow, privacyHint, redactionCounter);

    // 4b. Hardware-Aware Ollama Readiness & BYOK Card
    const ollamaCard = el('section', { className: 'cp-card', 'aria-label': 'Local VLM and provider readiness' });
    const ollamaHead = el('div', { className: 'cp-card-head' });
    ollamaHead.append(el('h3', { className: 'cp-card-title' }, 'Ollama Auto-Pilot'));
    const ollamaStatusBadge = el('span', {
      id: 'cp-ollama-status',
      className: 'cp-pill',
      role: 'status',
      'aria-live': 'polite',
    }, 'Checking…');
    ollamaHead.append(ollamaStatusBadge);

    const hwMetrics = el('div', { className: 'cp-hw-metrics' });
    const ramMetric = el('span', { className: 'cp-hw-metric' });
    ramMetric.append('RAM: ', el('strong', { id: 'cp-hw-ram' }, 'Detecting…'));
    const vlmMetric = el('span', { className: 'cp-hw-metric' });
    vlmMetric.append('Recommended VLM: ', el('strong', { id: 'cp-hw-vlm' }, state.recommendedModel));
    hwMetrics.append(ramMetric, vlmMetric);

    const ollamaActions = el('div', { className: 'cp-btn-row' });
    const pullBtn = el('button', {
      id: 'cp-ollama-pull-btn',
      className: 'cp-btn cp-btn-sm',
      type: 'button',
    }, 'Download Model');
    const pullCancelBtn = el('button', {
      id: 'cp-ollama-cancel-btn',
      className: 'cp-btn cp-btn-secondary cp-btn-sm is-hidden',
      type: 'button',
    }, 'Cancel');
    const refreshDoctorBtn = el('button', {
      id: 'cp-doctor-refresh-btn',
      className: 'cp-btn cp-btn-secondary cp-btn-sm',
      type: 'button',
      'aria-label': 'Refresh hardware and readiness check',
    }, 'Refresh');
    ollamaActions.append(pullBtn, pullCancelBtn, refreshDoctorBtn);

    const progressWrap = el('div', { id: 'cp-ollama-progress-wrap', className: 'cp-progress-wrap is-hidden' });
    const pullProgress = el('progress', {
      id: 'cp-ollama-progress',
      className: 'cp-progress',
      max: '100',
      value: '0',
      'aria-label': 'Model download progress',
    });
    const pullStatus = el('div', {
      id: 'cp-ollama-pull-status',
      className: 'cp-feedback',
      role: 'status',
      'aria-live': 'polite',
    }, '');
    progressWrap.append(pullProgress, pullStatus);

    // Collapsible BYOK Provider Tester
    const byokDetails = el('details', { id: 'cp-byok-details', className: 'cp-details' });
    byokDetails.append(el('summary', null, 'Cloud BYOK Provider Connection Test (Optional)'));
    const byokRow = el('div', { className: 'cp-controls-row' });

    const byokProviderField = el('div', { className: 'cp-field cp-field-compact' });
    byokProviderField.append(el('label', { className: 'cp-label', for: 'cp-byok-provider' }, 'Provider'));
    const byokProvider = el('select', { id: 'cp-byok-provider', className: 'cp-select' });
    for (const [k, label] of Object.entries(PROVIDER_LABELS)) {
      byokProvider.append(el('option', { value: k }, label));
    }
    byokProviderField.append(byokProvider);

    const byokKeyField = el('div', { className: 'cp-field' });
    byokKeyField.append(el('label', { className: 'cp-label', for: 'cp-byok-key' }, 'API Key'));
    const byokKey = el('input', {
      id: 'cp-byok-key',
      className: 'cp-input',
      type: 'password',
      autocomplete: 'off',
      placeholder: 'Paste key to test (not logged)',
    });
    byokKeyField.append(byokKey);

    const byokTestBtn = el('button', {
      id: 'cp-byok-test-btn',
      className: 'cp-btn cp-btn-secondary cp-btn-sm',
      type: 'button',
    }, 'Test Connection');
    byokRow.append(byokProviderField, byokKeyField, byokTestBtn);

    const byokFeedback = el('div', {
      id: 'cp-byok-feedback',
      className: 'cp-feedback',
      role: 'status',
      'aria-live': 'polite',
    }, '');
    byokDetails.append(byokRow, byokFeedback);

    ollamaCard.append(ollamaHead, hwMetrics, ollamaActions, progressWrap, byokDetails);
    privacyOllamaGrid.append(privacyCard, ollamaCard);

    // 5. Progressive Permissions Onboarding Wizard
    const permsCard = el('section', {
      id: 'cp-permissions-wizard',
      className: 'cp-card',
      'aria-label': 'Permissions onboarding wizard',
    });
    const permsHead = el('div', { className: 'cp-card-head' });
    permsHead.append(el('h3', { className: 'cp-card-title' }, 'OS Permissions'));
    const permsReqPill = el('span', { id: 'cp-perms-req-pill', className: 'cp-pill' },
      '1 permission required for Guide');
    permsHead.append(permsReqPill);

    // macOS GrantedNeedsRestart / RevokedButCached 1-click Relaunch banner
    const relaunchBanner = el('div', {
      id: 'cp-relaunch-banner',
      className: 'cp-banner is-warn is-hidden',
      hidden: true,
      role: 'alert',
    });
    const relaunchText = el('span', { id: 'cp-relaunch-text' },
      'macOS granted the permission, but requires a relaunch before it takes effect.');
    const relaunchActions = el('div', { className: 'cp-btn-row' });
    const relaunchBtn = el('button', {
      id: 'cp-relaunch-btn',
      className: 'cp-btn cp-btn-sm',
      type: 'button',
    }, 'Relaunch to Apply');
    const relaunchResetBtn = el('button', {
      id: 'cp-relaunch-reset-btn',
      className: 'cp-btn cp-btn-secondary cp-btn-sm is-hidden',
      hidden: true,
      type: 'button',
      'data-reset-perm': 'all',
    }, 'Reset & Re-grant');
    relaunchActions.append(relaunchBtn, relaunchResetBtn);
    relaunchBanner.append(relaunchText, relaunchActions);

    // Self-healing macOS TCC recovery banner (ad-hoc / stale CDHash / duplicate bundles)
    const tccRecoveryBanner = el('div', {
      id: 'cp-tcc-recovery-banner',
      className: 'cp-banner is-info is-hidden',
      hidden: true,
      role: 'region',
      'aria-label': 'macOS permission recovery',
    });
    const tccRecoveryBody = el('div', { className: 'cp-title-group' });
    const tccRecoveryText = el('span', { id: 'cp-tcc-recovery-text' },
      'Already enabled in System Settings? Rebuilt apps can have a stale macOS signature. Reset clears the stale entry and prompts macOS to re-register this build.');
    const tccRecoveryDetail = el('span', {
      id: 'cp-tcc-recovery-detail',
      className: 'cp-card-hint is-hidden',
      hidden: true,
    }, '');
    tccRecoveryBody.append(tccRecoveryText, tccRecoveryDetail);
    const tccResetBtn = el('button', {
      id: 'cp-tcc-reset-btn',
      className: 'cp-btn cp-btn-sm',
      type: 'button',
      'data-reset-perm': 'all',
    }, 'Reset & Re-grant');
    tccRecoveryBanner.append(tccRecoveryBody, tccResetBtn);

    // GNOME Wayland Tier-2 honest dismissible info pill
    const waylandPill = el('div', {
      id: 'cp-wayland-pill',
      className: 'cp-banner is-info is-hidden',
      hidden: true,
      role: 'note',
    });
    const waylandText = el('span', { id: 'cp-wayland-text' },
      'GNOME Wayland (Tier 2): Screen capture uses XDG Desktop Portal. Guide mode works out of the box; direct clicks may require portal confirmation or Docker GUI Sandbox.');
    const waylandDismissBtn = el('button', {
      id: 'cp-wayland-dismiss',
      className: 'cp-btn cp-btn-secondary cp-btn-sm',
      type: 'button',
      'aria-label': 'Dismiss Wayland notice',
    }, 'Dismiss');
    waylandPill.append(waylandText, waylandDismissBtn);

    const permStepsList = el('ul', { id: 'cp-perm-steps', className: 'cp-perm-list' });
    const permFeedback = el('div', {
      id: 'cp-perm-feedback',
      className: 'cp-feedback',
      role: 'status',
      'aria-live': 'polite',
    }, '');
    permsCard.append(permsHead, relaunchBanner, tccRecoveryBanner, waylandPill, permStepsList, permFeedback);

    // 6. Opt-In Execution Target Selector (Quick Win #5)
    const targetCard = el('section', { className: 'cp-card', 'aria-label': 'Execution target' });
    const targetFieldset = el('fieldset', { id: 'cp-target-group', className: 'cp-fieldset' });
    targetFieldset.append(el('legend', { className: 'cp-legend' }, 'Execution Target'));
    const targetGrid = el('div', { className: 'cp-target-grid' });

    const targetControls = {};
    for (const opt of [
      {
        id: 'host',
        name: 'Host Desktop (0 MB)',
        desc: 'Runs directly on your desktop with zero container overhead.',
        defaultChecked: true,
      },
      {
        id: 'docker',
        name: 'Docker GUI Sandbox',
        desc: 'Isolated Linux desktop container for safe experimentation.',
        defaultChecked: false,
      },
      {
        id: 'lume',
        name: 'macOS Lume VM',
        desc: 'Isolated Apple Silicon macOS VM via Lume.',
        defaultChecked: false,
      },
    ]) {
      const labelEl = el('label', {
        id: `cp-target-card-${opt.id}`,
        className: 'cp-target-option' + (opt.defaultChecked ? ' is-selected' : ''),
      });
      const radio = el('input', {
        id: `cp-target-${opt.id}`,
        type: 'radio',
        name: 'cp-execution-target',
        value: opt.id,
        checked: opt.defaultChecked,
      });
      const meta = el('span', { className: 'cp-target-meta' });
      const nameEl = el('span', { className: 'cp-target-name' }, opt.name);
      const descEl = el('span', { id: `cp-target-desc-${opt.id}`, className: 'cp-target-desc' }, opt.desc);
      meta.append(nameEl, descEl);
      labelEl.append(radio, meta);
      targetGrid.append(labelEl);
      targetControls[opt.id] = { labelEl, radio, descEl, defaultDesc: opt.desc };
    }
    targetFieldset.append(targetGrid);
    targetCard.append(targetFieldset);

    // 7. Privacy-Visible Replay Viewer & Storage Controls
    const replayCard = el('section', { className: 'cp-card', 'aria-label': 'Replay viewer and storage controls' });
    const replayHead = el('div', { className: 'cp-card-head' });
    replayHead.append(
      el('h3', { className: 'cp-card-title' }, 'Privacy-Visible Replays & Storage'),
      el('span', { id: 'cp-replay-count', className: 'cp-pill' }, '0 runs'),
    );

    const storageBar = el('div', { className: 'cp-storage-bar' });
    const retentionField = el('div', { className: 'cp-field cp-field-compact' });
    retentionField.append(el('label', { className: 'cp-label', for: 'cp-retention-select' }, 'Recording Retention'));
    const retentionSelect = el('select', { id: 'cp-retention-select', className: 'cp-select' });
    for (const [val, label] of [
      ['off', 'Off — Do not store recordings'],
      ['24h', '24 hours'],
      ['7d', '7 days'],
    ]) {
      retentionSelect.append(el('option', { value: val }, label));
    }
    retentionSelect.value = state.retention;
    retentionField.append(retentionSelect);

    const storageBtns = el('div', { className: 'cp-btn-row' });
    const exportDiagBtn = el('button', {
      id: 'cp-export-diag-btn',
      className: 'cp-btn cp-btn-secondary cp-btn-sm',
      type: 'button',
    }, 'Export Diagnostic Bundle');
    const deleteRunsBtn = el('button', {
      id: 'cp-delete-runs-btn',
      className: 'cp-btn cp-btn-danger cp-btn-sm',
      type: 'button',
    }, 'Delete All Recordings');
    storageBtns.append(exportDiagBtn, deleteRunsBtn);
    storageBar.append(retentionField, storageBtns);

    const storageFeedback = el('div', {
      id: 'cp-storage-feedback',
      className: 'cp-feedback',
      role: 'status',
      'aria-live': 'polite',
    }, '');

    const replayLayout = el('div', { className: 'cp-replay-layout' });
    const runsPane = el('div', { className: 'cp-runs-pane' });
    const runsToolbar = el('div', { className: 'cp-btn-row' });
    const runsSearch = el('input', {
      id: 'cp-runs-search',
      className: 'cp-input',
      type: 'search',
      'aria-label': 'Search recorded runs',
      placeholder: 'Search runs by goal, app, or ID…',
    });
    const runsRefreshBtn = el('button', {
      id: 'cp-runs-refresh',
      className: 'cp-btn cp-btn-secondary cp-btn-sm',
      type: 'button',
      'aria-label': 'Refresh recorded runs',
    }, 'Refresh');
    runsToolbar.append(runsSearch, runsRefreshBtn);
    const runsList = el('div', { id: 'cp-runs-list', className: 'cp-runs-list', role: 'list' });
    runsPane.append(runsToolbar, runsList);

    const replayDetail = el('div', { className: 'cp-replay-detail' });
    const replayDetailHead = el('div', { className: 'cp-card-head' });
    const replayTitle = el('span', { id: 'cp-replay-title', className: 'cp-card-title' }, 'Select a run to inspect');
    const replayCloseBtn = el('button', {
      id: 'cp-replay-close',
      className: 'cp-btn cp-btn-secondary cp-btn-sm is-hidden',
      type: 'button',
    }, 'Close Replay');
    replayDetailHead.append(replayTitle, replayCloseBtn);

    const frameStage = el('div', { id: 'cp-frame-stage', className: 'cp-frame-stage' });
    const frameImg = el('img', {
      id: 'cp-frame-img',
      className: 'cp-frame-img is-hidden',
      alt: 'Authenticated step screenshot frame',
    });
    const framePlaceholder = el('div', { id: 'cp-frame-placeholder', className: 'cp-frame-placeholder' },
      'Frames load strictly over authenticated requests with automatic privacy masking.');
    frameStage.append(frameImg, framePlaceholder);

    const timelineList = el('ol', {
      id: 'cp-replay-steps',
      className: 'cp-timeline-list',
      'aria-label': 'Replay step timeline',
    });
    replayDetail.append(replayDetailHead, frameStage, timelineList);

    replayLayout.append(runsPane, replayDetail);
    replayCard.append(replayHead, storageBar, storageFeedback, replayLayout);

    shell.append(
      header,
      controlCard,
      workAppsCard,
      mcpBridgeCard,
      privacyOllamaGrid,
      permsCard,
      targetCard,
      replayCard,
    );
    mount.append(shell);

    // ---- Render helpers ----
    function revokeCurrentFrameUrl() {
      if (state.currentFrameUrl) {
        try {
          if (typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
            URL.revokeObjectURL(state.currentFrameUrl);
          }
        } catch {}
        state.currentFrameUrl = null;
      }
      frameImg.removeAttribute('src');
      frameImg.classList.add('is-hidden');
      framePlaceholder.classList.remove('is-hidden');
    }

    function getSelectedMcpBridgeClient() {
      const list = Array.isArray(state.mcpBridgeClients) ? state.mcpBridgeClients : [];
      return list.find((c) => c.id === state.mcpBridgeClientId) || list[0] || null;
    }

    function renderMcpBridge() {
      const list = Array.isArray(state.mcpBridgeClients) ? state.mcpBridgeClients : [];
      if (list.length > 0 && !list.some((c) => c.id === state.mcpBridgeClientId)) {
        state.mcpBridgeClientId = list[0].id;
      }
      mcpBridgeModeSelect.value = state.mcpBridgeMode;

      const existingChips = [...mcpClientChips.querySelectorAll('.cp-client-chip')];
      const sameIds = existingChips.length === list.length
        && existingChips.every((btn, i) => btn.getAttribute('data-mcp-client') === list[i].id);

      if (sameIds) {
        for (let i = 0; i < list.length; i += 1) {
          const client = list[i];
          const selected = client.id === state.mcpBridgeClientId;
          const chipLabel = MCP_BRIDGE_CHIP_LABELS[client.id] || client.name || client.id;
          existingChips[i].setAttribute('aria-selected', String(selected));
          existingChips[i].classList.toggle('is-selected', selected);
          existingChips[i].textContent = chipLabel;
        }
      } else {
        clearChildren(mcpClientChips);
        for (const client of list) {
          const selected = client.id === state.mcpBridgeClientId;
          const chipLabel = MCP_BRIDGE_CHIP_LABELS[client.id] || client.name || client.id;
          const chipBtn = el('button', {
            type: 'button',
            role: 'tab',
            'aria-selected': String(selected),
            'data-mcp-client': client.id,
            className: 'cp-client-chip' + (selected ? ' is-selected' : ''),
          }, chipLabel);
          chipBtn.addEventListener('click', () => {
            state.mcpBridgeClientId = client.id;
            renderMcpBridge();
          });
          mcpClientChips.append(chipBtn);
        }
      }

      const activeClient = getSelectedMcpBridgeClient();
      if (activeClient) {
        mcpConfigPath.textContent = activeClient.config_path_hint
          ? `Config: ${activeClient.config_path_hint}`
          : 'Config: local stdio MCP';
        const toolsCnt = Array.isArray(activeClient.tools)
          ? activeClient.tools.length
          : MCP_BRIDGE_TOOLS_FALLBACK.length;
        mcpToolsCount.textContent = `${toolsCnt} computer tools · ${activeClient.default_mode || state.mcpBridgeMode} mode`;
        mcpSnippetCode.textContent = String(activeClient.snippet_json || '');
      } else {
        mcpConfigPath.textContent = '';
        mcpToolsCount.textContent = '';
        mcpSnippetCode.textContent = '';
      }
    }

    async function refreshMcpBridge() {
      if (!isEngineReady()) return;
      const safeMode = state.mcpBridgeMode === 'assist' ? 'assist' : 'guide';
      const res = await safeEngineJson(`/computer/mcp-bridge?mode=${encodeURIComponent(safeMode)}`);
      if (res.ok && res.data && Array.isArray(res.data.clients) && res.data.clients.length > 0) {
        state.mcpBridgeClients = res.data.clients;
        renderMcpBridge();
      }
    }

    async function handleCopyMcpConfig() {
      mcpBridgeFeedback.classList.remove('is-error', 'is-ok');
      const client = getSelectedMcpBridgeClient();
      const snippet = client ? String(client.snippet_json || '') : '';
      if (!snippet) {
        mcpBridgeFeedback.textContent = 'No MCP bridge snippet available to copy.';
        mcpBridgeFeedback.classList.add('is-error');
        return;
      }
      const label = (client && (MCP_BRIDGE_CHIP_LABELS[client.id] || client.name)) || 'MCP';
      try {
        if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
          throw new Error('Clipboard API unavailable');
        }
        await navigator.clipboard.writeText(snippet);
        mcpBridgeFeedback.textContent = `Copied ${label} MCP config (${state.mcpBridgeMode} mode) to clipboard.`;
        mcpBridgeFeedback.classList.add('is-ok');
        notifyToast(`Copied ${label} MCP config`);
      } catch {
        mcpBridgeFeedback.textContent = 'Could not copy automatically. Select and copy the snippet above.';
        mcpBridgeFeedback.classList.add('is-error');
      }
    }

    async function handleVerifyMcpBridge() {
      mcpVerifyBtn.disabled = true;
      mcpBridgeFeedback.classList.remove('is-error', 'is-ok');
      mcpBridgeStatusPill.classList.remove('is-ok', 'is-warn', 'is-error');
      mcpBridgeStatusPill.textContent = 'Verifying…';
      mcpBridgeFeedback.textContent = 'Checking local MCP computer bridge readiness…';
      const res = await safeEngineJson('/computer/mcp-bridge/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      mcpVerifyBtn.disabled = false;
      if (!res.ok || !res.data) {
        state.mcpBridgeVerify = null;
        mcpBridgeStatusPill.textContent = 'Bridge Unreachable';
        mcpBridgeStatusPill.classList.add('is-warn');
        mcpBridgeFeedback.textContent = sanitizePlainError(
          res.data && (res.data.error || res.data.message),
          'Could not verify MCP bridge. Ensure Desktop engine is running.',
        );
        mcpBridgeFeedback.classList.add('is-error');
        return;
      }
      const d = res.data;
      state.mcpBridgeVerify = d;
      const toolsCount = Number(d.tools_count || 0);
      const socketReady = Boolean(d.bridge_socket_configured);
      if (d.ok === true && socketReady) {
        mcpBridgeStatusPill.textContent = `Bridge Ready · ${toolsCount} Tools`;
        mcpBridgeStatusPill.classList.add('is-ok');
        mcpBridgeFeedback.textContent = sanitizePlainError(
          d.message,
          `MCP bridge verified (${toolsCount} computer tools ready).`,
        );
        mcpBridgeFeedback.classList.add('is-ok');
      } else if (d.ok === true) {
        mcpBridgeStatusPill.textContent = `${toolsCount} Tools · Socket Pending`;
        mcpBridgeStatusPill.classList.add('is-warn');
        mcpBridgeFeedback.textContent = sanitizePlainError(
          d.message,
          `${toolsCount} computer tools importable; bridge socket pending.`,
        );
        mcpBridgeFeedback.classList.add('is-ok');
      } else {
        mcpBridgeStatusPill.textContent = 'Setup Needed';
        mcpBridgeStatusPill.classList.add('is-warn');
        mcpBridgeFeedback.textContent = sanitizePlainError(
          d.message,
          'Install praisonai-mcp to enable computer-use MCP tools.',
        );
        mcpBridgeFeedback.classList.add('is-error');
      }
    }

    function renderModeHint() {
      modeHint.textContent = MODE_HINTS[state.mode] || MODE_HINTS.guide;
      modeHint.setAttribute('data-mode', state.mode);
    }

    function renderTaskControls() {
      taskRunBtn.disabled = state.taskRunning;
      taskCancelBtn.classList.toggle('is-hidden', !state.taskRunning);
    }

    function renderLiveFeed() {
      clearChildren(liveFeedList);
      if (state.liveFeed.length === 0) {
        liveFeedList.append(
          el('li', { className: 'cp-empty' }, 'No live steps yet. Enter a goal or enable voice to begin.'),
        );
        return;
      }
      for (const item of state.liveFeed) {
        const li = el('li', {
          className: 'cp-feed-item' + (item.kind ? ` is-${item.kind}` : ''),
          'data-feed-kind': item.kind || 'step',
        });
        li.append(el('span', { className: 'cp-feed-icon', 'aria-hidden': 'true' }, item.icon || '▸'));
        const body = el('div', { className: 'cp-feed-body' });
        body.append(el('span', { className: 'cp-feed-label' }, item.label || 'Step'));
        if (item.detail) {
          body.append(el('span', { className: 'cp-feed-detail' }, item.detail));
        }
        li.append(body);
        if (item.status) {
          li.append(el('span', { className: 'cp-feed-status' }, item.status));
        }
        liveFeedList.append(li);
      }
      if (typeof liveFeedList.scrollTop === 'number' && typeof liveFeedList.scrollHeight === 'number') {
        liveFeedList.scrollTop = liveFeedList.scrollHeight;
      }
    }

    function appendFeedItem(entry) {
      if (!entry || typeof entry !== 'object') return;
      const icons = {
        step: '▸',
        annotation: '✦',
        action: '⚡',
        confirm: '⚠',
        transcript: '🎙',
        voice: '🎙',
        done: '✓',
        error: '!',
      };
      const kind = String(entry.kind || 'step').toLowerCase();
      state.liveFeed.push({
        kind,
        icon: entry.icon || icons[kind] || '▸',
        label: String(entry.label || kind).slice(0, 80),
        detail: entry.detail ? String(entry.detail).slice(0, 240) : '',
        status: entry.status ? String(entry.status).slice(0, 32) : '',
      });
      if (state.liveFeed.length > 100) {
        state.liveFeed.splice(0, state.liveFeed.length - 100);
      }
      renderLiveFeed();
    }

    function clearLiveFeed() {
      state.liveFeed = [];
      renderLiveFeed();
    }

    function setVoiceLevel(rawLevel) {
      const level = normalizeVoiceLevel(rawLevel);
      state.voiceLevel = level;
      for (let i = 0; i <= 8; i += 1) {
        voiceMeter.classList.toggle(`level-${i}`, i === level);
      }
      voiceMeter.setAttribute('aria-valuenow', String(level));
    }

    function renderVoiceControls() {
      voiceModeSelect.value = state.voiceMode;
      const st = state.voiceState;
      const isPttReady = st === 'ready' || (state.voiceMode === 'ptt' && state.voiceActive && st === 'off');
      voiceStatusPill.textContent = isPttReady
        ? VOICE_STATUS_LABELS.ready
        : (VOICE_STATUS_LABELS[st] || VOICE_STATUS_LABELS.off);
      voiceStatusPill.classList.remove('is-running', 'is-ok', 'is-paused', 'is-warn', 'is-error', 'is-listening', 'is-thinking', 'is-speaking', 'is-ready');
      if (isPttReady) voiceStatusPill.classList.add('is-ok', 'is-ready');
      else if (st === 'listening') voiceStatusPill.classList.add('is-running', 'is-listening');
      else if (st === 'thinking') voiceStatusPill.classList.add('is-warn', 'is-thinking');
      else if (st === 'speaking') voiceStatusPill.classList.add('is-ok', 'is-speaking');
      else if (st === 'mic_denied' || st === 'error') voiceStatusPill.classList.add('is-error');
      else if (st === 'no_stt') voiceStatusPill.classList.add('is-warn');

      if (state.voiceMode === 'off') {
        voiceToggleBtn.disabled = true;
        voiceToggleBtn.textContent = 'Start Listening';
        voiceToggleBtn.classList.remove('is-active');
      } else if (state.voiceMode === 'ptt') {
        voiceToggleBtn.disabled = false;
        voiceToggleBtn.textContent = state.voicePttPressed ? 'Release to Send' : 'Hold to Talk';
        voiceToggleBtn.classList.toggle('is-active', state.voicePttPressed);
      } else {
        voiceToggleBtn.disabled = false;
        voiceToggleBtn.textContent = state.voiceActive ? 'Stop Listening' : 'Start Listening';
        voiceToggleBtn.classList.toggle('is-active', state.voiceActive);
      }

      setVoiceLevel(state.voiceLevel);

      if (state.voiceTranscript) {
        voiceTranscriptEl.textContent = state.voiceTranscript;
        voiceTranscriptEl.classList.remove('is-hidden');
        voiceTranscriptEl.classList.toggle('is-error', st === 'mic_denied' || st === 'no_stt' || st === 'error');
      } else {
        voiceTranscriptEl.textContent = '';
        voiceTranscriptEl.classList.add('is-hidden');
        voiceTranscriptEl.classList.remove('is-error');
      }
    }

    function renderSessionState() {
      const st = state.sessionStatus;
      const labels = {
        idle: 'Idle',
        starting: 'Starting…',
        running: 'Running',
        paused: 'Paused',
        stopped: 'Stopped',
        error: 'Error',
      };
      sessionStatusPill.textContent = labels[st] || st;
      sessionStatusPill.classList.remove('is-running', 'is-paused', 'is-error');
      if (st === 'running') sessionStatusPill.classList.add('is-running');
      else if (st === 'paused') sessionStatusPill.classList.add('is-paused');
      else if (st === 'error') sessionStatusPill.classList.add('is-error');

      const activeSession = st === 'running' || st === 'paused';
      startBtn.disabled = st === 'starting' || st === 'running';
      pauseBtn.disabled = !activeSession;
      pauseBtn.textContent = st === 'paused' ? 'Resume' : 'Pause';
      stopBtn.disabled = !activeSession;
    }

    function renderPrivacyState() {
      localToggle.setAttribute('aria-checked', String(state.localOnly));
      if (state.localOnly) {
        localBadge.textContent = '100% Local · 0 KB Cloud Egress';
        localBadge.classList.add('is-local-locked');
        localBadge.classList.remove('is-cloud-enabled');
      } else {
        localBadge.textContent = 'Cloud + Local · BYOK Enabled';
        localBadge.classList.remove('is-local-locked');
        localBadge.classList.add('is-cloud-enabled');
      }
      redactionCounter.textContent =
        `Masked ${state.maskedPasswords} password fields · Scrubbed ${state.scrubbedSecrets} secrets`;
    }

    function renderRoutePill() {
      routeTierSpan.textContent = formatRouteTier(state.routeTier);
      const pct = Number.isFinite(state.bypassPercent) ? Math.max(0, Math.min(100, Math.round(state.bypassPercent))) : 0;
      routeBypassSpan.textContent = `${pct}% steps bypassed slow GUI clicks`;
    }

    function renderExecutionTargets() {
      for (const id of ['docker', 'lume']) {
        const info = state.sandboxStatus[id] || { available: false, reason: '' };
        const ctrl = targetControls[id];
        ctrl.radio.disabled = !info.available;
        ctrl.labelEl.classList.toggle('is-disabled', !info.available);
        if (!info.available) {
          const tip = info.reason || (id === 'docker'
            ? 'Docker is not available. Start Docker Desktop to enable Docker GUI Sandbox.'
            : 'macOS Lume VM is not available on this machine.');
          ctrl.labelEl.title = tip;
          ctrl.descEl.textContent = tip;
          if (state.executionTarget === id) {
            state.executionTarget = 'host';
          }
        } else {
          ctrl.labelEl.removeAttribute('title');
          ctrl.descEl.textContent = ctrl.defaultDesc;
        }
      }
      for (const [id, ctrl] of Object.entries(targetControls)) {
        const selected = state.executionTarget === id;
        ctrl.radio.checked = selected;
        ctrl.labelEl.classList.toggle('is-selected', selected);
      }
    }

    function getRequiredPermissions() {
      const base = [...(MODE_PERMISSIONS[state.mode] || [])];
      if (state.voiceMode !== 'off' || state.voiceState === 'mic_denied') {
        base.push('microphone');
      }
      return base;
    }

    function renderPermissions() {
      const required = getRequiredPermissions();
      const allRequiredGranted = required.every((p) => state.permissions[p] === 'granted');
      const permDisplayName = (p) => (PERM_META[p] ? PERM_META[p].title.split(' / ')[0] : p);
      if (required.length === 0) {
        permsReqPill.textContent = '0 OS permissions required';
      } else if (allRequiredGranted) {
        permsReqPill.textContent = 'All required permissions granted';
      } else {
        const missing = required.filter((p) => state.permissions[p] !== 'granted');
        permsReqPill.textContent = `${missing.length} permission${missing.length === 1 ? '' : 's'} required: ${missing.map(permDisplayName).join(', ')}`;
      }
      permsReqPill.classList.toggle('is-ok', allRequiredGranted);

      const anyRevokedCached = required.some((p) => state.permissions[p] === 'revoked_but_cached');
      const anyGrantedNeedsRestart = required.some((p) => state.permissions[p] === 'granted_needs_restart')
        || (state.needsRestart && required.includes('screen_recording') && !allRequiredGranted && !anyRevokedCached);
      const showRelaunch = anyRevokedCached || anyGrantedNeedsRestart;
      if (anyRevokedCached) {
        relaunchText.textContent =
          'macOS permission was revoked in System Settings — relaunch or re-grant to resync.';
      } else {
        relaunchText.textContent =
          'macOS granted the permission, but requires a relaunch before it takes effect.';
      }
      relaunchBanner.classList.toggle('is-hidden', !showRelaunch);
      relaunchBanner.hidden = !showRelaunch;
      relaunchResetBtn.classList.toggle('is-hidden', !anyRevokedCached);
      relaunchResetBtn.hidden = !anyRevokedCached;

      const effectivePlatform = state.platform || currentOs();
      const isMac = effectivePlatform === 'mac';
      const signing = state.signing && typeof state.signing === 'object' ? state.signing : null;
      const dupBundles = Array.isArray(signing?.duplicate_bundles)
        ? signing.duplicate_bundles.filter((p) => typeof p === 'string' && p.trim())
        : [];
      const macPermIssues = required.filter(
        (p) => (p === 'screen_recording' || p === 'accessibility')
          && (state.permissions[p] === 'denied' || state.permissions[p] === 'revoked_but_cached'),
      );
      const emphasizedStale = Boolean(
        signing && (signing.is_adhoc || signing.stale_tcc_likely || dupBundles.length > 0),
      );
      const showTccRecovery = isMac && macPermIssues.length > 0;
      let resetKind = 'all';
      if (macPermIssues.length === 1) {
        const otherPerm = macPermIssues[0] === 'screen_recording' ? 'accessibility' : 'screen_recording';
        if (state.permissions[otherPerm] === 'granted') {
          resetKind = macPermIssues[0];
        }
      }
      tccResetBtn.setAttribute('data-reset-perm', resetKind);
      relaunchResetBtn.setAttribute('data-reset-perm', resetKind);
      tccRecoveryBanner.classList.toggle('is-hidden', !showTccRecovery);
      tccRecoveryBanner.hidden = !showTccRecovery;
      tccRecoveryBanner.classList.toggle('is-warn', emphasizedStale);
      tccRecoveryBanner.classList.toggle('is-info', !emphasizedStale);
      if (dupBundles.length > 0) {
        tccRecoveryDetail.textContent = `Duplicate app ${dupBundles.length === 1 ? 'copy' : 'copies'} detected: ${dupBundles.join(', ')}`;
        tccRecoveryDetail.classList.remove('is-hidden');
        tccRecoveryDetail.hidden = false;
      } else {
        tccRecoveryDetail.textContent = '';
        tccRecoveryDetail.classList.add('is-hidden');
        tccRecoveryDetail.hidden = true;
      }

      const hideWayland = !(state.waylandTier2 && !state.waylandDismissed)
        || (Boolean(state.platform) && state.platform !== 'linux');
      waylandPill.classList.toggle('is-hidden', hideWayland);
      waylandPill.hidden = hideWayland;

      clearChildren(permStepsList);
      if (required.length === 0) {
        permStepsList.append(
          el('li', { className: 'cp-empty' },
            'No OS screen or accessibility permissions are required for this mode.'),
        );
        return;
      }

      const os = effectivePlatform;
      for (const permKey of required) {
        const meta = PERM_META[permKey];
        const status = state.permissions[permKey] || 'checking';
        const li = el('li', { className: 'cp-perm-item', 'data-permission': permKey });
        const info = el('div', { className: 'cp-perm-info' });
        info.append(
          el('span', { className: 'cp-perm-name' }, meta.title),
          el('span', { className: 'cp-perm-desc' }, meta.desc),
        );
        const actions = el('div', { className: 'cp-perm-actions' });
        const statusLabel = status === 'granted'
          ? 'Granted'
          : status === 'granted_needs_restart'
            ? 'Granted (Restart Required)'
            : status === 'revoked_but_cached'
              ? 'Revoked (Restart Required)'
              : status === 'restricted'
                ? 'Restricted'
                : status === 'unavailable'
                  ? 'Unavailable'
                  : status === 'prompt'
                    ? 'Prompt on Connect'
                    : status === 'unknown'
                      ? 'Unknown'
                      : status === 'checking'
                        ? 'Checking…'
                        : 'Not Granted';
        const pillClass = 'cp-pill' + (status === 'granted'
          ? ' is-ok'
          : (status === 'granted_needs_restart' || status === 'revoked_but_cached')
            ? ' is-warn'
            : (status === 'denied' || status === 'restricted')
              ? ' is-error'
              : '');
        actions.append(el('span', { className: pillClass, 'data-perm-state': status }, statusLabel));

        if (status !== 'granted') {
          if (permKey === 'microphone') {
            const reqBtn = el('button', {
              className: 'cp-btn cp-btn-sm',
              type: 'button',
              'data-request-perm': 'microphone',
            }, 'Request Access');
            reqBtn.addEventListener('click', () => { requestMicrophonePermission(); });
            actions.append(reqBtn);
          } else if (permKey === 'screen_recording' || permKey === 'accessibility') {
            const grantBtn = el('button', {
              className: 'cp-btn cp-btn-sm',
              type: 'button',
              'data-grant-perm': permKey,
            }, 'Grant Permission');
            grantBtn.addEventListener('click', () => { requestOsPermission(permKey); });
            actions.append(grantBtn);
          }
          const btnLabel = os === 'win'
            ? meta.winLabel
            : os === 'linux'
              ? meta.linuxLabel
              : meta.macLabel;
          const openBtn = el('button', {
            className: 'cp-btn cp-btn-secondary cp-btn-sm',
            type: 'button',
            'data-open-perm': permKey,
          }, btnLabel);
          openBtn.addEventListener('click', () => { openSystemSettings(permKey); });
          actions.append(openBtn);
        }
        li.append(info, actions);
        permStepsList.append(li);
      }
    }

    function renderRunsList() {
      const q = state.runsQuery.trim().toLowerCase();
      const filtered = state.runs.filter((run) => {
        if (!q) return true;
        const metaObj = (run.metadata && typeof run.metadata === 'object') ? run.metadata : {};
        const runMode = run.mode || metaObj.mode || '';
        const rawScope = Array.isArray(run.app_scope)
          ? run.app_scope
          : (Array.isArray(metaObj.app_scope) ? metaObj.app_scope : []);
        const hay = [
          run.run_id,
          run.id,
          run.title,
          run.goal,
          metaObj.title,
          metaObj.goal,
          run.app,
          rawScope.join(' '),
          runMode,
          run.status,
        ].filter(Boolean).join(' ').toLowerCase();
        return hay.includes(q);
      });
      const countEl = document.getElementById('cp-replay-count');
      if (countEl) countEl.textContent = `${filtered.length} ${filtered.length === 1 ? 'run' : 'runs'}`;

      clearChildren(runsList);
      if (filtered.length === 0) {
        runsList.append(el('div', { className: 'cp-empty' },
          state.runs.length === 0 ? 'No recorded runs yet.' : 'No runs match your search.'));
        return;
      }

      for (const run of filtered) {
        const runId = String(run.run_id || run.id || '');
        const metaObj = (run.metadata && typeof run.metadata === 'object') ? run.metadata : {};
        const runMode = run.mode || metaObj.mode || '';
        const runScope = Array.isArray(run.app_scope)
          ? run.app_scope
          : (Array.isArray(metaObj.app_scope) ? metaObj.app_scope : []);
        const isSelected = state.selectedRunId === runId;
        const btn = el('button', {
          type: 'button',
          className: 'cp-run-item' + (isSelected ? ' is-selected' : ''),
          'data-run-id': runId,
          'aria-current': isSelected ? 'true' : undefined,
          role: 'listitem',
        });
        btn.append(el('span', { className: 'cp-run-title' }, run.title || run.goal || metaObj.title || metaObj.goal || runId));
        const meta = el('span', { className: 'cp-run-meta' });
        if (runMode) meta.append(el('span', null, String(runMode)));
        if (runScope.length > 0) meta.append(el('span', null, runScope.join(', ')));
        const cnt = run.steps_count ?? run.step_count ?? run.event_count ?? run.route_summary?.total_actions;
        if (typeof cnt === 'number') {
          meta.append(el('span', null, `${cnt} steps`));
        }
        const mc = run.masked_fields_count ?? run.masked_count ?? run.redaction_summary?.total_redactions ?? 0;
        if (mc > 0) {
          meta.append(el('span', null, `🔒 ${mc} masked`));
        }
        btn.append(meta);
        btn.addEventListener('click', () => { loadRunReplay(runId); });
        runsList.append(btn);
      }
    }

    function renderReplaySteps() {
      clearChildren(timelineList);
      if (!state.selectedRunId) {
        replayTitle.textContent = 'Select a run to inspect';
        replayCloseBtn.classList.add('is-hidden');
        return;
      }
      replayCloseBtn.classList.remove('is-hidden');
      if (state.selectedRunSteps.length === 0) {
        timelineList.append(el('li', { className: 'cp-empty' }, 'No steps recorded for this run.'));
        return;
      }
      state.selectedRunSteps.forEach((step, idx) => {
        const li = el('li');
        const isSelected = state.selectedStepIndex === idx;
        const btn = el('button', {
          type: 'button',
          className: 'cp-step-btn' + (isSelected ? ' is-selected' : ''),
          'data-step-index': String(idx),
          'aria-current': isSelected ? 'true' : undefined,
        });
        const head = el('div', { className: 'cp-step-head' });
        const stepPayload = (step.payload && typeof step.payload === 'object') ? step.payload : {};
        const summary = step.summary || step.action || step.description
          || stepPayload.summary || stepPayload.verb || step.kind || `Step ${idx + 1}`;
        head.append(el('span', { className: 'cp-step-summary' }, `${idx + 1}. ${summary}`));

        const chips = el('div', { className: 'cp-chips-row' });
        const stepRoute = step.route || step.route_tier || step.route_target || step.tier;
        if (stepRoute && stepRoute !== 'unknown') {
          chips.append(el('span', { className: 'cp-chip cp-chip-route' },
            formatRouteTier(stepRoute)));
        }
        const maskedFields = Array.isArray(step.masked_fields)
          ? step.masked_fields
          : (step.privacy_masked ? ['Sensitive field'] : []);
        for (const mf of maskedFields) {
          const chip = el('span', { className: 'cp-chip cp-chip-lock' });
          chip.append(el('span', { 'aria-hidden': 'true' }, '🔒'), ` Masked: ${String(mf)}`);
          chips.append(chip);
        }
        const stepPwMasked = Number(step.redaction_summary?.password_fields_masked || 0);
        if (stepPwMasked > 0 && maskedFields.length === 0) {
          const chip = el('span', { className: 'cp-chip cp-chip-lock' });
          chip.append(el('span', { 'aria-hidden': 'true' }, '🔒'), ` Masked: ${stepPwMasked} password`);
          chips.append(chip);
        }
        const stepSecrets = Number(step.scrubbed_secrets ?? step.redaction_summary?.secrets_scrubbed ?? 0);
        if (stepSecrets > 0) {
          const chip = el('span', { className: 'cp-chip cp-chip-lock' });
          chip.append(el('span', { 'aria-hidden': 'true' }, '🔒'), ` Scrubbed ${stepSecrets} secrets`);
          chips.append(chip);
        }
        btn.append(head);
        if (chips.childNodes.length > 0) btn.append(chips);
        btn.addEventListener('click', () => { selectReplayStep(idx); });
        li.append(btn);
        timelineList.append(li);
      });
    }

    function applyDoctorData(doc) {
      if (!doc || typeof doc !== 'object') return;
      state.doctor = doc;

      // Hardware RAM & recommended VLM
      const hw = doc.hardware || {};
      const ramGb = hw.ram_gb ?? doc.ram_gb;
      const ramEl = document.getElementById('cp-hw-ram');
      if (ramEl) {
        ramEl.textContent = typeof ramGb === 'number' && Number.isFinite(ramGb)
          ? `${ramGb} GB`
          : (hw.ram_label || 'Unknown');
      }

      const ollama = doc.ollama || {};
      const recModel = ollama.recommended_model || hw.recommended_vlm || doc.recommended_vlm || state.recommendedModel;
      state.recommendedModel = String(recModel);
      const vlmEl = document.getElementById('cp-hw-vlm');
      if (vlmEl) {
        const tier = ollama.tier || hw.vlm_tier || doc.profile_tier || doc.vlm_tier || '';
        vlmEl.textContent = tier ? `${state.recommendedModel} (${tier})` : state.recommendedModel;
      }

      const rawOllamaStatus = String(doc.ollama_status || ollama.status || '').toLowerCase();
      const ollamaRunning = ollama.running === true || doc.ollama_running === true
        || rawOllamaStatus === 'running' || rawOllamaStatus === 'ready' || rawOllamaStatus === 'missing_vision_model';
      const ollamaInstalled = ollama.installed === true || doc.ollama_installed === true
        || ollamaRunning || rawOllamaStatus === 'not_running';
      ollamaStatusBadge.classList.remove('is-ok', 'is-warn', 'is-error');
      if (rawOllamaStatus === 'missing_vision_model') {
        ollamaStatusBadge.textContent = 'Ollama Running (VLM Needed)';
        ollamaStatusBadge.classList.add('is-warn');
      } else if (ollamaRunning) {
        ollamaStatusBadge.textContent = 'Ollama Running';
        ollamaStatusBadge.classList.add('is-ok');
      } else if (ollamaInstalled) {
        ollamaStatusBadge.textContent = 'Ollama Stopped';
        ollamaStatusBadge.classList.add('is-warn');
      } else {
        ollamaStatusBadge.textContent = 'Ollama Not Installed';
        ollamaStatusBadge.classList.add('is-error');
      }

      // Privacy / redaction stats
      if (typeof doc.local_only === 'boolean') state.localOnly = doc.local_only;
      const redaction = doc.redaction || doc.privacy || {};
      if (typeof redaction.masked_passwords === 'number') state.maskedPasswords = redaction.masked_passwords;
      if (typeof redaction.scrubbed_secrets === 'number') state.scrubbedSecrets = redaction.scrubbed_secrets;
      renderPrivacyState();

      // Smart route stats
      const route = doc.routing || doc.smart_route || {};
      if (route.active_tier || doc.active_route_tier) {
        state.routeTier = route.active_tier || doc.active_route_tier;
      }
      if (typeof route.gui_bypass_percent === 'number') {
        state.bypassPercent = route.gui_bypass_percent;
      } else if (typeof doc.gui_bypass_percent === 'number') {
        state.bypassPercent = doc.gui_bypass_percent;
      }
      renderRoutePill();

      // Execution targets
      state.sandboxStatus.docker = extractSandboxAvailability(doc, 'docker');
      state.sandboxStatus.lume = extractSandboxAvailability(doc, 'lume');
      if (
        state.pendingExecutionTarget
        && targetControls[state.pendingExecutionTarget]
        && (state.pendingExecutionTarget === 'host'
          || (state.sandboxStatus[state.pendingExecutionTarget]
            && state.sandboxStatus[state.pendingExecutionTarget].available))
      ) {
        state.executionTarget = state.pendingExecutionTarget;
        state.pendingExecutionTarget = null;
      }
      renderExecutionTargets();

      // Permissions, signing diagnostics & Wayland Tier-2
      const docNested = doc.doctor && typeof doc.doctor === 'object' ? doc.doctor : null;
      const docPlat = normalizePlatformName(
        doc.os || doc.platform || (docNested && (docNested.os || docNested.platform)),
      );
      if (docPlat) {
        state.platform = docPlat;
        if (docPlat !== 'linux') state.waylandTier2 = false;
      }
      const docPerms = (docNested && docNested.permissions && typeof docNested.permissions === 'object')
        ? docNested.permissions
        : (doc.permissions && typeof doc.permissions === 'object' ? doc.permissions : null);
      const docSigning = (docNested && docNested.signing && typeof docNested.signing === 'object')
        ? docNested.signing
        : (doc.signing && typeof doc.signing === 'object' ? doc.signing : null);
      if (docPerms) {
        const merged = { ...docPerms };
        if (typeof doc.needs_restart === 'boolean' && !('needs_restart' in merged)) {
          merged.needs_restart = doc.needs_restart;
        } else if (docNested && typeof docNested.needs_restart === 'boolean' && !('needs_restart' in merged)) {
          merged.needs_restart = docNested.needs_restart;
        }
        if (docSigning && !merged.signing) merged.signing = docSigning;
        if (docPlat && !merged.os && !merged.platform) merged.platform = docPlat;
        applyPermissionsPayload(merged);
      } else if (docSigning) {
        state.signing = docSigning;
      }
      if (hasWaylandFields(doc)) {
        state.waylandTier2 = detectGnomeWaylandTier2(doc);
      } else if (docNested && hasWaylandFields(docNested)) {
        state.waylandTier2 = detectGnomeWaylandTier2({ ...docNested, os: doc.os || docNested.os, platform: doc.platform || docNested.platform });
      }
      if (doc.retention && ['off', '24h', '7d'].includes(doc.retention)) {
        state.retention = doc.retention;
        retentionSelect.value = state.retention;
      }
      renderPermissions();
    }

    function applyPermissionsPayload(perms) {
      if (!perms || typeof perms !== 'object') return;
      const src = perms.permissions && typeof perms.permissions === 'object' ? perms.permissions : perms;
      const permsPlat = normalizePlatformName(perms.os || perms.platform || src.os || src.platform);
      if (permsPlat) {
        state.platform = permsPlat;
      }
      if ('screen_recording' in src) {
        state.permissions.screen_recording = normalizePermState(src.screen_recording);
      }
      if ('accessibility' in src) {
        state.permissions.accessibility = normalizePermState(src.accessibility);
      }
      if ('microphone' in src) {
        state.permissions.microphone = normalizePermState(src.microphone);
      }
      if (typeof perms.needs_restart === 'boolean') {
        state.needsRestart = perms.needs_restart;
      } else if (typeof src.needs_restart === 'boolean') {
        state.needsRestart = src.needs_restart;
      }
      const signingObj = (perms.signing && typeof perms.signing === 'object')
        ? perms.signing
        : (src.signing && typeof src.signing === 'object' ? src.signing : null);
      if (signingObj) {
        state.signing = signingObj;
      }
      if (state.platform && state.platform !== 'linux') {
        state.waylandTier2 = false;
      } else if (hasWaylandFields(perms)) {
        state.waylandTier2 = detectGnomeWaylandTier2(perms);
      } else if (detectGnomeWaylandTier2(perms)) {
        state.waylandTier2 = true;
      }
    }

    function applySessionData(data) {
      if (!data || typeof data !== 'object') return;
      if ('session_id' in data) {
        state.sessionId = data.session_id ? String(data.session_id) : null;
      }
      if (data.mode && ['guide', 'review', 'drive', 'dry-run'].includes(data.mode)) {
        state.mode = data.mode;
        modeSelect.value = state.mode;
      }
      if (Array.isArray(data.app_scope)) {
        state.appScope = data.app_scope.join(', ');
        appScopeInput.value = state.appScope;
      }
      if (typeof data.local_only === 'boolean') state.localOnly = data.local_only;
      if (data.execution_target && targetControls[data.execution_target]) {
        if (!targetControls[data.execution_target].radio.disabled) {
          state.executionTarget = data.execution_target;
          state.pendingExecutionTarget = null;
        } else {
          state.pendingExecutionTarget = data.execution_target;
        }
      }
      if (data.status || data.state) {
        state.sessionStatus = normalizeSessionStatus(data.status || data.state);
      }
      if (data.voice_mode && ['off', 'hands-free', 'ptt'].includes(data.voice_mode)) {
        state.voiceMode = data.voice_mode;
      }
      if (data.voice_state) {
        const rawVs = String(data.voice_state).trim().toLowerCase().replace(/[\s-]+/g, '_');
        state.voiceState = (rawVs === 'idle' && state.voiceMode === 'ptt' && data.voice_active === true)
          ? 'ready'
          : normalizeVoiceState(rawVs);
        state.voiceActive = (
          state.voiceState === 'listening'
          || state.voiceState === 'thinking'
          || state.voiceState === 'speaking'
          || state.voiceState === 'ready'
        );
      }
      if (data.route_tier || data.active_route_tier) {
        state.routeTier = data.route_tier || data.active_route_tier;
      } else if (data.smart_route_stats) {
        const primary = pickPrimaryRouteFromCounts(data.smart_route_stats);
        if (primary) state.routeTier = primary;
      }
      if (typeof data.gui_bypass_percent === 'number') {
        state.bypassPercent = data.gui_bypass_percent;
      } else if (data.smart_route_stats) {
        const pct = computeBypassPercentFromCounts(data.smart_route_stats);
        if (pct !== null) state.bypassPercent = pct;
      }
      if (typeof data.masked_passwords === 'number') state.maskedPasswords = data.masked_passwords;
      if (typeof data.scrubbed_secrets === 'number') {
        state.scrubbedSecrets = data.scrubbed_secrets;
      } else if (
        typeof data.redaction_count === 'number'
        && (data.redaction_count > 0 || (state.scrubbedSecrets === 0 && state.maskedPasswords === 0))
      ) {
        state.scrubbedSecrets = data.redaction_count;
      }
      renderModeHint();
      renderSessionState();
      renderVoiceControls();
      renderPrivacyState();
      renderRoutePill();
      renderExecutionTargets();
      renderPermissions();
    }

    async function refreshSession() {
      if (!isEngineReady()) return;
      const res = await safeEngineJson('/computer/session');
      if (res.ok && res.data) {
        applySessionData(res.data);
      }
    }

    // ---- Network actions (100% engineFetch) ----
    async function refreshDoctor() {
      if (!isEngineReady()) return;
      const res = await safeEngineJson('/computer/doctor');
      if (res.ok && res.data) {
        applyDoctorData(res.data);
      } else {
        ollamaStatusBadge.textContent = 'Engine Offline';
        ollamaStatusBadge.classList.add('is-error');
      }
    }

    async function pollPermissionsNow() {
      if (!isEngineReady()) return;
      const res = await safeEngineJson('/computer/permissions');
      if (res.ok && res.data) {
        applyPermissionsPayload(res.data);
        renderPermissions();
        return;
      }
      if (res.status === 404) {
        await refreshDoctor();
      }
    }

    function syncPollingTimer() {
      const shouldPoll = state.active
        && state.focused
        && document.visibilityState !== 'hidden'
        && isEngineReady();
      if (!shouldPoll) {
        if (state.pollTimer !== null) {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
        }
        return;
      }
      if (state.pollTimer === null) {
        state.pollTimer = setInterval(() => {
          const required = getRequiredPermissions();
          const allGranted = required.every((p) => state.permissions[p] === 'granted');
          if (!allGranted && state.active && state.focused && document.visibilityState !== 'hidden') {
            pollPermissionsNow().catch(() => {});
          }
        }, 1500);
      }
    }

    async function requestMicrophonePermission() {
      permFeedback.classList.remove('is-error', 'is-ok');
      permFeedback.textContent = 'Requesting Microphone access…';
      const res = await safeEngineJson('/computer/permissions/microphone/request', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ os: currentOs() }),
      });
      if (!res.ok || (res.data && res.data.ok === false)) {
        const permState = res.data && (res.data.microphone || res.data.state || res.data.status);
        if (permState) {
          state.permissions.microphone = normalizePermState(permState);
          renderPermissions();
        }
        permFeedback.classList.add('is-error');
        permFeedback.textContent = sanitizePlainError(
          res.data && (res.data.error || res.data.message),
          'Could not request Microphone access. Use Open Microphone Settings instead.',
        );
        return;
      }
      const d = res.data || {};
      const nextMic = d.microphone !== undefined ? d.microphone : (d.granted !== undefined ? d.granted : (d.state || d.status || 'granted'));
      state.permissions.microphone = normalizePermState(nextMic);
      if (state.permissions.microphone === 'granted' && state.voiceState === 'mic_denied') {
        state.voiceState = 'off';
        state.voiceTranscript = '';
        renderVoiceControls();
      }
      renderPermissions();
      if (state.permissions.microphone === 'granted') {
        permFeedback.classList.add('is-ok');
        permFeedback.textContent = 'Microphone access granted.';
      } else {
        permFeedback.textContent = d.message || 'Microphone access prompt shown. Check System Settings if denied.';
      }
    }

    async function requestOsPermission(kind) {
      permFeedback.classList.remove('is-error', 'is-ok');
      const title = PERM_META[kind]?.title || kind;
      permFeedback.textContent = `Requesting ${title} permission…`;
      const host = getHost();
      if (typeof host.invokeTauri === 'function') {
        try {
          const res = await host.invokeTauri('request_permission', { kind });
          if (res && typeof res === 'object' && res.ok !== false && res.opened_settings === true) {
            permFeedback.classList.add('is-ok');
            permFeedback.textContent = sanitizePlainError(
              res.message,
              `System permission prompt opened for ${title}. Checking status automatically…`,
            );
            pollPermissionsNow().catch(() => {});
            return;
          }
        } catch {}
        try {
          const res2 = await host.invokeTauri('open_permission_settings', { permission: kind });
          if (res2 && typeof res2 === 'object' && res2.ok !== false) {
            permFeedback.textContent = `System settings opened for ${title}. Grant access and return here.`;
            pollPermissionsNow().catch(() => {});
            return;
          }
        } catch {}
      }
      const engRes = await safeEngineJson('/computer/permissions/request', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind }),
      });
      if (engRes.ok && (!engRes.data || engRes.data.ok !== false)) {
        permFeedback.textContent = sanitizePlainError(
          engRes.data && engRes.data.message,
          `System settings opened for ${title}. Checking permission status automatically…`,
        );
        pollPermissionsNow().catch(() => {});
      } else {
        permFeedback.classList.add('is-error');
        permFeedback.textContent = sanitizePlainError(
          engRes.data && (engRes.data.error || engRes.data.message),
          'Open System Settings → Privacy & Security to grant this permission.',
        );
      }
    }

    async function resetOsPermission(kind) {
      const targetKind = kind || 'all';
      tccResetBtn.disabled = true;
      relaunchResetBtn.disabled = true;
      permFeedback.classList.remove('is-error', 'is-ok');
      permFeedback.textContent = 'Resetting stale macOS permission entry…';
      try {
        const host = getHost();
        if (typeof host.invokeTauri === 'function') {
          try {
            const res = await host.invokeTauri('reset_permission', { kind: targetKind });
            if (res && typeof res === 'object') {
              if (res.ok !== false) {
                permFeedback.classList.add('is-ok');
                permFeedback.textContent = sanitizePlainError(
                  res.message,
                  'Permission reset. Enable PraisonAI in System Settings and return here.',
                );
                await pollPermissionsNow().catch(() => {});
              } else {
                permFeedback.classList.add('is-error');
                permFeedback.textContent = sanitizePlainError(
                  res.error || res.message,
                  'Could not reset macOS permission entry. Try running: praisonai-desktop computer permissions --reset all',
                );
              }
              return;
            }
          } catch {}
        }
        const engRes = await safeEngineJson('/computer/permissions/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ kind: targetKind }),
        });
        if (engRes.ok && (!engRes.data || engRes.data.ok !== false)) {
          permFeedback.classList.add('is-ok');
          permFeedback.textContent = sanitizePlainError(
            engRes.data && engRes.data.message,
            'Permission reset. Enable PraisonAI in System Settings and return here.',
          );
          await pollPermissionsNow().catch(() => {});
        } else {
          permFeedback.classList.add('is-error');
          permFeedback.textContent = sanitizePlainError(
            engRes.data && (engRes.data.error || engRes.data.message),
            'Could not reset macOS permission entry. Try running: praisonai-desktop computer permissions --reset all',
          );
        }
      } finally {
        tccResetBtn.disabled = false;
        relaunchResetBtn.disabled = false;
      }
    }

    async function openSystemSettings(permission) {
      permFeedback.classList.remove('is-error', 'is-ok');
      permFeedback.textContent = `Opening system settings for ${PERM_META[permission]?.title || permission}…`;
      const host = getHost();
      const canNativePrompt = permission === 'screen_recording' || permission === 'accessibility';
      if (canNativePrompt && typeof host.invokeTauri === 'function') {
        try {
          const nativeReq = await host.invokeTauri('request_permission', { kind: permission });
          if (nativeReq && typeof nativeReq === 'object' && nativeReq.ok !== false && nativeReq.opened_settings === true) {
            permFeedback.textContent = 'System settings opened. Checking permission status automatically…';
            pollPermissionsNow().catch(() => {});
            return;
          }
        } catch {}
        try {
          const nativeOpen = await host.invokeTauri('open_permission_settings', { permission });
          if (nativeOpen && typeof nativeOpen === 'object' && nativeOpen.ok !== false) {
            permFeedback.textContent = 'System settings opened. Grant access and return here.';
            pollPermissionsNow().catch(() => {});
            return;
          }
        } catch {}
      }
      const res = await safeEngineJson('/computer/permissions/open', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ permission, os: currentOs() }),
      });
      if (!res.ok || (res.data && (res.data.ok === false || res.data.opened === false))) {
        if (!canNativePrompt && typeof host.invokeTauri === 'function') {
          try {
            await host.invokeTauri('open_permission_settings', { permission });
            permFeedback.textContent = 'System settings opened. Grant access and return here.';
            return;
          } catch {}
        }
        permFeedback.textContent = 'Open System Settings → Privacy & Security to grant this permission.';
      } else {
        permFeedback.textContent = 'System settings opened. Checking permission status automatically…';
      }
    }

    async function handleRelaunch() {
      relaunchBtn.disabled = true;
      permFeedback.classList.remove('is-error', 'is-ok');
      permFeedback.textContent = 'Relaunching PraisonAI to apply macOS permissions…';
      const host = getHost();
      let invoked = false;
      if (typeof host.invokeTauri === 'function') {
        try {
          await host.invokeTauri('relaunch_app');
          invoked = true;
        } catch {}
      }
      if (!invoked) {
        const res = await safeEngineJson('/computer/relaunch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'macos_permission_apply' }),
        });
        if (!res.ok || !res.data || res.data.ok === false) {
          permFeedback.classList.add('is-error');
          permFeedback.textContent = sanitizePlainError(
            res.data && (res.data.error || res.data.message),
            'Automatic relaunch is unavailable here. Please quit and reopen PraisonAI Desktop to apply permissions.',
          );
        }
      }
      relaunchBtn.disabled = false;
    }

    async function invokeComputerResumeBestEffort() {
      if (
        window.__TAURI__
        && window.__TAURI__.core
        && typeof window.__TAURI__.core.invoke === 'function'
      ) {
        try {
          await window.__TAURI__.core.invoke('computer_resume');
        } catch (_) {
          // Non-fatal in non-Tauri test environments; engine POST remains authoritative.
        }
      }
    }

    async function sendSessionAction(action) {
      sessionFeedback.classList.remove('is-error', 'is-ok');
      if (action === 'start') {
        state.sessionStatus = 'starting';
        renderSessionState();
      }
      const scopeList = appScopeInput.value
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const nextState = action === 'stop' ? 'idle' : (action === 'pause' ? 'paused' : 'running');
      if (action === 'start' || action === 'resume') {
        await invokeComputerResumeBestEffort();
      }
      const payload = {
        action,
        state: nextState,
        mode: state.mode,
        app_scope: scopeList,
        local_only: state.localOnly,
        execution_target: state.executionTarget,
      };
      if (state.sessionId) payload.session_id = state.sessionId;
      const res = await safeEngineJson('/computer/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok || (res.data && res.data.ok === false)) {
        state.sessionStatus = action === 'start' ? 'error' : state.sessionStatus;
        renderSessionState();
        const errMsg = sanitizePlainError(
          res.data && (res.data.error || res.data.message),
          `Could not ${action} Computer Use session.`,
        );
        sessionFeedback.textContent = errMsg;
        sessionFeedback.classList.add('is-error');
        return false;
      }
      const data = res.data || {};
      if (data.session_id) state.sessionId = data.session_id;
      applySessionData(data);
      if (action === 'stop' && (state.sessionStatus === 'idle' || state.sessionStatus === 'stopped')) {
        state.sessionStatus = 'stopped';
        state.sessionId = null;
        renderSessionState();
      }
      sessionFeedback.textContent = data.message || `Session ${state.sessionStatus}.`;
      sessionFeedback.classList.add('is-ok');
      return true;
    }

    async function consumeEventStream(res, controller, onEvent, setReader) {
      const reader = res.body.getReader();
      if (typeof setReader === 'function') setReader(reader);
      const decoder = new TextDecoder();
      let buffer = '';
      let currentEventType = '';

      const dispatchPayload = (eventName, rawData) => {
        const trimmed = String(rawData || '').trim();
        if (!trimmed || trimmed === '[DONE]') return;
        let parsed = null;
        try {
          parsed = JSON.parse(trimmed);
        } catch {
          parsed = { message: trimmed };
        }
        const evType = eventName || (parsed && (parsed.event || parsed.type || parsed.kind)) || 'step';
        onEvent(String(evType).toLowerCase(), parsed && typeof parsed === 'object' ? parsed : { value: parsed });
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (controller && controller.signal && controller.signal.aborted) {
          const abortErr = new Error('Aborted');
          abortErr.name = 'AbortError';
          throw abortErr;
        }
        buffer += typeof value === 'string' ? value : decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() || '';
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) {
            currentEventType = '';
            continue;
          }
          if (trimmed.startsWith(':')) continue;
          if (trimmed.startsWith('event:')) {
            currentEventType = trimmed.slice(6).trim();
            continue;
          }
          if (trimmed.startsWith('data:')) {
            dispatchPayload(currentEventType, trimmed.slice(5));
            continue;
          }
          dispatchPayload(currentEventType, trimmed);
        }
      }
      if (buffer.trim()) {
        const trimmed = buffer.trim();
        if (trimmed.startsWith('data:')) {
          dispatchPayload(currentEventType, trimmed.slice(5));
        } else if (!trimmed.startsWith('event:') && !trimmed.startsWith(':')) {
          dispatchPayload(currentEventType, trimmed);
        }
      }
    }

    async function handleModeChange() {
      const nextMode = modeSelect.value;
      state.mode = nextMode;
      renderModeHint();
      renderPermissions();
      if (!isEngineReady()) return;
      const activeSession = state.sessionStatus === 'running' || state.sessionStatus === 'paused';
      if (activeSession) {
        const res = await safeEngineJson('/computer/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: state.mode }),
        });
        if (res.ok && res.data) {
          applySessionData(res.data);
          sessionFeedback.classList.remove('is-error');
          sessionFeedback.classList.add('is-ok');
          sessionFeedback.textContent = `Switched live session to ${state.mode} mode.`;
        } else if (!res.ok) {
          sessionFeedback.classList.remove('is-ok');
          sessionFeedback.classList.add('is-error');
          sessionFeedback.textContent = sanitizePlainError(
            res.data && (res.data.error || res.data.message),
            `Could not switch session to ${state.mode} mode.`,
          );
        }
        return;
      }
      let res = await safeEngineJson('/computer/mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: state.mode }),
      });
      if (!res.ok && res.status === 404 && state.voiceActive) {
        res = await safeEngineJson('/computer/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: state.mode }),
        });
      }
      if (res.ok && res.data) {
        if (res.data.mode && ['guide', 'review', 'drive', 'dry-run'].includes(res.data.mode)) {
          state.mode = res.data.mode;
          modeSelect.value = state.mode;
          renderModeHint();
          renderPermissions();
        }
        if (state.voiceActive) {
          sessionFeedback.classList.remove('is-error');
          sessionFeedback.classList.add('is-ok');
          sessionFeedback.textContent = `Switched mode to ${state.mode}.`;
        }
      } else if (!res.ok && state.voiceActive) {
        sessionFeedback.classList.remove('is-ok');
        sessionFeedback.classList.add('is-error');
        sessionFeedback.textContent = sanitizePlainError(
          res.data && (res.data.error || res.data.message),
          `Could not switch mode to ${state.mode}.`,
        );
      }
    }

    function handleTaskStreamEvent(eventType, ev) {
      if (!ev || typeof ev !== 'object') return;
      if (ev.task_id) state.taskId = String(ev.task_id);
      if (ev.route_tier) {
        state.routeTier = ev.route_tier;
        renderRoutePill();
      }
      if (eventType === 'done') {
        appendFeedItem({
          kind: 'done',
          label: 'Done',
          detail: ev.summary || ev.result || ev.message || 'Task completed.',
          status: 'done',
        });
        sessionFeedback.classList.remove('is-error');
        sessionFeedback.classList.add('is-ok');
        sessionFeedback.textContent = ev.summary || ev.message || 'Task completed.';
        refreshRuns().catch(() => {});
        return;
      }
      if (eventType === 'error') {
        const msg = sanitizePlainError(ev.error || ev.message, 'Task encountered an error.');
        appendFeedItem({
          kind: 'error',
          label: 'Error',
          detail: msg,
          status: 'error',
        });
        sessionFeedback.classList.remove('is-ok');
        sessionFeedback.classList.add('is-error');
        sessionFeedback.textContent = msg;
        return;
      }
      if (eventType === 'transcript') {
        const text = ev.text || ev.transcript || ev.message || '';
        appendFeedItem({
          kind: 'transcript',
          label: ev.speaker || 'Transcript',
          detail: text,
          status: ev.final === false ? 'interim' : '',
        });
        return;
      }
      if (eventType === 'annotation') {
        appendFeedItem({
          kind: 'annotation',
          label: ev.label || ev.kind || 'Highlight',
          detail: ev.detail || ev.text || ev.thought || '',
          status: ev.status || 'overlay',
        });
        return;
      }
      if (eventType === 'confirm') {
        const rawSummary = String(ev.summary || ev.label || ev.message || 'Action requires confirmation.').trim();
        const appName = String(ev.app_name || '').trim();
        const detail = ev.voice_hint
          ? rawSummary
          : (appName && !rawSummary.toLowerCase().includes(appName.toLowerCase())
            ? `Waiting for confirmation (${appName}): ${rawSummary}`
            : `Waiting for confirmation: ${rawSummary}`);
        appendFeedItem({
          kind: 'confirm',
          label: 'Confirm',
          detail,
          status: ev.status || 'pending',
        });
        sessionFeedback.classList.remove('is-error', 'is-ok');
        sessionFeedback.textContent = detail;
        return;
      }
      if (eventType === 'action') {
        appendFeedItem({
          kind: 'action',
          label: ev.verb || ev.action || ev.label || 'Action',
          detail: ev.summary || ev.thought || ev.target || ev.message || '',
          status: ev.status || ev.route_tier || '',
        });
        return;
      }
      appendFeedItem({
        kind: 'step',
        label: ev.label || ev.verb || ev.action || ev.title || 'Step',
        detail: ev.thought || ev.summary || ev.message || ev.detail || '',
        status: ev.status || '',
      });
    }

    async function handleRunTask() {
      const goal = taskInput.value.trim();
      if (!goal) {
        sessionFeedback.classList.remove('is-ok');
        sessionFeedback.classList.add('is-error');
        sessionFeedback.textContent = 'Enter a task or question to run.';
        if (typeof taskInput.focus === 'function') taskInput.focus();
        return;
      }
      if (state.taskRunning) return;
      const ef = getEngineFetch();
      if (typeof ef !== 'function') return;

      if (
        (state.mode === 'drive' || state.mode === 'review')
        && state.executionTarget === 'host'
        && state.permissions.accessibility === 'denied'
      ) {
        const warnMsg = 'Accessibility permission is required for Drive/Review mode. Click "Open Accessibility Settings" below to grant access, then try again.';
        permFeedback.classList.remove('is-ok');
        permFeedback.classList.add('is-error');
        permFeedback.textContent = warnMsg;
        sessionFeedback.classList.remove('is-ok');
        sessionFeedback.classList.add('is-error');
        sessionFeedback.textContent = warnMsg;
        appendFeedItem({
          kind: 'error',
          label: 'Accessibility Required',
          detail: warnMsg,
          status: 'denied',
        });
        return;
      }

      sessionFeedback.classList.remove('is-error', 'is-ok');
      if (state.sessionStatus === 'paused') {
        const resumed = await sendSessionAction('resume');
        if (!resumed) return;
      } else if (state.sessionStatus !== 'running') {
        const started = await sendSessionAction('start');
        if (!started) return;
      }

      state.taskRunning = true;
      state.taskId = null;
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
      state.taskController = controller;
      renderTaskControls();
      appendFeedItem({ kind: 'step', label: 'Goal', detail: goal, status: state.mode });
      sessionFeedback.textContent = 'Running task…';

      const scopeList = appScopeInput.value
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);

      try {
        const res = await ef('/computer/task', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
          body: JSON.stringify({
            goal,
            prompt: goal,
            mode: state.mode,
            app_scope: scopeList,
            local_only: state.localOnly,
            execution_target: state.executionTarget,
            ...(state.sessionId ? { session_id: state.sessionId } : {}),
          }),
          ...(controller ? { signal: controller.signal } : {}),
        });
        if (!res || !res.ok) {
          let errPayload = null;
          try { errPayload = await res.json(); } catch {}
          const errMsg = sanitizePlainError(
            errPayload && (errPayload.error || errPayload.message),
            'Could not run task.',
          );
          appendFeedItem({ kind: 'error', label: 'Error', detail: errMsg, status: 'error' });
          sessionFeedback.classList.add('is-error');
          sessionFeedback.textContent = errMsg;
          return;
        }
        if (res.body && typeof res.body.getReader === 'function') {
          await consumeEventStream(
            res,
            controller,
            handleTaskStreamEvent,
            (reader) => { state.taskReader = reader; },
          );
        } else {
          const data = await res.json().catch(() => ({}));
          if (data && data.ok === false) {
            handleTaskStreamEvent('error', data);
          } else {
            handleTaskStreamEvent('done', data);
          }
        }
      } catch (err) {
        if (err && err.name === 'AbortError') {
          sessionFeedback.classList.remove('is-error');
          sessionFeedback.textContent = 'Task cancelled.';
        } else {
          const errMsg = sanitizePlainError(err && err.message, 'Task stream interrupted.');
          appendFeedItem({ kind: 'error', label: 'Error', detail: errMsg, status: 'error' });
          sessionFeedback.classList.add('is-error');
          sessionFeedback.textContent = errMsg;
        }
      } finally {
        state.taskRunning = false;
        state.taskController = null;
        state.taskReader = null;
        renderTaskControls();
      }
    }

    async function handleCancelTask() {
      const taskId = state.taskId;
      if (state.taskController) {
        try { state.taskController.abort(); } catch {}
      }
      if (state.taskReader && typeof state.taskReader.cancel === 'function') {
        try { state.taskReader.cancel().catch(() => {}); } catch {}
      }
      state.taskRunning = false;
      state.taskController = null;
      state.taskReader = null;
      renderTaskControls();
      appendFeedItem({ kind: 'step', label: 'Cancelled', detail: 'Task cancelled by user.', status: 'cancelled' });
      sessionFeedback.classList.remove('is-error', 'is-ok');
      sessionFeedback.textContent = 'Task cancelled.';
      await safeEngineJson('/computer/task/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(taskId ? { task_id: taskId } : {}),
      });
    }

    function closeVoiceEventsStream() {
      if (state.voiceController) {
        try { state.voiceController.abort(); } catch {}
        state.voiceController = null;
      }
      if (state.voiceReader && typeof state.voiceReader.cancel === 'function') {
        try { state.voiceReader.cancel().catch(() => {}); } catch {}
        state.voiceReader = null;
      }
    }

    function handleVoiceStreamEvent(eventType, ev) {
      if (!ev || typeof ev !== 'object') return;
      if (eventType === 'level' || eventType === 'audio_level' || eventType === 'meter' || ev.level !== undefined || ev.rms !== undefined) {
        const rawLv = ev.level !== undefined ? ev.level : (ev.rms !== undefined ? ev.rms : ev.audio_level);
        if (rawLv !== undefined) {
          setVoiceLevel(rawLv);
        }
        if (eventType === 'level' || eventType === 'audio_level' || eventType === 'meter') return;
      }
      if (eventType === 'state' || eventType === 'voice_state' || eventType === 'status') {
        const rawState = String(ev.state || ev.voice_state || ev.status || 'off').trim().toLowerCase().replace(/[\s-]+/g, '_');
        const effVoiceMode = (ev.voice_mode === 'ptt' || state.voiceMode === 'ptt') ? 'ptt' : state.voiceMode;
        let nextSt = normalizeVoiceState(rawState);
        if (rawState === 'idle' && effVoiceMode === 'ptt' && (state.voiceActive || ev.active === true)) {
          nextSt = 'ready';
        }
        state.voiceState = nextSt;
        if (nextSt === 'listening' || nextSt === 'thinking' || nextSt === 'speaking' || nextSt === 'ready') {
          state.voiceActive = true;
        } else if (nextSt === 'off' || nextSt === 'mic_denied' || nextSt === 'no_stt') {
          state.voiceActive = false;
          state.voiceLevel = 0;
        }
        if (nextSt === 'mic_denied') {
          state.permissions.microphone = 'denied';
          state.voiceTranscript = ev.message || 'Microphone permission denied. Grant Microphone access below.';
          renderPermissions();
        } else if (nextSt === 'no_stt') {
          state.voiceTranscript = ev.message || 'No speech-to-text provider configured.';
        } else if (ev.message && typeof ev.message === 'string') {
          state.voiceTranscript = ev.message;
        }
        renderVoiceControls();
        return;
      }
      if (eventType === 'transcript' || eventType === 'utterance') {
        const text = String(ev.text || ev.transcript || ev.message || '').trim();
        if (text) {
          state.voiceTranscript = text;
          renderVoiceControls();
          if (ev.final !== false) {
            appendFeedItem({
              kind: 'transcript',
              label: ev.speaker || 'Voice',
              detail: text,
              status: 'spoken',
            });
          }
        }
        return;
      }
      if (eventType === 'task_start') {
        if (state.sessionStatus === 'idle' || state.sessionStatus === 'stopped') {
          state.sessionStatus = 'running';
          renderSessionState();
        }
        if (ev.mode && ['guide', 'review', 'drive', 'dry-run'].includes(ev.mode)) {
          state.mode = ev.mode;
          modeSelect.value = state.mode;
          renderModeHint();
          renderPermissions();
        }
        refreshSession().catch(() => {});
        return;
      }
      if (eventType === 'confirm') {
        if (state.sessionStatus === 'idle' || state.sessionStatus === 'stopped') {
          state.sessionStatus = 'running';
          renderSessionState();
        }
        handleTaskStreamEvent('confirm', ev);
        refreshSession().catch(() => {});
        return;
      }
      if (eventType === 'action' || eventType === 'step' || eventType === 'annotation') {
        if (state.sessionStatus === 'idle' || state.sessionStatus === 'stopped') {
          state.sessionStatus = 'running';
          renderSessionState();
          refreshSession().catch(() => {});
        }
        handleTaskStreamEvent(eventType, ev);
        return;
      }
      if (eventType === 'done' || eventType === 'task_done') {
        const summary = String(ev.summary || ev.message || '').trim();
        if (summary) {
          appendFeedItem({
            kind: 'done',
            label: 'Done',
            detail: summary,
            status: 'done',
          });
          sessionFeedback.classList.remove('is-error');
          sessionFeedback.classList.add('is-ok');
          sessionFeedback.textContent = summary;
          refreshRuns().catch(() => {});
        }
        refreshSession().catch(() => {});
        return;
      }
      if (eventType === 'error') {
        const code = String(ev.code || ev.reason || '').toLowerCase();
        const isFatal = (
          code === 'mic_denied'
          || code === 'microphone_denied'
          || code === 'no_stt'
          || code === 'stt_unavailable'
          || code === 'audio_failed'
          || code === 'audio_start_failed'
          || code === 'voice_worker_failed'
          || code === 'fatal'
        );
        if (code === 'mic_denied' || code === 'microphone_denied') {
          state.voiceState = 'mic_denied';
          state.permissions.microphone = 'denied';
          renderPermissions();
        } else if (code === 'no_stt' || code === 'stt_unavailable') {
          state.voiceState = 'no_stt';
        } else if (isFatal) {
          state.voiceState = 'error';
        }
        if (isFatal) {
          state.voiceActive = false;
          state.voiceLevel = 0;
        }
        const msg = sanitizePlainError(ev.error || ev.message, 'Voice session error.');
        state.voiceTranscript = msg;
        renderVoiceControls();
        appendFeedItem({
          kind: 'error',
          label: 'Error',
          detail: msg,
          status: 'error',
        });
        sessionFeedback.classList.remove('is-ok');
        sessionFeedback.classList.add('is-error');
        sessionFeedback.textContent = msg;
        refreshSession().catch(() => {});
      }
    }

    async function openVoiceEventsStream() {
      closeVoiceEventsStream();
      const ef = getEngineFetch();
      if (typeof ef !== 'function') return;
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
      state.voiceController = controller;
      try {
        const res = await ef('/computer/voice/events', {
          method: 'GET',
          headers: { Accept: 'text/event-stream' },
          ...(controller ? { signal: controller.signal } : {}),
        });
        if (!res || !res.ok || !res.body || typeof res.body.getReader !== 'function') return;
        await consumeEventStream(
          res,
          controller,
          handleVoiceStreamEvent,
          (reader) => { state.voiceReader = reader; },
        );
      } catch (err) {
        if (!err || err.name !== 'AbortError') {
          if (state.voiceActive) {
            state.voiceTranscript = sanitizePlainError(err && err.message, 'Voice stream disconnected.');
            renderVoiceControls();
          }
        }
      } finally {
        if (state.voiceController === controller) {
          state.voiceController = null;
          state.voiceReader = null;
        }
      }
    }

    async function startVoiceSession(explicitMode) {
      const targetMode = explicitMode || (state.voiceMode === 'off' ? 'hands-free' : state.voiceMode);
      state.voiceMode = targetMode;
      voiceModeSelect.value = targetMode;
      renderPermissions();

      if (
        state.sessionStatus === 'idle'
        || state.sessionStatus === 'stopped'
        || state.sessionStatus === 'paused'
      ) {
        await invokeComputerResumeBestEffort();
      }

      const res = await safeEngineJson('/computer/voice/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ voice_mode: targetMode, mode: state.mode }),
      });
      if (!res.ok || (res.data && res.data.ok === false)) {
        const rawCode = String(
          (res.data && (res.data.code || res.data.state || res.data.voice_state || res.data.reason)) || '',
        ).toLowerCase();
        if (rawCode.includes('mic') || rawCode.includes('permission') || res.status === 403) {
          state.voiceState = 'mic_denied';
          state.permissions.microphone = 'denied';
          renderPermissions();
        } else if (rawCode.includes('stt') || rawCode.includes('provider')) {
          state.voiceState = 'no_stt';
        } else {
          state.voiceState = 'error';
        }
        state.voiceActive = false;
        state.voiceLevel = 0;
        state.voiceTranscript = sanitizePlainError(
          res.data && (res.data.error || res.data.message),
          state.voiceState === 'mic_denied'
            ? 'Microphone permission denied. Grant Microphone access below.'
            : state.voiceState === 'no_stt'
              ? 'Speech-to-text is unavailable. Configure a local or cloud STT model.'
              : 'Could not start voice listening.',
        );
        renderVoiceControls();
        return false;
      }

      const d = res.data || {};
      state.voiceActive = true;
      const rawStartState = String(
        d.voice_state || d.state || d.status || (targetMode === 'ptt' ? 'ready' : 'listening'),
      ).trim().toLowerCase().replace(/[\s-]+/g, '_');
      state.voiceState = (rawStartState === 'idle' && targetMode === 'ptt')
        ? 'ready'
        : normalizeVoiceState(rawStartState);
      if (state.voiceState === 'off') {
        state.voiceState = targetMode === 'ptt' ? 'ready' : 'listening';
      }
      state.voiceTranscript = d.transcript ? String(d.transcript) : '';
      renderVoiceControls();
      openVoiceEventsStream().catch(() => {});
      return true;
    }

    async function stopVoiceSession() {
      closeVoiceEventsStream();
      state.voiceActive = false;
      state.voicePttPressed = false;
      state.pttHeld = false;
      state.pttSeq += 1;
      state.voiceState = 'off';
      state.voiceLevel = 0;
      renderVoiceControls();
      await safeEngineJson('/computer/voice/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
    }

    async function sendVoicePtt(active) {
      const nextActive = Boolean(active);
      state.pttSeq += 1;
      const seq = state.pttSeq;
      state.pttHeld = nextActive;
      state.voicePttPressed = nextActive;
      renderVoiceControls();
      if (nextActive && !state.voiceActive) {
        const ok = await startVoiceSession('ptt');
        if (!ok) {
          if (seq === state.pttSeq) {
            state.pttHeld = false;
            state.voicePttPressed = false;
            renderVoiceControls();
          }
          return;
        }
        if (!state.pttHeld || seq !== state.pttSeq) {
          state.voicePttPressed = false;
          state.voiceState = state.voiceActive ? 'ready' : 'off';
          renderVoiceControls();
          return;
        }
      }
      if (!nextActive && !state.voiceActive) {
        state.voicePttPressed = false;
        state.voiceState = 'off';
        renderVoiceControls();
        return;
      }
      state.voiceState = nextActive ? 'listening' : 'thinking';
      renderVoiceControls();
      const res = await safeEngineJson('/computer/voice/ptt', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ active: nextActive }),
      });
      if (seq !== state.pttSeq) return;
      if (res.ok && res.data && (res.data.voice_state || res.data.state)) {
        const rawPttState = String(res.data.voice_state || res.data.state).trim().toLowerCase().replace(/[\s-]+/g, '_');
        state.voiceState = (rawPttState === 'idle' && state.voiceActive)
          ? 'ready'
          : normalizeVoiceState(rawPttState);
        renderVoiceControls();
      }
    }

    async function handleVoiceModeChange() {
      const next = voiceModeSelect.value;
      state.voiceMode = ['off', 'hands-free', 'ptt'].includes(next) ? next : 'off';
      renderPermissions();
      renderVoiceControls();
      if (state.voiceMode === 'off') {
        if (state.voiceActive) {
          await stopVoiceSession();
        }
      } else if (state.voiceActive) {
        await startVoiceSession(state.voiceMode);
      }
    }

    async function handleVoiceToggleClick() {
      if (state.voiceMode === 'off') return;
      if (state.voiceMode === 'hands-free') {
        if (state.voiceActive) await stopVoiceSession();
        else await startVoiceSession('hands-free');
      }
    }

    async function handleLocalOnlyToggle() {
      const prev = state.localOnly;
      state.localOnly = !prev;
      renderPrivacyState();
      if (isEngineReady()) {
        const res = await safeEngineJson('/computer/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ local_only: state.localOnly }),
        });
        if (!res.ok || (res.data && res.data.ok === false)) {
          state.localOnly = prev;
          renderPrivacyState();
          sessionFeedback.classList.remove('is-ok');
          sessionFeedback.classList.add('is-error');
          sessionFeedback.textContent = sanitizePlainError(
            res.data && (res.data.error || res.data.message),
            'Could not update Local-Only Privacy Lock.',
          );
        }
      }
    }

    function applyPullChunk(chunk) {
      if (!chunk || typeof chunk !== 'object') return { failed: false };
      if (chunk.error || String(chunk.status || '').toLowerCase() === 'error') {
        const errMsg = sanitizePlainError(
          chunk.error || chunk.message,
          `Failed to download ${state.recommendedModel}.`,
        );
        pullStatus.classList.remove('is-ok');
        pullStatus.classList.add('is-error', 'is-err');
        pullStatus.textContent = errMsg;
        return { failed: true, error: errMsg };
      }
      let pct = null;
      const rawPct = chunk.pct !== undefined ? chunk.pct : chunk.percent;
      if (typeof rawPct === 'number' && Number.isFinite(rawPct)) {
        pct = rawPct;
      } else if (typeof chunk.completed === 'number' && typeof chunk.total === 'number' && chunk.total > 0) {
        pct = (chunk.completed / chunk.total) * 100;
      }
      if (pct !== null) {
        pullProgress.value = Math.max(0, Math.min(100, Math.round(pct)));
      }
      const statusText = chunk.status || chunk.message || '';
      if (statusText) {
        pullStatus.textContent = pct !== null
          ? `${statusText} (${Math.round(pct)}%)`
          : String(statusText);
      }
      return { failed: false };
    }

    async function handleOllamaPull() {
      if (state.pulling) return;
      const ef = getEngineFetch();
      if (typeof ef !== 'function') return;

      state.pulling = true;
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
      state.pullController = controller;
      pullBtn.disabled = true;
      pullCancelBtn.classList.remove('is-hidden');
      progressWrap.classList.remove('is-hidden');
      pullProgress.value = 0;
      pullStatus.classList.remove('is-error', 'is-err', 'is-ok');
      pullStatus.textContent = `Starting download of ${state.recommendedModel}…`;

      try {
        const res = await ef('/computer/ollama/pull', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: state.recommendedModel }),
          ...(controller ? { signal: controller.signal } : {}),
        });
        if (!res || !res.ok) {
          let errPayload = null;
          try { errPayload = await res.json(); } catch {}
          pullStatus.textContent = sanitizePlainError(
            errPayload && (errPayload.error || errPayload.message),
            `Failed to download ${state.recommendedModel}. Ensure Ollama is running.`,
          );
          pullStatus.classList.add('is-error', 'is-err');
          return;
        }

        if (res.body && typeof res.body.getReader === 'function') {
          const reader = res.body.getReader();
          state.pullReader = reader;
          const decoder = new TextDecoder();
          let buffer = '';
          let pullFailed = false;
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            if (controller && controller.signal && controller.signal.aborted) {
              const abortErr = new Error('Aborted');
              abortErr.name = 'AbortError';
              throw abortErr;
            }
            buffer += typeof value === 'string' ? value : decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';
            for (const rawLine of lines) {
              const trimmed = rawLine.trim();
              if (!trimmed) continue;
              const jsonStr = trimmed.startsWith('data:') ? trimmed.slice(5).trim() : trimmed;
              try {
                if (!pullFailed) {
                  const chunkRes = applyPullChunk(JSON.parse(jsonStr));
                  if (chunkRes && chunkRes.failed) {
                    pullFailed = true;
                  }
                }
              } catch {}
            }
          }
          if (controller && controller.signal && controller.signal.aborted) {
            const abortErr = new Error('Aborted');
            abortErr.name = 'AbortError';
            throw abortErr;
          }
          if (buffer.trim() && !pullFailed) {
            const trimmed = buffer.trim();
            const jsonStr = trimmed.startsWith('data:') ? trimmed.slice(5).trim() : trimmed;
            try {
              const chunkRes = applyPullChunk(JSON.parse(jsonStr));
              if (chunkRes && chunkRes.failed) {
                pullFailed = true;
              }
            } catch {}
          }
          if (!pullFailed) {
            pullProgress.value = 100;
            pullStatus.textContent = `${state.recommendedModel} ready.`;
            pullStatus.classList.remove('is-error', 'is-err');
            pullStatus.classList.add('is-ok');
            refreshDoctor().catch(() => {});
          }
        } else {
          const data = await res.json().catch(() => ({}));
          const chunkRes = applyPullChunk(data);
          if (!chunkRes || !chunkRes.failed) {
            pullProgress.value = 100;
            pullStatus.textContent = (data && data.status) || `${state.recommendedModel} ready.`;
            pullStatus.classList.remove('is-error', 'is-err');
            pullStatus.classList.add('is-ok');
            refreshDoctor().catch(() => {});
          }
        }
      } catch (err) {
        if (err && err.name === 'AbortError') {
          pullStatus.textContent = 'Model download cancelled.';
        } else {
          pullStatus.textContent = sanitizePlainError(
            err && err.message,
            'Model download interrupted. Check local Ollama service.',
          );
          pullStatus.classList.add('is-error', 'is-err');
        }
      } finally {
        state.pulling = false;
        state.pullController = null;
        state.pullReader = null;
        pullBtn.disabled = false;
        pullCancelBtn.classList.add('is-hidden');
      }
    }

    function handleOllamaCancel() {
      if (state.pullController) {
        try { state.pullController.abort(); } catch {}
      }
      if (state.pullReader && typeof state.pullReader.cancel === 'function') {
        try { state.pullReader.cancel().catch(() => {}); } catch {}
      }
    }

    async function handleByokTest() {
      const provider = byokProvider.value;
      const apiKey = byokKey.value.trim();
      byokFeedback.classList.remove('is-error', 'is-ok');
      if (!apiKey) {
        byokFeedback.textContent = `Enter an API key for ${PROVIDER_LABELS[provider] || provider} before testing.`;
        byokFeedback.classList.add('is-error');
        return;
      }
      byokTestBtn.disabled = true;
      byokFeedback.textContent = `Testing ${PROVIDER_LABELS[provider] || provider} connection…`;
      const res = await safeEngineJson('/computer/provider/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider, api_key: apiKey }),
      });
      byokTestBtn.disabled = false;
      if (res.ok && (!res.data || res.data.ok !== false)) {
        const latency = res.data && typeof res.data.latency_ms === 'number'
          ? ` (${res.data.latency_ms} ms)`
          : '';
        byokFeedback.textContent = `${PROVIDER_LABELS[provider] || provider} connected${latency}.`;
        byokFeedback.classList.add('is-ok');
      } else {
        byokFeedback.textContent = mapProviderError(provider, res.status, res.data, res.error);
        byokFeedback.classList.add('is-error');
      }
    }

    async function handleWorkWithApps() {
      workAppsBtn.disabled = true;
      workAppsStatus.classList.remove('is-error', 'is-ok');
      workAppsStatus.textContent = 'Reading active app context (read-only)…';
      const res = await safeEngineJson('/computer/work-with-apps', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          read_only: true,
          app_scope: appScopeInput.value.trim() || undefined,
          local_only: state.localOnly,
        }),
      });
      workAppsBtn.disabled = false;
      if (!res.ok || !res.data || res.data.ok === false) {
        workAppsStatus.textContent = sanitizePlainError(
          res.data && (res.data.error || res.data.message),
          'Could not read active app context. Check Screen Recording or Accessibility permissions.',
        );
        workAppsStatus.classList.add('is-error');
        return;
      }
      const d = res.data;
      const appName = d.app_name || d.app || 'Active App';
      const rawText = d.context_text || d.context || d.text || d.summary || d.content || '';
      const formatted = rawText
        ? `[Read-only context from ${appName}]\n${rawText}`
        : `[Read-only context from ${appName}]`;

      if (typeof d.masked_passwords === 'number') state.maskedPasswords += d.masked_passwords;
      else if (typeof d.masked_fields === 'number') state.maskedPasswords += d.masked_fields;
      if (typeof d.scrubbed_secrets === 'number') state.scrubbedSecrets += d.scrubbed_secrets;
      else if (typeof d.redacted_count === 'number') state.scrubbedSecrets += d.redacted_count;
      renderPrivacyState();

      const host = getHost();
      if (typeof host.attachContextToComposer === 'function') {
        host.attachContextToComposer(formatted);
      } else if (typeof window.attachWorkWithAppsContext === 'function') {
        window.attachWorkWithAppsContext(formatted);
      }
      workAppsStatus.textContent = `Attached read-only context from ${appName} to Chat composer (mouse untouched).`;
      workAppsStatus.classList.add('is-ok');
      notifyToast(`Attached read-only context from ${appName}`);
    }

    async function refreshRuns() {
      if (!isEngineReady()) return;
      const res = await safeEngineJson('/computer/runs');
      if (res.ok && res.data) {
        state.runs = Array.isArray(res.data.runs)
          ? res.data.runs
          : (Array.isArray(res.data) ? res.data : []);
        if (res.data.retention && ['off', '24h', '7d'].includes(res.data.retention)) {
          state.retention = res.data.retention;
          retentionSelect.value = state.retention;
        }
        renderRunsList();
      }
    }

    async function loadRunReplay(runId) {
      revokeCurrentFrameUrl();
      state.selectedRunId = runId;
      state.selectedRunSteps = [];
      state.selectedStepIndex = -1;
      replayTitle.textContent = `Loading run ${runId}…`;
      renderRunsList();
      renderReplaySteps();

      const res = await safeEngineJson(`/computer/runs/${encodeURIComponent(runId)}/replay`);
      if (state.selectedRunId !== runId) return;
      if (!res.ok || !res.data) {
        replayTitle.textContent = `Could not load replay for ${runId}`;
        return;
      }
      const data = res.data;
      replayTitle.textContent = data.title
        || data.goal
        || data.metadata?.title
        || data.metadata?.goal
        || data.metadata?.metadata?.title
        || data.metadata?.metadata?.goal
        || `Run ${runId}`;
      state.selectedRunSteps = Array.isArray(data.steps)
        ? data.steps
        : (Array.isArray(data.timeline) ? data.timeline : []);
      if (typeof data.gui_bypass_percent === 'number') {
        state.bypassPercent = data.gui_bypass_percent;
      } else if (data.route_summary && data.route_summary.counts) {
        const pct = computeBypassPercentFromCounts(data.route_summary.counts);
        if (pct !== null) state.bypassPercent = pct;
      }
      if (data.route_tier) {
        state.routeTier = data.route_tier;
      } else if (data.route_summary && data.route_summary.primary_target && data.route_summary.primary_target !== 'none') {
        state.routeTier = data.route_summary.primary_target;
      }
      renderRoutePill();
      renderReplaySteps();
      if (state.selectedRunSteps.length > 0) {
        const firstFrameIdx = state.selectedRunSteps.findIndex((s) => Boolean(resolveFramePath(runId, s)));
        await selectReplayStep(firstFrameIdx >= 0 ? firstFrameIdx : 0);
      }
    }

    async function selectReplayStep(stepIndex) {
      if (stepIndex < 0 || stepIndex >= state.selectedRunSteps.length) return;
      state.selectedStepIndex = stepIndex;
      renderReplaySteps();
      const step = state.selectedRunSteps[stepIndex];
      const framePath = resolveFramePath(state.selectedRunId, step);
      const seq = ++state.frameRequestSeq;

      revokeCurrentFrameUrl();
      if (!framePath) {
        framePlaceholder.textContent = 'No screenshot frame captured for this step.';
        return;
      }
      framePlaceholder.textContent = 'Loading authenticated frame…';
      const ef = getEngineFetch();
      if (typeof ef !== 'function') {
        framePlaceholder.textContent = 'Engine unavailable.';
        return;
      }
      try {
        const res = await ef(framePath);
        if (!res || !res.ok) {
          if (seq === state.frameRequestSeq) {
            framePlaceholder.textContent = 'Frame unavailable or expired.';
          }
          return;
        }
        const blob = await res.blob();
        const objectUrl = URL.createObjectURL(blob);
        if (seq !== state.frameRequestSeq || !state.active) {
          URL.revokeObjectURL(objectUrl);
          return;
        }
        revokeCurrentFrameUrl();
        state.currentFrameUrl = objectUrl;
        frameImg.src = objectUrl;
        frameImg.classList.remove('is-hidden');
        framePlaceholder.classList.add('is-hidden');
      } catch {
        if (seq === state.frameRequestSeq) {
          framePlaceholder.textContent = 'Could not load frame.';
        }
      }
    }

    function closeReplay() {
      state.frameRequestSeq += 1;
      revokeCurrentFrameUrl();
      state.selectedRunId = null;
      state.selectedRunSteps = [];
      state.selectedStepIndex = -1;
      framePlaceholder.textContent =
        'Frames load strictly over authenticated requests with automatic privacy masking.';
      renderRunsList();
      renderReplaySteps();
    }

    async function handleRetentionChange() {
      const prev = state.retention;
      const value = retentionSelect.value;
      state.retention = value;
      storageFeedback.classList.remove('is-error', 'is-ok');
      const res = await safeEngineJson('/computer/retention', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ retention: value }),
      });
      if (res.ok && (!res.data || res.data.ok !== false)) {
        const pruned = res.data && typeof res.data.pruned_count === 'number' ? res.data.pruned_count : 0;
        const suffix = pruned > 0 ? ` Pruned ${pruned} expired recording${pruned === 1 ? '' : 's'}.` : '';
        storageFeedback.textContent = value === 'off'
          ? `Recording retention disabled.${suffix}`
          : `Recording retention updated to ${value}.${suffix}`;
        storageFeedback.classList.add('is-ok');
        if (pruned > 0) {
          refreshRuns().catch(() => {});
        }
      } else {
        state.retention = prev;
        retentionSelect.value = prev;
        storageFeedback.textContent = sanitizePlainError(
          res.data && (res.data.error || res.data.message),
          'Could not update retention policy.',
        );
        storageFeedback.classList.add('is-error');
      }
    }

    async function handleDeleteAllRuns() {
      const host = getHost();
      if (typeof host.askConfirm === 'function') {
        const ok = await host.askConfirm(
          'Delete all saved Computer Use recordings? This cannot be undone.',
          { danger: true, ok: 'Delete All' },
        );
        if (!ok) return;
      }
      storageFeedback.classList.remove('is-error', 'is-ok');
      const res = await safeEngineJson('/computer/runs?all=1', { method: 'DELETE' });
      if (res.ok) {
        closeReplay();
        state.runs = [];
        renderRunsList();
        storageFeedback.textContent = 'All recordings deleted.';
        storageFeedback.classList.add('is-ok');
      } else {
        storageFeedback.textContent = 'Could not delete recordings.';
        storageFeedback.classList.add('is-error');
      }
    }

    async function handleExportDiagnostics() {
      storageFeedback.classList.remove('is-error', 'is-ok');
      exportDiagBtn.disabled = true;
      storageFeedback.textContent = 'Exporting diagnostic bundle…';
      try {
        const host = getHost();
        let tauriExportAttempted = false;
        if (typeof host.invokeTauri === 'function') {
          tauriExportAttempted = true;
          try {
            const bundle = await host.invokeTauri('export_diagnostic_bundle');
            if (bundle) {
              const outPath = typeof bundle === 'string'
                ? bundle
                : (bundle.path || bundle.file || 'diagnostic bundle');
              storageFeedback.textContent = `Diagnostic bundle exported: ${outPath}`;
              storageFeedback.classList.add('is-ok');
              return;
            }
          } catch {}
        }
        const res = await safeEngineJson('/computer/diagnostics');
        if (!res.ok || !res.data) {
          storageFeedback.textContent = 'Could not export diagnostic bundle.';
          storageFeedback.classList.add('is-error');
          return;
        }
        const jsonText = JSON.stringify(res.data, null, 2);
        const isTauriWebview = typeof window !== 'undefined' && Boolean(window.__TAURI__);
        let downloadTriggered = false;
        try {
          if (typeof Blob !== 'undefined'
              && typeof URL !== 'undefined'
              && typeof URL.createObjectURL === 'function') {
            const a = el('a', {
              download: 'praisonai-computer-diagnostics.json',
              className: 'is-hidden',
            });
            if ('download' in a) {
              const blob = new Blob([jsonText], { type: 'application/json' });
              const url = URL.createObjectURL(blob);
              a.setAttribute('href', url);
              document.body.appendChild(a);
              a.click();
              a.remove();
              downloadTriggered = true;
              setTimeout(() => {
                try {
                  if (typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
                    URL.revokeObjectURL(url);
                  }
                } catch {}
              }, 1000);
            }
          }
        } catch {}

        // Tauri WKWebView often silently ignores <a download> on blob: URLs when native
        // export_diagnostic_bundle fails; copy JSON to clipboard as a reliable fallback
        // and report a truthful status instead of claiming a file download succeeded.
        let copied = false;
        if (isTauriWebview || tauriExportAttempted || !downloadTriggered) {
          try {
            if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
              await navigator.clipboard.writeText(jsonText);
              copied = true;
            }
          } catch {}
        }

        if (copied) {
          storageFeedback.textContent = (isTauriWebview || tauriExportAttempted)
            ? 'Native export unavailable — diagnostic JSON copied to clipboard.'
            : 'Diagnostic JSON copied to clipboard (browser download unavailable).';
          storageFeedback.classList.add('is-ok');
          notifyToast('Diagnostic JSON copied to clipboard');
        } else if (downloadTriggered && !isTauriWebview && !tauriExportAttempted) {
          storageFeedback.textContent = 'Diagnostic bundle downloaded (praisonai-computer-diagnostics.json).';
          storageFeedback.classList.add('is-ok');
        } else if (downloadTriggered) {
          storageFeedback.textContent = 'Native export unavailable; attempted browser download (clipboard unavailable).';
          storageFeedback.classList.add('is-ok');
        } else {
          storageFeedback.textContent = 'Could not save or copy diagnostic bundle in this window.';
          storageFeedback.classList.add('is-error');
        }
      } finally {
        exportDiagBtn.disabled = false;
      }
    }

    // ---- Event listeners ----
    modeSelect.addEventListener('change', () => { handleModeChange(); });
    startBtn.addEventListener('click', () => { sendSessionAction('start'); });
    pauseBtn.addEventListener('click', () => {
      sendSessionAction(state.sessionStatus === 'paused' ? 'resume' : 'pause');
    });
    stopBtn.addEventListener('click', () => {
      if (state.taskRunning) handleCancelTask().catch(() => {});
      if (state.voiceActive) stopVoiceSession().catch(() => {});
      sendSessionAction('stop');
    });
    taskRunBtn.addEventListener('click', () => { handleRunTask(); });
    taskCancelBtn.addEventListener('click', () => { handleCancelTask(); });
    taskInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        handleRunTask();
      }
    });
    liveFeedClearBtn.addEventListener('click', () => { clearLiveFeed(); });
    voiceModeSelect.addEventListener('change', () => { handleVoiceModeChange(); });
    voiceToggleBtn.addEventListener('click', () => { handleVoiceToggleClick(); });
    voiceToggleBtn.addEventListener('pointerdown', () => {
      if (state.voiceMode === 'ptt' && !state.voicePttPressed) sendVoicePtt(true);
    });
    voiceToggleBtn.addEventListener('pointerup', () => {
      if (state.voiceMode === 'ptt' && state.voicePttPressed) sendVoicePtt(false);
    });
    voiceToggleBtn.addEventListener('pointerleave', () => {
      if (state.voiceMode === 'ptt' && state.voicePttPressed) sendVoicePtt(false);
    });
    voiceToggleBtn.addEventListener('mousedown', () => {
      if (state.voiceMode === 'ptt' && !state.voicePttPressed) sendVoicePtt(true);
    });
    voiceToggleBtn.addEventListener('mouseup', () => {
      if (state.voiceMode === 'ptt' && state.voicePttPressed) sendVoicePtt(false);
    });
    voiceToggleBtn.addEventListener('keydown', (event) => {
      if (state.voiceMode === 'ptt' && (event.key === ' ' || event.key === 'Enter') && !state.voicePttPressed) {
        event.preventDefault();
        sendVoicePtt(true);
      }
    });
    voiceToggleBtn.addEventListener('keyup', (event) => {
      if (state.voiceMode === 'ptt' && (event.key === ' ' || event.key === 'Enter') && state.voicePttPressed) {
        event.preventDefault();
        sendVoicePtt(false);
      }
    });
    localToggle.addEventListener('click', () => { handleLocalOnlyToggle(); });
    pullBtn.addEventListener('click', () => { handleOllamaPull(); });
    pullCancelBtn.addEventListener('click', () => { handleOllamaCancel(); });
    refreshDoctorBtn.addEventListener('click', () => { refreshDoctor(); });
    byokTestBtn.addEventListener('click', () => { handleByokTest(); });
    workAppsBtn.addEventListener('click', () => { handleWorkWithApps(); });
    mcpBridgeModeSelect.addEventListener('change', () => {
      const next = mcpBridgeModeSelect.value === 'assist' ? 'assist' : 'guide';
      state.mcpBridgeMode = next;
      state.mcpBridgeClients = buildFallbackMcpBridgeClients(next);
      renderMcpBridge();
      refreshMcpBridge().catch(() => {});
    });
    mcpCopyBtn.addEventListener('click', () => { handleCopyMcpConfig(); });
    mcpVerifyBtn.addEventListener('click', () => { handleVerifyMcpBridge(); });
    relaunchBtn.addEventListener('click', () => { handleRelaunch(); });
    relaunchResetBtn.addEventListener('click', () => {
      resetOsPermission(relaunchResetBtn.getAttribute('data-reset-perm') || 'all');
    });
    tccResetBtn.addEventListener('click', () => {
      resetOsPermission(tccResetBtn.getAttribute('data-reset-perm') || 'all');
    });
    waylandDismissBtn.addEventListener('click', () => {
      state.waylandDismissed = true;
      renderPermissions();
    });
    for (const [id, ctrl] of Object.entries(targetControls)) {
      ctrl.radio.addEventListener('change', () => {
        if (ctrl.radio.checked && !ctrl.radio.disabled) {
          state.executionTarget = id;
          state.pendingExecutionTarget = null;
          renderExecutionTargets();
        }
      });
    }
    retentionSelect.addEventListener('change', () => { handleRetentionChange(); });
    deleteRunsBtn.addEventListener('click', () => { handleDeleteAllRuns(); });
    exportDiagBtn.addEventListener('click', () => { handleExportDiagnostics(); });
    runsSearch.addEventListener('input', () => {
      state.runsQuery = runsSearch.value;
      renderRunsList();
    });
    runsRefreshBtn.addEventListener('click', () => { refreshRuns(); });
    replayCloseBtn.addEventListener('click', () => { closeReplay(); });

    function onFocusChange(focused) {
      state.focused = focused;
      syncPollingTimer();
      if (focused && state.active && document.visibilityState !== 'hidden' && isEngineReady()) {
        pollPermissionsNow().catch(() => {});
      }
    }
    function onVisibilityChange() {
      syncPollingTimer();
      if (document.visibilityState === 'visible' && state.active && state.focused && isEngineReady()) {
        pollPermissionsNow().catch(() => {});
      }
    }
    function onBeforeUnload() {
      if (state.pollTimer !== null) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
      if (state.taskController) {
        try { state.taskController.abort(); } catch {}
        state.taskController = null;
      }
      closeVoiceEventsStream();
      revokeCurrentFrameUrl();
    }
    window.addEventListener('focus', () => onFocusChange(true));
    window.addEventListener('blur', () => onFocusChange(false));
    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('beforeunload', onBeforeUnload);

    // Keep panel synchronized with global hotkeys, tray, and floating HUD events.
    if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.listen === 'function') {
      const safeListen = (eventName, handler) => {
        try {
          const p = window.__TAURI__.event.listen(eventName, handler);
          if (p && typeof p.catch === 'function') p.catch(() => {});
        } catch {}
      };
      safeListen('computer-emergency-stop', () => {
        if (state.taskRunning) handleCancelTask().catch(() => {});
        if (state.voiceActive) stopVoiceSession().catch(() => {});
        state.sessionStatus = 'stopped';
        state.sessionId = null;
        renderSessionState();
        sessionFeedback.classList.remove('is-error', 'is-ok');
        sessionFeedback.textContent = 'Session stopped (emergency stop).';
        refreshSession().catch(() => {});
      });
      safeListen('computer-stop', () => {
        if (state.taskRunning) handleCancelTask().catch(() => {});
        if (state.voiceActive) stopVoiceSession().catch(() => {});
        state.sessionStatus = 'stopped';
        state.sessionId = null;
        renderSessionState();
        refreshSession().catch(() => {});
      });
      safeListen('computer-toggle-guide', (event) => {
        const payload = (event && event.payload && typeof event.payload === 'object') ? event.payload : {};
        const prevStatus = state.sessionStatus;
        if (payload.mode && ['guide', 'review', 'drive', 'dry-run'].includes(payload.mode)) {
          state.mode = payload.mode;
          modeSelect.value = state.mode;
          renderModeHint();
          renderPermissions();
        }
        if (payload.state || payload.status) {
          applySessionData(payload);
        }
        const trayAction = payload.action === 'start' || payload.action === 'stop'
          ? payload.action
          : (payload.active === true ? 'start' : (payload.active === false ? 'stop' : null));
        const targetStatus = trayAction === 'start' ? 'running' : (trayAction === 'stop' ? 'stopped' : state.sessionStatus);
        if (trayAction && payload.synced !== true && prevStatus !== targetStatus && isEngineReady()) {
          sendSessionAction(trayAction).catch(() => {});
        } else {
          refreshSession().catch(() => {});
        }
      });
      safeListen('computer-toggle-pause', (event) => {
        const payload = (event && event.payload && typeof event.payload === 'object') ? event.payload : {};
        const prevStatus = state.sessionStatus;
        if (payload.state || payload.status) {
          applySessionData(payload);
        } else if (state.sessionStatus === 'running') {
          state.sessionStatus = 'paused';
          renderSessionState();
        } else if (state.sessionStatus === 'paused') {
          state.sessionStatus = 'running';
          renderSessionState();
        }
        const trayAction = payload.action === 'pause' || payload.action === 'resume'
          ? payload.action
          : (typeof payload.paused === 'boolean'
            ? (payload.paused ? 'pause' : 'resume')
            : (state.sessionStatus === 'paused' ? 'pause' : (state.sessionStatus === 'running' ? 'resume' : null)));
        const targetStatus = trayAction === 'pause' ? 'paused' : (trayAction === 'resume' ? 'running' : state.sessionStatus);
        if (trayAction && payload.synced !== true && prevStatus !== targetStatus && isEngineReady()) {
          sendSessionAction(trayAction).catch(() => {});
        } else {
          refreshSession().catch(() => {});
        }
      });
      safeListen('computer-voice-toggle', (event) => {
        const payload = (event && event.payload && typeof event.payload === 'object') ? event.payload : {};
        const desired = typeof payload.active === 'boolean' ? payload.active : !state.voiceActive;
        if (desired) {
          startVoiceSession(state.voiceMode === 'off' ? 'hands-free' : state.voiceMode).catch(() => {});
        } else {
          stopVoiceSession().catch(() => {});
        }
      });
      safeListen('computer-preempt', (event) => {
        const payload = (event && event.payload && typeof event.payload === 'object') ? event.payload : {};
        if (state.taskController) {
          try { state.taskController.abort(); } catch {}
          state.taskController = null;
        }
        if (state.taskReader && typeof state.taskReader.cancel === 'function') {
          try { state.taskReader.cancel().catch(() => {}); } catch {}
          state.taskReader = null;
        }
        if (state.taskRunning) {
          state.taskRunning = false;
          renderTaskControls();
        }
        state.sessionStatus = 'paused';
        renderSessionState();
        const reasonText = payload.reason ? ` (${sanitizePlainError(payload.reason, '')})` : '';
        const notice = `Preempted by user input — session paused${reasonText}`;
        appendFeedItem({
          kind: 'step',
          label: 'Preempted',
          detail: notice,
          status: 'paused',
        });
        sessionFeedback.classList.remove('is-error', 'is-ok');
        sessionFeedback.textContent = notice;
        refreshSession().catch(() => {});
      });
      safeListen('computer-confirm-decision', () => {
        refreshSession().catch(() => {});
      });
    }

    // Initial passive render (zero network calls until activated)
    renderModeHint();
    renderSessionState();
    renderTaskControls();
    renderVoiceControls();
    renderLiveFeed();
    renderPrivacyState();
    renderRoutePill();
    renderExecutionTargets();
    renderPermissions();
    renderMcpBridge();
    renderRunsList();
    renderReplaySteps();

    function setActive(active) {
      const next = Boolean(active);
      if (state.active === next) {
        if (next && isEngineReady()) syncPollingTimer();
        return;
      }
      state.active = next;
      if (next) {
        if (isEngineReady()) {
          refreshDoctor().catch(() => {});
          refreshSession().catch(() => {});
          pollPermissionsNow().catch(() => {});
          refreshMcpBridge().catch(() => {});
          refreshRuns().catch(() => {});
        }
        syncPollingTimer();
      } else {
        syncPollingTimer();
        revokeCurrentFrameUrl();
      }
    }

    return {
      setActive,
      refreshDoctor,
      refreshMcpBridge,
      verifyMcpBridge: handleVerifyMcpBridge,
      refreshRuns,
      pollPermissionsNow,
      closeReplay,
      revokeCurrentFrameUrl,
      mapProviderError,
      runTask: handleRunTask,
      cancelTask: handleCancelTask,
      clearLiveFeed,
      startVoice: startVoiceSession,
      stopVoice: stopVoiceSession,
      sendVoicePtt,
      getState: () => ({ ...state }),
    };
  }

  function bootstrap() {
    const mount = document.getElementById('view-computer');
    if (!mount) return;
    const panel = createComputerPanel(mount);
    window.__PRAISONAI_COMPUTER_PANEL__ = panel;
    if (!mount.classList.contains('is-hidden')) {
      panel.setActive(true);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootstrap, { once: true });
  } else {
    bootstrap();
  }
})();
