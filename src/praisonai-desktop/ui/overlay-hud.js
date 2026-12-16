'use strict';

/**
 * PraisonAI Computer Use — Floating HUD capsule & target-anchored ConfirmPill.
 *
 * Security invariants:
 * - External script only (zero 'unsafe-inline').
 * - Uses `textContent` ONLY for all dynamic data — NEVER `innerHTML`.
 * - Enforces a mandatory >= 300 ms finite-clamped anti-clickjacking grace timer
 *   before the Allow button becomes armed/clickable; Deny is always enabled.
 * - Hover-to-pause SVG countdown ring auto-denies when timeout_s reaches 0.
 * - Built-in RTL & i18n support (EN, AR, HE, ES, FR, DE, JA, ZH).
 */
(() => {
  const MIN_GRACE_MS = 300;
  const MAX_GRACE_MS = 10000;
  const DEFAULT_TIMEOUT_S = 60;
  const MIN_TIMEOUT_S = 0.05;
  const MAX_TIMEOUT_S = 300;
  const COUNTDOWN_TICK_MS = 50;
  const RING_RADIUS = 11;
  const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

  const RTL_LOCALES = new Set(['ar', 'he', 'fa', 'ur']);

  const LOCALES = {
    en: {
      hudStatus: 'Computer Use active',
      stop: 'Stop',
      confirmTitle: 'Confirm Action',
      deny: 'Deny',
      allow: 'Allow',
      unknownApp: 'Unknown App',
      confirmDefault: 'Confirm requested action',
      paused: 'Paused',
    },
    ar: {
      hudStatus: 'استخدام الكمبيوتر نشط',
      stop: 'إيقاف',
      confirmTitle: 'تأكيد الإجراء',
      deny: 'رفض',
      allow: 'سماح',
      unknownApp: 'تطبيق غير معروف',
      confirmDefault: 'تأكيد الإجراء المطلوب',
      paused: 'متوقف مؤقتًا',
    },
    he: {
      hudStatus: 'שליטה במחשב פעילה',
      stop: 'עצור',
      confirmTitle: 'אשר פעולה',
      deny: 'דחה',
      allow: 'אשר',
      unknownApp: 'אפליקציה לא ידועה',
      confirmDefault: 'אשר את הפעולה המבוקשת',
      paused: 'מושהה',
    },
    es: {
      hudStatus: 'Uso de computadora activo',
      stop: 'Detener',
      confirmTitle: 'Confirmar acción',
      deny: 'Denegar',
      allow: 'Permitir',
      unknownApp: 'App desconocida',
      confirmDefault: 'Confirmar acción solicitada',
      paused: 'En pausa',
    },
    fr: {
      hudStatus: 'Contrôle ordinateur actif',
      stop: 'Arrêter',
      confirmTitle: 'Confirmer l’action',
      deny: 'Refuser',
      allow: 'Autoriser',
      unknownApp: 'Application inconnue',
      confirmDefault: 'Confirmer l’action demandée',
      paused: 'En pause',
    },
    de: {
      hudStatus: 'Computersteuerung aktiv',
      stop: 'Stopp',
      confirmTitle: 'Aktion bestätigen',
      deny: 'Ablehnen',
      allow: 'Erlauben',
      unknownApp: 'Unbekannte App',
      confirmDefault: 'Angeforderte Aktion bestätigen',
      paused: 'Pausiert',
    },
    ja: {
      hudStatus: 'コンピュータ操作が有効',
      stop: '停止',
      confirmTitle: '操作を確認',
      deny: '拒否',
      allow: '許可',
      unknownApp: '不明なアプリ',
      confirmDefault: '要求された操作を確認',
      paused: '一時停止',
    },
    zh: {
      hudStatus: '电脑控制已启用',
      stop: '停止',
      confirmTitle: '确认操作',
      deny: '拒绝',
      allow: '允许',
      unknownApp: '未知应用',
      confirmDefault: '确认请求的操作',
      paused: '已暂停',
    },
  };

  const hudCapsule = document.getElementById('hudCapsule');
  const hudDot = document.getElementById('hudDot');
  const hudStatus = document.getElementById('hudStatus');
  const hudSigil = document.getElementById('hudSigil');
  const hudStop = document.getElementById('hudStop');

  const confirmPill = document.getElementById('confirmPill');
  const confirmTitle = document.getElementById('confirmTitle');
  const confirmApp = document.getElementById('confirmApp');
  const confirmSigil = document.getElementById('confirmSigil');
  const confirmSummary = document.getElementById('confirmSummary');
  const confirmCountdown = document.getElementById('confirmCountdown');
  const confirmCountdownArc = document.getElementById('confirmCountdownArc');
  const confirmCountdownText = document.getElementById('confirmCountdownText');
  const confirmDeny = document.getElementById('confirmDeny');
  const confirmAllow = document.getElementById('confirmAllow');

  let activeActionId = null;
  let graceTimer = null;
  let armed = false;

  let countdownInterval = null;
  let countdownTotalMs = DEFAULT_TIMEOUT_S * 1000;
  let countdownRemainingMs = DEFAULT_TIMEOUT_S * 1000;
  let countdownLastTick = 0;
  let countdownPaused = false;

  let currentLocale = 'en';

  const params = new URLSearchParams(window.location.search || '');
  const isConfirmWindow = params.get('mode') === 'confirm';

  function nowMs() {
    if (window.performance && typeof window.performance.now === 'function') {
      return window.performance.now();
    }
    return Date.now();
  }

  function normalizeLocale(langTag) {
    const raw = String(langTag || 'en').trim().toLowerCase();
    const base = raw.split(/[-_]/)[0];
    return Object.prototype.hasOwnProperty.call(LOCALES, base) ? base : 'en';
  }

  function t(key) {
    const dict = LOCALES[currentLocale] || LOCALES.en;
    return dict[key] || LOCALES.en[key] || '';
  }

  function applyLocale(langTag) {
    const raw = String(langTag || 'en').trim().toLowerCase();
    const base = raw.split(/[-_]/)[0] || 'en';
    currentLocale = normalizeLocale(base);
    const isRtl = RTL_LOCALES.has(base);

    if (document.documentElement) {
      document.documentElement.lang = currentLocale;
      document.documentElement.dir = isRtl ? 'rtl' : 'ltr';
    }
    hudStatus.textContent = t('hudStatus');
    hudStop.textContent = t('stop');
    if (confirmTitle) confirmTitle.textContent = t('confirmTitle');
    confirmDeny.textContent = t('deny');
    confirmAllow.textContent = t('allow');
    return { locale: currentLocale, dir: isRtl ? 'rtl' : 'ltr' };
  }

  function showMode(confirmMode) {
    if (confirmMode) {
      hudCapsule.classList.add('is-hidden');
      confirmPill.classList.remove('is-hidden');
    } else {
      confirmPill.classList.add('is-hidden');
      hudCapsule.classList.remove('is-hidden');
    }
  }

  function updateHud(payload) {
    const data = payload && typeof payload === 'object' ? payload : {};
    const mode = String(data.mode || 'active').toLowerCase();
    hudDot.classList.remove('mode-paused', 'mode-stopped');
    if (mode === 'paused') hudDot.classList.add('mode-paused');
    else if (mode === 'stopped') hudDot.classList.add('mode-stopped');

    hudStatus.textContent = String(data.status || t('hudStatus'));
    if (data.session_sigil) {
      hudSigil.textContent = String(data.session_sigil).slice(0, 12);
    }
  }

  function updateCountdownVisual() {
    const ratio = countdownTotalMs > 0
      ? Math.max(0, Math.min(1, countdownRemainingMs / countdownTotalMs))
      : 0;
    const offset = RING_CIRCUMFERENCE * (1 - ratio);
    if (confirmCountdownArc) {
      confirmCountdownArc.setAttribute('stroke-dasharray', RING_CIRCUMFERENCE.toFixed(2));
      confirmCountdownArc.setAttribute('stroke-dashoffset', offset.toFixed(2));
    }
    if (confirmCountdownText) {
      const secs = Math.max(0, Math.ceil(countdownRemainingMs / 1000));
      confirmCountdownText.textContent = countdownPaused
        ? `${secs}s (${t('paused')})`
        : `${secs}s`;
    }
    if (confirmCountdown) {
      confirmCountdown.classList.toggle('is-paused', countdownPaused);
    }
  }

  function stopCountdown() {
    if (countdownInterval !== null) {
      window.clearInterval(countdownInterval);
      countdownInterval = null;
    }
    countdownPaused = false;
    if (confirmCountdown) {
      confirmCountdown.classList.remove('is-paused');
    }
  }

  function startCountdown(timeoutSeconds) {
    stopCountdown();
    const rawTimeout = Number(timeoutSeconds);
    const clampedSec = Number.isFinite(rawTimeout) && rawTimeout > 0
      ? Math.max(MIN_TIMEOUT_S, Math.min(MAX_TIMEOUT_S, rawTimeout))
      : DEFAULT_TIMEOUT_S;

    countdownTotalMs = clampedSec * 1000;
    countdownRemainingMs = countdownTotalMs;
    countdownLastTick = nowMs();
    countdownPaused = false;
    updateCountdownVisual();

    countdownInterval = window.setInterval(() => {
      const now = nowMs();
      if (!countdownPaused) {
        const delta = Math.max(0, now - countdownLastTick);
        countdownRemainingMs = Math.max(0, countdownRemainingMs - delta);
      }
      countdownLastTick = now;
      updateCountdownVisual();

      if (countdownRemainingMs <= 0 && activeActionId !== null) {
        emitDecision('deny');
      }
    }, COUNTDOWN_TICK_MS);
  }

  function disarmAllow() {
    armed = false;
    if (graceTimer !== null) {
      window.clearTimeout(graceTimer);
      graceTimer = null;
    }
    stopCountdown();
    confirmAllow.disabled = true;
    confirmAllow.dataset.armed = '0';
  }

  function showConfirm(payload) {
    const data = payload && typeof payload === 'object' ? payload : {};
    activeActionId = data.action_id ? String(data.action_id) : null;
    confirmApp.textContent = String(data.target_app || t('unknownApp')).slice(0, 48);
    confirmSigil.textContent = String(data.session_sigil || '----').slice(0, 12);
    confirmSummary.textContent = String(data.summary || t('confirmDefault')).slice(0, 200);

    showMode(true);
    disarmAllow();

    const rawGrace = Number(data.grace_ms);
    const graceMs = Number.isFinite(rawGrace)
      ? Math.max(MIN_GRACE_MS, Math.min(MAX_GRACE_MS, rawGrace))
      : MIN_GRACE_MS;
    graceTimer = window.setTimeout(() => {
      graceTimer = null;
      armed = true;
      confirmAllow.dataset.armed = '1';
      confirmAllow.disabled = false;
    }, graceMs);

    startCountdown(data.timeout_s);
  }

  async function emitDecision(decision) {
    const actionId = activeActionId;
    disarmAllow();
    activeActionId = null;

    const payload = { action_id: actionId, decision };
    if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.emit === 'function') {
      try {
        await window.__TAURI__.event.emit('computer-confirm-decision', payload);
      } catch (_) {}
    }
    if (!isConfirmWindow) {
      showMode(false);
    }
  }

  confirmPill.addEventListener('mouseenter', () => {
    if (countdownInterval !== null) {
      countdownPaused = true;
      updateCountdownVisual();
    }
  });

  confirmPill.addEventListener('mouseleave', () => {
    if (countdownInterval !== null) {
      countdownPaused = false;
      countdownLastTick = nowMs();
      updateCountdownVisual();
    }
  });

  confirmDeny.addEventListener('click', () => {
    emitDecision('deny');
  });

  confirmAllow.addEventListener('click', () => {
    if (!armed || confirmAllow.disabled || confirmAllow.dataset.armed !== '1') {
      return;
    }
    emitDecision('allow');
  });

  hudStop.addEventListener('click', async () => {
    if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.emit === 'function') {
      try {
        await window.__TAURI__.event.emit('computer-overlay-stop', { reason: 'hud_stop' });
      } catch (_) {}
    }
    if (window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === 'function') {
      try {
        await window.__TAURI__.core.invoke('computer_overlay_close');
      } catch (_) {}
    }
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !confirmPill.classList.contains('is-hidden')) {
      emitDecision('deny');
    }
  });

  const detectedLang = params.get('lang') || (window.navigator && window.navigator.language) || 'en';
  applyLocale(detectedLang);
  showMode(isConfirmWindow);

  if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.listen === 'function') {
    window.__TAURI__.event.listen('computer-hud-status', (event) => {
      updateHud(event.payload);
    });
    window.__TAURI__.event.listen('computer-confirm-show', (event) => {
      showConfirm(event.payload);
    });
  }

  window.__PRAISONAI_OVERLAY_HUD__ = {
    MIN_GRACE_MS,
    MAX_GRACE_MS,
    LOCALES,
    updateHud,
    showConfirm,
    isArmed: () => armed,
    isCountdownPaused: () => countdownPaused,
    getRemainingMs: () => countdownRemainingMs,
    setLocale: (lang) => applyLocale(lang),
    getLocale: () => currentLocale,
  };
})();
