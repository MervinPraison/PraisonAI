'use strict';

/**
 * PraisonAI Computer Use — Floating HUD capsule & target-anchored ConfirmPill.
 *
 * Security invariants:
 * - External script only (zero 'unsafe-inline').
 * - Uses `textContent` ONLY for all dynamic data — NEVER `innerHTML`.
 * - Zero inline `style=` attributes or style mutations — pure CSS classes.
 * - Enforces a mandatory >= 300 ms finite-clamped anti-clickjacking grace timer
 *   before the Allow button becomes armed/clickable; Deny is always enabled.
 * - Explicit anti-keyjacking guard: bare Enter and Space NEVER approve ConfirmPill.
 * - Hover-to-pause SVG countdown ring auto-denies when timeout_s reaches 0.
 * - Pull-on-mount (`computer_confirm_pending`) eliminates cold-mount emit_to races.
 * - Built-in RTL & i18n support (EN, AR, HE, ES, FR, DE, JA, ZH).
 */
(() => {
  const MIN_GRACE_MS = 300;
  const MAX_GRACE_MS = 10000;
  const DEFAULT_TIMEOUT_S = 60;
  const MIN_TIMEOUT_S = 0.05;
  const MAX_TIMEOUT_S = 300;
  const COUNTDOWN_TICK_MS = 50;
  const WARN_THRESHOLD_MS = 15000;
  const URGENT_THRESHOLD_MS = 5000;
  const RING_RADIUS = 11;
  const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

  const RTL_LOCALES = new Set(['ar', 'he', 'fa', 'ur']);

  const TRUST_STATES = {
    guide: { color: '#38bdf8', labelKey: 'stateGuide' },
    review: { color: '#6366f1', labelKey: 'stateReview' },
    'dry-run': { color: '#64748b', labelKey: 'stateDryRun' },
    confirm: { color: '#6366f1', labelKey: 'stateConfirm' },
    drive: { color: '#22c55e', labelKey: 'stateDrive' },
    paused: { color: '#f59e0b', labelKey: 'statePaused' },
    stopped: { color: '#ef4444', labelKey: 'stateStopped' },
    listening: { color: '#06b6d4', labelKey: 'stateListening' },
    thinking: { color: '#8b5cf6', labelKey: 'stateThinking' },
    speaking: { color: '#10b981', labelKey: 'stateSpeaking' },
  };

  const TRUST_STATE_CLASSES = Object.keys(TRUST_STATES).map((k) => `state-${k}`);
  const VOICE_TRUST_STATES = new Set(['listening', 'thinking', 'speaking']);

  const LOCALES = {
    en: {
      hudStatus: "Observing · won't click",
      stop: 'Stop',
      pause: 'Pause',
      resume: 'Resume',
      mic: 'Mic',
      micOn: 'Mic On',
      confirmTitle: 'Confirm Action',
      deny: 'Deny (Esc)',
      allow: 'Allow',
      unknownApp: 'Unknown App',
      confirmDefault: 'Confirm requested action',
      paused: 'Paused',
      stateGuide: "Observing · won't click",
      stateReview: 'Review · confirm each click',
      stateDryRun: 'Dry Run · planning only',
      stateConfirm: 'Waiting for approval',
      stateDrive: 'Acting',
      statePaused: 'Paused — you have control',
      stateStopped: 'Stopped',
      stateListening: 'Listening',
      stateThinking: 'Thinking',
      stateSpeaking: 'Speaking',
      privacyMasked: 'Privacy Shield',
      confirmElsewhere: 'Approval on Display {n}',
      reasonDefault: 'Sensitive action',
    },
    ar: {
      hudStatus: 'مراقبة · لن ينقر',
      stop: 'إيقاف',
      pause: 'إيقاف مؤقت',
      resume: 'استئناف',
      mic: 'ميكروفون',
      micOn: 'الميكروفون نشط',
      confirmTitle: 'تأكيد الإجراء',
      deny: 'رفض (Esc)',
      allow: 'سماح',
      unknownApp: 'تطبيق غير معروف',
      confirmDefault: 'تأكيد الإجراء المطلوب',
      paused: 'متوقف مؤقتًا',
      stateGuide: 'مراقبة · لن ينقر',
      stateReview: 'مراجعة · تأكيد كل نقرة',
      stateDryRun: 'تجربة · تخطيط فقط',
      stateConfirm: 'في انتظار الموافقة',
      stateDrive: 'قيد التنفيذ',
      statePaused: 'متوقف مؤقتًا — لديك التحكم',
      stateStopped: 'متوقف',
      stateListening: 'يستمع',
      stateThinking: 'يفكر',
      stateSpeaking: 'يتحدث',
      privacyMasked: 'درع الخصوصية',
      confirmElsewhere: 'الموافقة على الشاشة {n}',
      reasonDefault: 'إجراء حساس',
    },
    he: {
      hudStatus: 'צופה · לא ילחץ',
      stop: 'עצור',
      pause: 'השהה',
      resume: 'המשך',
      mic: 'מיקרופון',
      micOn: 'מיקרופון פעיל',
      confirmTitle: 'אשר פעולה',
      deny: 'דחה (Esc)',
      allow: 'אשר',
      unknownApp: 'אפליקציה לא ידועה',
      confirmDefault: 'אשר את הפעולה המבוקשת',
      paused: 'מושהה',
      stateGuide: 'צופה · לא ילחץ',
      stateReview: 'בדיקה · אישור לכל לחיצה',
      stateDryRun: 'הרצה יבשה · תכנון בלבד',
      stateConfirm: 'ממתין לאישור',
      stateDrive: 'פועל',
      statePaused: 'מושהה — השליטה אצלך',
      stateStopped: 'נעצר',
      stateListening: 'מקשיב',
      stateThinking: 'חושב',
      stateSpeaking: 'מדבר',
      privacyMasked: 'מגן פרטיות',
      confirmElsewhere: 'אישור במסך {n}',
      reasonDefault: 'פעולה רגישה',
    },
    es: {
      hudStatus: 'Observando · no hará clic',
      stop: 'Detener',
      pause: 'Pausar',
      resume: 'Reanudar',
      mic: 'Mic',
      micOn: 'Mic activo',
      confirmTitle: 'Confirmar acción',
      deny: 'Denegar (Esc)',
      allow: 'Permitir',
      unknownApp: 'App desconocida',
      confirmDefault: 'Confirmar acción solicitada',
      paused: 'En pausa',
      stateGuide: 'Observando · no hará clic',
      stateReview: 'Revisión · confirmar clics',
      stateDryRun: 'Simulación · solo plan',
      stateConfirm: 'Esperando aprobación',
      stateDrive: 'Actuando',
      statePaused: 'En pausa — tienes el control',
      stateStopped: 'Detenido',
      stateListening: 'Escuchando',
      stateThinking: 'Pensando',
      stateSpeaking: 'Hablando',
      privacyMasked: 'Escudo de privacidad',
      confirmElsewhere: 'Aprobación en pantalla {n}',
      reasonDefault: 'Acción sensible',
    },
    fr: {
      hudStatus: 'Observation · ne clique pas',
      stop: 'Arrêter',
      pause: 'Pause',
      resume: 'Reprendre',
      mic: 'Micro',
      micOn: 'Micro actif',
      confirmTitle: 'Confirmer l’action',
      deny: 'Refuser (Esc)',
      allow: 'Autoriser',
      unknownApp: 'Application inconnue',
      confirmDefault: 'Confirmer l’action demandée',
      paused: 'En pause',
      stateGuide: 'Observation · ne clique pas',
      stateReview: 'Révision · confirmation requise',
      stateDryRun: 'Simulation · plan uniquement',
      stateConfirm: 'En attente d’approbation',
      stateDrive: 'Action en cours',
      statePaused: 'En pause — vous avez le contrôle',
      stateStopped: 'Arrêté',
      stateListening: 'À l’écoute',
      stateThinking: 'Réflexion',
      stateSpeaking: 'Parle',
      privacyMasked: 'Bouclier de confidentialité',
      confirmElsewhere: 'Approbation sur l’écran {n}',
      reasonDefault: 'Action sensible',
    },
    de: {
      hudStatus: 'Beobachtet · klickt nicht',
      stop: 'Stopp',
      pause: 'Pause',
      resume: 'Fortsetzen',
      mic: 'Mikro',
      micOn: 'Mikro an',
      confirmTitle: 'Aktion bestätigen',
      deny: 'Ablehnen (Esc)',
      allow: 'Erlauben',
      unknownApp: 'Unbekannte App',
      confirmDefault: 'Angeforderte Aktion bestätigen',
      paused: 'Pausiert',
      stateGuide: 'Beobachtet · klickt nicht',
      stateReview: 'Prüfung · jeden Klick bestätigen',
      stateDryRun: 'Testlauf · nur Planung',
      stateConfirm: 'Wartet auf Freigabe',
      stateDrive: 'Handelt',
      statePaused: 'Pausiert — Sie haben die Kontrolle',
      stateStopped: 'Gestoppt',
      stateListening: 'Hört zu',
      stateThinking: 'Denkt nach',
      stateSpeaking: 'Spricht',
      privacyMasked: 'Datenschutzschild',
      confirmElsewhere: 'Freigabe auf Bildschirm {n}',
      reasonDefault: 'Sensible Aktion',
    },
    ja: {
      hudStatus: '観察中 · クリックしません',
      stop: '停止',
      pause: '一時停止',
      resume: '再開',
      mic: 'マイク',
      micOn: 'マイクON',
      confirmTitle: '操作を確認',
      deny: '拒否 (Esc)',
      allow: '許可',
      unknownApp: '不明なアプリ',
      confirmDefault: '要求された操作を確認',
      paused: '一時停止',
      stateGuide: '観察中 · クリックしません',
      stateReview: '確認モード · 操作ごとに承認',
      stateDryRun: 'ドライラン · 計画のみ',
      stateConfirm: '承認待ち',
      stateDrive: '操作中',
      statePaused: '一時停止 — 操作権はあなたにあります',
      stateStopped: '停止済み',
      stateListening: '聞き取り中',
      stateThinking: '思考中',
      stateSpeaking: '発話中',
      privacyMasked: 'プライバシー保護',
      confirmElsewhere: 'ディスプレイ {n} で承認待ち',
      reasonDefault: '重要な操作',
    },
    zh: {
      hudStatus: '观察中 · 不会点击',
      stop: '停止',
      pause: '暂停',
      resume: '继续',
      mic: '麦克风',
      micOn: '麦克风开',
      confirmTitle: '确认操作',
      deny: '拒绝 (Esc)',
      allow: '允许',
      unknownApp: '未知应用',
      confirmDefault: '确认请求的操作',
      paused: '已暂停',
      stateGuide: '观察中 · 不会点击',
      stateReview: '审核 · 每次点击需确认',
      stateDryRun: '预演 · 仅规划',
      stateConfirm: '等待批准',
      stateDrive: '正在执行',
      statePaused: '已暂停 — 控制权在你手中',
      stateStopped: '已停止',
      stateListening: '聆听中',
      stateThinking: '思考中',
      stateSpeaking: '播报中',
      privacyMasked: '隐私保护',
      confirmElsewhere: '请在显示器 {n} 上批准',
      reasonDefault: '敏感操作',
    },
  };

  const hudCapsule = document.getElementById('hudCapsule');
  const hudDot = document.getElementById('hudDot');
  const hudStatus = document.getElementById('hudStatus');
  const hudCaption = document.getElementById('hud-caption');
  const hudPrivacy = document.getElementById('hud-privacy');
  const hudConfirmElsewhere = document.getElementById('hud-confirm-elsewhere');
  const hudSigil = document.getElementById('hudSigil');
  const hudMic = document.getElementById('hud-mic');
  const hudPause = document.getElementById('hud-pause');
  const hudStop = document.getElementById('hudStop');

  const confirmPill = document.getElementById('confirmPill');
  const confirmTitle = document.getElementById('confirmTitle');
  const confirmApp = document.getElementById('confirmApp');
  const confirmSigil = document.getElementById('confirmSigil');
  const confirmSummary = document.getElementById('confirmSummary');
  const confirmReason = document.getElementById('confirm-reason');
  const confirmCountdown = document.getElementById('confirmCountdown');
  const confirmCountdownArc = document.getElementById('confirmCountdownArc');
  const confirmCountdownText = document.getElementById('confirmCountdownText');
  const confirmDeny = document.getElementById('confirmDeny');
  const confirmAllow = document.getElementById('confirmAllow');

  let activeActionId = null;
  let decisionSent = false;
  let graceTimer = null;
  let armed = false;

  let countdownInterval = null;
  let countdownTotalMs = DEFAULT_TIMEOUT_S * 1000;
  let countdownRemainingMs = DEFAULT_TIMEOUT_S * 1000;
  let countdownLastTick = 0;
  let countdownPaused = false;

  let currentLocale = 'en';
  let currentTrustState = 'guide';
  let lastActiveTrustState = 'guide';
  let hudPaused = false;
  let pauseInFlight = false;
  let customHudStatus = null;
  let privacyMasked = false;
  let privacyCustomLabel = null;
  let confirmElsewhereDisplay = null;
  let activeConfirmReason = null;
  let voiceActive = false;
  let voiceCaption = '';
  let captionClearTimer = null;
  let hudEventReceived = false;

  const params = new URLSearchParams(window.location.search || '');
  const isConfirmWindow = params.get('mode') === 'confirm' || window.name === 'computer-confirm';

  function nowMs() {
    if (window.performance && typeof window.performance.now === 'function') {
      return window.performance.now();
    }
    return Date.now();
  }

  function clampGraceMs(rawGrace) {
    const parsed = Number(rawGrace);
    return Number.isFinite(parsed)
      ? Math.max(MIN_GRACE_MS, Math.min(MAX_GRACE_MS, parsed))
      : MIN_GRACE_MS;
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

  function normalizeTrustState(rawState) {
    const s = String(rawState || '').trim().toLowerCase();
    if (s === 'guide' || s === 'observing') return 'guide';
    if (s === 'review') return 'review';
    if (s === 'dry-run' || s === 'dry_run' || s === 'dryrun') return 'dry-run';
    if (s === 'confirm' || s === 'waiting') return 'confirm';
    if (s === 'drive' || s === 'acting' || s === 'active' || s === 'running') return 'drive';
    if (s === 'paused') return 'paused';
    if (s === 'stopped') return 'stopped';
    if (s === 'listening') return 'listening';
    if (s === 'thinking') return 'thinking';
    if (s === 'speaking') return 'speaking';
    return 'guide';
  }

  function trustStateLabel(state) {
    const meta = TRUST_STATES[state];
    return meta ? t(meta.labelKey) : t('hudStatus');
  }

  function renderHudControls() {
    if (hudCapsule) {
      hudCapsule.classList.remove(...TRUST_STATE_CLASSES);
      hudCapsule.classList.add(`state-${currentTrustState}`);
      hudCapsule.dataset.trustState = currentTrustState;
    }
    if (hudDot) {
      hudDot.classList.remove(...TRUST_STATE_CLASSES, 'mode-paused', 'mode-stopped');
      hudDot.classList.add(`state-${currentTrustState}`);
      if (currentTrustState === 'paused') hudDot.classList.add('mode-paused');
      else if (currentTrustState === 'stopped') hudDot.classList.add('mode-stopped');
    }
    if (hudStatus) {
      hudStatus.textContent = customHudStatus || trustStateLabel(currentTrustState);
    }
    if (hudCaption) {
      if (voiceCaption) {
        hudCaption.textContent = voiceCaption;
        hudCaption.classList.remove('is-hidden');
      } else {
        hudCaption.textContent = '';
        hudCaption.classList.add('is-hidden');
      }
    }
    if (hudMic) {
      hudMic.textContent = voiceActive ? t('micOn') : t('mic');
      hudMic.setAttribute('aria-pressed', voiceActive ? 'true' : 'false');
      hudMic.classList.toggle('is-active', voiceActive);
    }
    if (hudPause) {
      hudPause.textContent = hudPaused ? t('resume') : t('pause');
      hudPause.setAttribute('aria-pressed', hudPaused ? 'true' : 'false');
      hudPause.classList.toggle('is-paused', hudPaused);
    }
    if (hudPrivacy) {
      if (privacyMasked) {
        hudPrivacy.textContent = privacyCustomLabel || t('privacyMasked');
        hudPrivacy.classList.remove('is-hidden');
      } else {
        hudPrivacy.classList.add('is-hidden');
      }
    }
    if (hudConfirmElsewhere) {
      if (confirmElsewhereDisplay !== null) {
        hudConfirmElsewhere.textContent = t('confirmElsewhere').replace(
          '{n}',
          String(confirmElsewhereDisplay).slice(0, 16),
        );
        hudConfirmElsewhere.classList.remove('is-hidden');
      } else {
        hudConfirmElsewhere.classList.add('is-hidden');
      }
    }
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
    hudStop.textContent = t('stop');
    if (confirmTitle) confirmTitle.textContent = t('confirmTitle');
    confirmDeny.textContent = t('deny');
    confirmAllow.textContent = t('allow');
    if (confirmReason && activeConfirmReason === null && !confirmReason.classList.contains('is-hidden')) {
      confirmReason.textContent = t('reasonDefault');
    }
    renderHudControls();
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

  function resolveConfirmElsewhere(data) {
    if (data.confirm_elsewhere_display !== undefined && data.confirm_elsewhere_display !== null && data.confirm_elsewhere_display !== false && String(data.confirm_elsewhere_display) !== '') {
      return String(data.confirm_elsewhere_display);
    }
    if (data.confirm_elsewhere === true && data.confirm_display !== undefined && data.confirm_display !== null && String(data.confirm_display) !== '') {
      return String(data.confirm_display);
    }
    if (data.confirm_on_other_display === true && data.confirm_display !== undefined && data.confirm_display !== null && String(data.confirm_display) !== '') {
      return String(data.confirm_display);
    }
    if (
      data.confirm_elsewhere !== undefined &&
      data.confirm_elsewhere !== null &&
      data.confirm_elsewhere !== false &&
      data.confirm_elsewhere !== true &&
      String(data.confirm_elsewhere) !== ''
    ) {
      return String(data.confirm_elsewhere);
    }
    return null;
  }

  function updateHud(payload) {
    const data = payload && typeof payload === 'object' ? payload : {};
    const rawState = data.trust_state !== undefined
      ? data.trust_state
      : (data.state !== undefined ? data.state : (data.mode !== undefined ? data.mode : 'drive'));
    currentTrustState = normalizeTrustState(rawState);
    if (currentTrustState !== 'paused' && currentTrustState !== 'stopped' && !VOICE_TRUST_STATES.has(currentTrustState)) {
      lastActiveTrustState = currentTrustState;
    }
    hudPaused = typeof data.paused === 'boolean' ? data.paused : currentTrustState === 'paused';
    if (hudPaused) {
      currentTrustState = 'paused';
    }
    const rawStatusMsg = data.status !== undefined && data.status !== null && String(data.status) !== ''
      ? data.status
      : (data.status_message !== undefined && data.status_message !== null && String(data.status_message) !== ''
        ? data.status_message
        : (data.message !== undefined && data.message !== null && String(data.message) !== '' ? data.message : null));
    customHudStatus = rawStatusMsg !== null ? String(rawStatusMsg) : null;
    if (hudStatus) {
      hudStatus.classList.remove('is-error');
    }
    if (hudCapsule) {
      hudCapsule.classList.remove('has-error');
      delete hudCapsule.dataset.lastError;
    }

    privacyMasked = data.privacy_masked === true;
    privacyCustomLabel = typeof data.privacy_label === 'string' && data.privacy_label.trim()
      ? data.privacy_label.trim().slice(0, 40)
      : null;

    confirmElsewhereDisplay = resolveConfirmElsewhere(data);

    if (data.session_sigil) {
      hudSigil.textContent = String(data.session_sigil).slice(0, 12);
    }
    if (typeof data.voice_active === 'boolean') {
      voiceActive = data.voice_active;
    } else if (VOICE_TRUST_STATES.has(currentTrustState)) {
      voiceActive = true;
    }
    if (typeof data.caption === 'string') {
      voiceCaption = data.caption.trim().slice(0, 80);
    } else if (typeof data.transcript === 'string') {
      voiceCaption = data.transcript.trim().slice(0, 80);
    }
    renderHudControls();
  }

  function updateVoiceCaption(payload) {
    if (captionClearTimer !== null) {
      window.clearTimeout(captionClearTimer);
      captionClearTimer = null;
    }
    const text = typeof payload === 'string'
      ? payload
      : (payload && typeof payload === 'object'
        ? String(payload.text || payload.transcript || payload.caption || payload.label || '')
        : '');
    voiceCaption = text.trim().slice(0, 80);
    renderHudControls();
    if (payload && typeof payload === 'object' && payload.ttl_ms !== undefined) {
      const ttl = Number(payload.ttl_ms);
      if (Number.isFinite(ttl) && ttl > 0 && voiceCaption) {
        captionClearTimer = window.setTimeout(() => {
          captionClearTimer = null;
          voiceCaption = '';
          renderHudControls();
        }, Math.min(30000, Math.max(300, ttl)));
      }
    }
  }

  function updateVoiceState(payload) {
    const data = payload && typeof payload === 'object' ? payload : {};
    const rawVoice = String(data.voice_state || data.state || data.status || '').trim().toLowerCase();
    if (typeof data.active === 'boolean') {
      voiceActive = data.active;
    } else if (rawVoice === 'listening' || rawVoice === 'thinking' || rawVoice === 'speaking' || rawVoice === 'active' || rawVoice === 'ready') {
      voiceActive = true;
    } else if (rawVoice === 'off' || rawVoice === 'idle' || rawVoice === 'stopped' || rawVoice === 'mic_denied' || rawVoice === 'no_stt') {
      voiceActive = false;
    }

    if (!hudPaused) {
      if (rawVoice === 'listening' || rawVoice === 'thinking' || rawVoice === 'speaking') {
        currentTrustState = rawVoice;
        customHudStatus = null;
      } else if ((rawVoice === 'off' || rawVoice === 'idle') && VOICE_TRUST_STATES.has(currentTrustState)) {
        currentTrustState = lastActiveTrustState;
        customHudStatus = null;
      }
    }

    if (data.caption !== undefined || data.transcript !== undefined || data.text !== undefined) {
      updateVoiceCaption(data.caption !== undefined ? data.caption : (data.transcript !== undefined ? data.transcript : data.text));
      return;
    }
    renderHudControls();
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
      const isUrgent = countdownRemainingMs <= URGENT_THRESHOLD_MS;
      const isWarn = !isUrgent && countdownRemainingMs <= WARN_THRESHOLD_MS;
      confirmCountdown.classList.toggle('is-paused', countdownPaused);
      confirmCountdown.classList.toggle('is-warn', isWarn);
      confirmCountdown.classList.toggle('is-urgent', isUrgent);
    }
  }

  function stopCountdown() {
    if (countdownInterval !== null) {
      window.clearInterval(countdownInterval);
      countdownInterval = null;
    }
    countdownPaused = false;
    if (confirmCountdown) {
      confirmCountdown.classList.remove('is-paused', 'is-warn', 'is-urgent');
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
        emitDecision('deny', 'timeout');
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
    confirmAllow.classList.remove('is-arming');
  }

  function clearConfirm() {
    disarmAllow();
    activeActionId = null;
    decisionSent = false;
    if (confirmDeny) {
      confirmDeny.disabled = false;
    }
    if (!isConfirmWindow) {
      showMode(false);
    }
  }

  function showConfirm(payload) {
    const data = payload && typeof payload === 'object' ? payload : {};
    activeActionId = data.action_id ? String(data.action_id) : null;
    decisionSent = false;
    if (confirmDeny) {
      confirmDeny.disabled = false;
    }
    confirmApp.textContent = String(data.target_app || t('unknownApp')).slice(0, 48);
    confirmSigil.textContent = String(data.session_sigil || '----').slice(0, 12);
    const summaryText = String(data.summary || t('confirmDefault')).slice(0, 200);
    confirmSummary.textContent = summaryText;

    if (confirmReason) {
      if (data.reason === false) {
        activeConfirmReason = null;
        confirmReason.classList.add('is-hidden');
      } else {
        const rawReason = typeof data.reason === 'string' && data.reason.trim()
          ? data.reason.trim()
          : (typeof data.why === 'string' && data.why.trim() ? data.why.trim() : '');
        const normalizedSummary = summaryText.trim().toLowerCase();
        if (rawReason && rawReason.toLowerCase() === normalizedSummary) {
          activeConfirmReason = null;
          confirmReason.textContent = '';
          confirmReason.classList.add('is-hidden');
        } else {
          activeConfirmReason = rawReason ? rawReason.slice(0, 96) : null;
          confirmReason.textContent = activeConfirmReason || t('reasonDefault');
          confirmReason.classList.remove('is-hidden');
        }
      }
    }

    showMode(true);
    disarmAllow();
    confirmAllow.classList.add('is-arming');

    const graceMs = clampGraceMs(data.grace_ms);
    graceTimer = window.setTimeout(() => {
      graceTimer = null;
      armed = true;
      confirmAllow.dataset.armed = '1';
      confirmAllow.disabled = false;
      confirmAllow.classList.remove('is-arming');
    }, graceMs);

    startCountdown(data.timeout_s);
  }

  async function emitDecision(decision, reason) {
    const actionId = activeActionId;
    if (!actionId || decisionSent) {
      return;
    }
    decisionSent = true;
    disarmAllow();
    if (confirmDeny) {
      confirmDeny.disabled = true;
    }
    activeActionId = null;

    const approved = decision === 'allow';
    const resolvedReason = reason || (approved ? 'user_allow' : 'user_deny');
    const hasInvoke = Boolean(
      window.__TAURI__ &&
      window.__TAURI__.core &&
      typeof window.__TAURI__.core.invoke === 'function',
    );
    const hasEmit = Boolean(
      window.__TAURI__ &&
      window.__TAURI__.event &&
      typeof window.__TAURI__.event.emit === 'function',
    );

    if (hasInvoke) {
      try {
        await window.__TAURI__.core.invoke('computer_confirm_respond', {
          actionId,
          approved,
          reason: resolvedReason,
        });
      } catch (_) {}
    }

    if (hasEmit) {
      try {
        await window.__TAURI__.event.emit('computer-confirm-decision', {
          action_id: actionId,
          decision,
        });
      } catch (_) {}
    }

    if (!isConfirmWindow) {
      showMode(false);
    }
  }

  async function pullCurrentHudState() {
    if (isConfirmWindow) return null;
    if (
      !window.__TAURI__ ||
      !window.__TAURI__.core ||
      typeof window.__TAURI__.core.invoke !== 'function'
    ) {
      return null;
    }
    try {
      const current = await window.__TAURI__.core.invoke('computer_hud_current_state');
      if (
        !hudEventReceived &&
        current &&
        typeof current === 'object' &&
        (current.trust_state !== undefined ||
          current.state !== undefined ||
          current.mode !== undefined ||
          current.status !== undefined ||
          current.session_sigil !== undefined ||
          current.voice_state !== undefined ||
          current.caption !== undefined)
      ) {
        updateHud(current);
        if (current.voice_state !== undefined) {
          updateVoiceState(current);
        }
        return current;
      }
    } catch (_) {}
    return null;
  }

  async function pullPendingConfirm() {
    if (!isConfirmWindow) return null;
    if (
      !window.__TAURI__ ||
      !window.__TAURI__.core ||
      typeof window.__TAURI__.core.invoke !== 'function'
    ) {
      return null;
    }
    try {
      const pending = await window.__TAURI__.core.invoke('computer_confirm_pending');
      if (pending && typeof pending === 'object' && pending.action_id && activeActionId === null) {
        showConfirm(pending);
        return pending;
      }
    } catch (_) {}
    return null;
  }

  function isBlockedConfirmKey(event) {
    if (!event) return false;
    const key = event.key;
    return key === 'Enter' || key === ' ' || key === 'Spacebar' || event.code === 'Space';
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
    emitDecision('deny', 'user_deny');
  });

  confirmAllow.addEventListener('keydown', (event) => {
    if (isBlockedConfirmKey(event)) {
      event.preventDefault();
      event.stopPropagation();
    }
  });

  confirmAllow.addEventListener('click', () => {
    if (!armed || confirmAllow.disabled || confirmAllow.dataset.armed !== '1') {
      return;
    }
    emitDecision('allow', 'user_allow');
  });

  if (hudMic) {
    hudMic.addEventListener('click', async () => {
      const nextActive = !voiceActive;
      let handledByInvoke = false;
      if (window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === 'function') {
        try {
          const res = await window.__TAURI__.core.invoke('computer_voice_toggle', { active: nextActive });
          handledByInvoke = true;
          if (res && typeof res === 'object') {
            updateVoiceState(res);
          } else {
            updateVoiceState({ active: nextActive, voice_state: nextActive ? 'listening' : 'off' });
          }
        } catch (_) {}
      }
      if (!handledByInvoke) {
        updateVoiceState({ active: nextActive, voice_state: nextActive ? 'listening' : 'off' });
        if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.emit === 'function') {
          try {
            await window.__TAURI__.event.emit('computer-voice-toggle', {
              source: 'hud',
              active: voiceActive,
            });
          } catch (_) {}
        }
      }
    });
  }

  if (hudPause) {
    hudPause.addEventListener('click', async () => {
      if (pauseInFlight || hudPause.disabled) {
        return;
      }
      const nextPaused = !hudPaused;
      const eventName = nextPaused ? 'computer-hud-pause' : 'computer-hud-resume';
      const cmdName = nextPaused ? 'computer_hud_pause' : 'computer_hud_resume';
      const payload = { reason: nextPaused ? 'hud_pause' : 'hud_resume' };

      pauseInFlight = true;
      hudPause.disabled = true;
      hudPause.setAttribute('aria-busy', 'true');

      try {
        const hasInvoke = Boolean(
          window.__TAURI__ &&
          window.__TAURI__.core &&
          typeof window.__TAURI__.core.invoke === 'function',
        );
        if (!hasInvoke) {
          throw new Error('Pause/resume command unavailable');
        }
        const res = await window.__TAURI__.core.invoke(cmdName);
        if (res && typeof res === 'object' && res.ok === false) {
          throw new Error(String(res.error || res.message || `${cmdName} failed`));
        }

        hudPaused = nextPaused;
        customHudStatus = null;
        currentTrustState = nextPaused ? 'paused' : lastActiveTrustState;
        if (hudStatus) {
          hudStatus.classList.remove('is-error');
        }
        if (hudCapsule) {
          hudCapsule.classList.remove('has-error');
          delete hudCapsule.dataset.lastError;
        }
        renderHudControls();

        if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.emit === 'function') {
          try {
            await window.__TAURI__.event.emit(eventName, payload);
          } catch (_) {}
        }
      } catch (err) {
        const errMsg = err && err.message ? String(err.message) : String(err || 'Command failed');
        const actionLabel = nextPaused ? t('pause') : t('resume');
        if (hudStatus) {
          hudStatus.textContent = `${actionLabel} failed: ${errMsg}`.slice(0, 120);
          hudStatus.classList.add('is-error');
        }
        if (hudCapsule) {
          hudCapsule.classList.add('has-error');
          hudCapsule.dataset.lastError = errMsg.slice(0, 120);
        }
      } finally {
        pauseInFlight = false;
        hudPause.disabled = false;
        hudPause.removeAttribute('aria-busy');
      }
    });
  }

  hudStop.addEventListener('click', async () => {
    let emergencyStopped = false;
    if (window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === 'function') {
      try {
        await window.__TAURI__.core.invoke('computer_emergency_stop', { reason: 'hud_stop' });
        emergencyStopped = true;
      } catch (_) {}
    }
    if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.emit === 'function') {
      try {
        await window.__TAURI__.event.emit('computer-overlay-stop', { reason: 'hud_stop' });
      } catch (_) {}
    }
    if (!emergencyStopped && window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === 'function') {
      try {
        await window.__TAURI__.core.invoke('computer_overlay_close');
      } catch (_) {}
    }
  });

  // Capture-phase keydown handler ensures bare Enter / Space NEVER approve ConfirmPill
  // (even when the Allow button is focused and armed), while Escape denies cleanly.
  document.addEventListener('keydown', (event) => {
    if (confirmPill.classList.contains('is-hidden')) {
      return;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      emitDecision('deny', 'escape_key');
      return;
    }
    if (isBlockedConfirmKey(event)) {
      event.preventDefault();
      event.stopPropagation();
    }
  }, true);

  const detectedLang = params.get('lang') || (window.navigator && window.navigator.language) || 'en';
  applyLocale(detectedLang);
  showMode(isConfirmWindow);

  if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.listen === 'function') {
    const safeListen = (name, cb) => {
      try {
        const p = window.__TAURI__.event.listen(name, cb);
        if (p && typeof p.catch === 'function') p.catch(() => {});
      } catch (_) {}
    };
    safeListen('computer-hud-status', (event) => {
      hudEventReceived = true;
      updateHud(event.payload);
    });
    safeListen('computer-hud-state', (event) => {
      hudEventReceived = true;
      updateHud(event.payload);
    });
    safeListen('computer-overlay-state', (event) => {
      hudEventReceived = true;
      updateHud(event.payload);
    });
    safeListen('computer-voice-state', (event) => {
      updateVoiceState(event.payload);
    });
    safeListen('computer-voice-transcript', (event) => {
      updateVoiceCaption(event.payload);
    });
    safeListen('computer-confirm-show', (event) => {
      showConfirm(event.payload);
    });
    safeListen('computer-confirm-reset', () => {
      clearConfirm();
    });
  }

  // Pull-on-mount to eliminate cold-mount emit_to races for HUD & ConfirmPill.
  const hudStateReady = pullCurrentHudState();
  const pendingReady = pullPendingConfirm();

  window.__PRAISONAI_OVERLAY_HUD__ = {
    MIN_GRACE_MS,
    MAX_GRACE_MS,
    TRUST_STATES,
    LOCALES,
    clampGraceMs,
    updateHud,
    updateVoiceState,
    updateVoiceCaption,
    showConfirm,
    clearConfirm,
    pullCurrentHudState,
    pullPendingConfirm,
    hudStateReady,
    pendingReady,
    isArmed: () => armed,
    isPaused: () => hudPaused,
    isVoiceActive: () => voiceActive,
    getCaption: () => voiceCaption,
    getTrustState: () => currentTrustState,
    isCountdownPaused: () => countdownPaused,
    isCountdownRunning: () => countdownInterval !== null,
    getRemainingMs: () => countdownRemainingMs,
    setLocale: (lang) => applyLocale(lang),
    getLocale: () => currentLocale,
  };
})();
