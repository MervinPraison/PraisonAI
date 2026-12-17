'use strict';

/**
 * PraisonAI Computer Use — Full-screen click-through Canvas2D overlay.
 *
 * Security & performance invariants:
 * - External script only (zero 'unsafe-inline').
 * - Renders exclusively via Canvas2D APIs (zero innerHTML / DOM injection).
 * - Zero inline `style=` attributes or style mutations.
 * - Authenticated WebSocket handshake sends `{"type":"auth","token":...}`
 *   as the mandatory first frame (never places tokens in query strings).
 * - Mirrors document RTL direction into `ctx.direction` for bidirectional labels.
 * - Frame-rate-independent dt-normalized cursor damping (1 - Math.exp(-18 * dt))
 *   with complete idle rAF stop once cursor converges and annotations are empty.
 * - Per-display filtering via ?display_id=... or init payload.
 * - 4-state visual trust perimeter border (guide / confirm / drive / paused).
 */
(() => {
  const canvas = document.getElementById('canvas');
  const ctx = canvas ? canvas.getContext('2d') : null;

  const DEFAULT_TTL_MS = 2600;
  const MAX_ANNOTATIONS = 64;
  const CURSOR_DAMPING_RATE = 18;
  const MAX_DT_SECONDS = 0.1;
  const CURSOR_CONVERGE_EPSILON = 0.25;
  const RTL_LOCALES = new Set(['ar', 'he', 'fa', 'ur']);

  const TRUST_STATE_COLORS = {
    guide: '#38bdf8',
    review: '#6366f1',
    confirm: '#6366f1',
    drive: '#22c55e',
    paused: '#f59e0b',
    'dry-run': '#64748b',
  };

  const annotations = [];
  const cursor = {
    visible: false,
    x: 500,
    y: 500,
    targetX: 500,
    targetY: 500,
    label: '',
    color: '#60a5fa',
  };

  const params = new URLSearchParams(window.location.search || '');
  const initialDisplayParam = params.get('display_id');
  let myDisplayId = initialDisplayParam !== null && initialDisplayParam !== ''
    ? String(initialDisplayParam)
    : null;

  const initialTrustParam = params.get('trust_state') || params.get('state') || params.get('mode');
  let trustState = initialTrustParam ? normalizeTrustState(initialTrustParam) : 'idle';
  let canvasStateReceivedFromEvent = false;
  let ws = null;
  let wsAuthenticated = false;
  let rafId = null;
  let lastFrameTime = null;

  function initDirection() {
    if (!document.documentElement) return 'ltr';
    if (document.documentElement.dir === 'rtl' || document.documentElement.dir === 'ltr') {
      return document.documentElement.dir;
    }
    const lang = String((window.navigator && window.navigator.language) || 'en')
      .trim()
      .toLowerCase()
      .split(/[-_]/)[0];
    const dir = RTL_LOCALES.has(lang) ? 'rtl' : 'ltr';
    document.documentElement.dir = dir;
    return dir;
  }

  function syncCanvasDirection() {
    const dir = document.documentElement && document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr';
    if (ctx) {
      ctx.direction = dir;
    }
    return dir;
  }

  function isReducedMotion() {
    try {
      return Boolean(
        window.matchMedia &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches,
      );
    } catch (_) {
      return false;
    }
  }

  function normalizeTrustState(raw) {
    const s = String(raw || '').trim().toLowerCase();
    if (s === 'guide' || s === 'observing') return 'guide';
    if (s === 'review') return 'review';
    if (s === 'confirm' || s === 'waiting') return 'confirm';
    if (s === 'drive' || s === 'acting' || s === 'active' || s === 'running') return 'drive';
    if (s === 'paused') return 'paused';
    if (s === 'dry-run' || s === 'dry_run' || s === 'dryrun') return 'dry-run';
    return 'idle';
  }

  function setTrustState(raw) {
    const next = normalizeTrustState(raw);
    if (next !== trustState) {
      trustState = next;
      ensureLoop();
    }
    return trustState;
  }

  function setDisplayId(displayId) {
    myDisplayId = displayId !== undefined && displayId !== null && String(displayId) !== ''
      ? String(displayId)
      : null;
    return myDisplayId;
  }

  function matchesDisplay(msg) {
    if (myDisplayId === null) return true;
    if (!msg || typeof msg !== 'object') return true;
    if (msg.display_id === undefined || msg.display_id === null || String(msg.display_id) === '') {
      return true;
    }
    return String(msg.display_id) === myDisplayId;
  }

  function norm1000ToPx(nx, ny, width, height) {
    const cx = Math.max(0, Math.min(1000, Number(nx) || 0));
    const cy = Math.max(0, Math.min(1000, Number(ny) || 0));
    return {
      x: (cx / 1000) * width,
      y: (cy / 1000) * height,
    };
  }

  /**
   * Evaluate a centripetal Catmull-Rom spline (alpha = 0.5) over control points
   * `[{x, y}, ...]` to produce smooth ink strokes without cusps or loops.
   */
  function catmullRomPoints(pts, segmentsPerSpan = 12) {
    if (!Array.isArray(pts) || pts.length < 2) {
      return Array.isArray(pts) ? pts.slice() : [];
    }
    const alpha = 0.5;
    const extended = [pts[0], ...pts, pts[pts.length - 1]];
    const out = [];

    function knot(ti, a, b) {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.hypot(dx, dy);
      return ti + Math.pow(Math.max(dist, 1e-4), alpha);
    }

    function lerpPt(a, b, t0, t1, t) {
      const denom = t1 - t0;
      if (Math.abs(denom) < 1e-6) return { x: a.x, y: a.y };
      const u = (t - t0) / denom;
      return {
        x: a.x + (b.x - a.x) * u,
        y: a.y + (b.y - a.y) * u,
      };
    }

    for (let i = 0; i < extended.length - 3; i += 1) {
      const p0 = extended[i];
      const p1 = extended[i + 1];
      const p2 = extended[i + 2];
      const p3 = extended[i + 3];
      const t0 = 0;
      const t1 = knot(t0, p0, p1);
      const t2 = knot(t1, p1, p2);
      const t3 = knot(t2, p2, p3);

      for (let s = 0; s < segmentsPerSpan; s += 1) {
        const t = t1 + ((t2 - t1) * s) / segmentsPerSpan;
        const a1 = lerpPt(p0, p1, t0, t1, t);
        const a2 = lerpPt(p1, p2, t1, t2, t);
        const a3 = lerpPt(p2, p3, t2, t3, t);
        const b1 = lerpPt(a1, a2, t0, t2, t);
        const b2 = lerpPt(a2, a3, t1, t3, t);
        out.push(lerpPt(b1, b2, t1, t2, t));
      }
    }
    out.push(pts[pts.length - 1]);
    return out;
  }

  function resize() {
    if (!canvas || !ctx) return;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const width = window.innerWidth;
    const height = window.innerHeight;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    syncCanvasDirection();
    if (trustState !== 'idle' || annotations.length > 0 || cursor.visible) {
      ensureLoop();
    }
  }

  function pushAnnotation(item) {
    annotations.push(item);
    if (annotations.length > MAX_ANNOTATIONS) {
      annotations.splice(0, annotations.length - MAX_ANNOTATIONS);
    }
    ensureLoop();
  }

  function clear(annotationId) {
    if (annotationId !== undefined && annotationId !== null && String(annotationId) !== '') {
      const target = String(annotationId);
      for (let i = annotations.length - 1; i >= 0; i -= 1) {
        if (annotations[i].id === target) {
          annotations.splice(i, 1);
        }
      }
      ensureLoop();
      return;
    }
    annotations.length = 0;
    cursor.visible = false;
    ensureLoop();
  }

  function extractAnnotationId(msg) {
    if (msg.annotation_id !== undefined && msg.annotation_id !== null && String(msg.annotation_id) !== '') {
      return String(msg.annotation_id);
    }
    if (msg.id !== undefined && msg.id !== null && String(msg.id) !== '') {
      return String(msg.id);
    }
    return null;
  }

  function applyAnnotation(msg) {
    if (!msg || typeof msg !== 'object') return;
    if (Array.isArray(msg.annotations)) {
      const inheritedDisplay = msg.display_id;
      for (const item of msg.annotations) {
        if (!item || typeof item !== 'object') continue;
        if (inheritedDisplay !== undefined && item.display_id === undefined) {
          applyAnnotation({ ...item, display_id: inheritedDisplay });
        } else {
          applyAnnotation(item);
        }
      }
      return;
    }
    const now = performance.now();
    const rawKind = String(msg.type || msg.kind || '');
    const hasHighlightRect =
      (msg.rect && typeof msg.rect === 'object') ||
      msg.x1 !== undefined ||
      msg.x2 !== undefined ||
      (msg.width !== undefined && msg.height !== undefined);
    const kind = rawKind === 'highlight' ? (hasHighlightRect ? 'box' : 'pulse') : rawKind;

    if (kind === 'init') {
      if (msg.display_id !== undefined) {
        setDisplayId(msg.display_id);
      }
      if (msg.trust_state !== undefined || msg.state !== undefined) {
        setTrustState(msg.trust_state !== undefined ? msg.trust_state : msg.state);
      }
      return;
    }

    if (!matchesDisplay(msg)) {
      return;
    }

    if (kind === 'state' || kind === 'trust_state' || kind === 'mode') {
      setTrustState(msg.trust_state !== undefined ? msg.trust_state : (msg.state !== undefined ? msg.state : msg.mode));
      return;
    }

    if (msg.trust_state !== undefined) {
      trustState = normalizeTrustState(msg.trust_state);
    }

    if (kind === 'clear') {
      const targetId = msg.annotation_id !== undefined ? msg.annotation_id : msg.id;
      clear(targetId);
      return;
    }

    if (kind === 'cursor') {
      cursor.visible = msg.visible !== false;
      const pt = msg.point && typeof msg.point === 'object' ? msg.point : msg;
      if (pt.x !== undefined) cursor.targetX = Number(pt.x) || 0;
      if (pt.y !== undefined) cursor.targetY = Number(pt.y) || 0;
      if (msg.snap || isReducedMotion()) {
        cursor.x = cursor.targetX;
        cursor.y = cursor.targetY;
      }
      cursor.label = typeof msg.label === 'string' ? msg.label.slice(0, 48) : '';
      cursor.color = typeof msg.color === 'string' ? msg.color : '#60a5fa';
      ensureLoop();
      return;
    }

    const annotationId = extractAnnotationId(msg);
    const rawTtl = Number(msg.ttl_ms);
    const ttlMs = Number.isFinite(rawTtl)
      ? Math.max(200, Math.min(30000, rawTtl))
      : DEFAULT_TTL_MS;

    if (kind === 'box') {
      const rect = msg.rect && typeof msg.rect === 'object' ? msg.rect : msg;
      const hasCorners =
        rect.x1 !== undefined || rect.y1 !== undefined ||
        rect.x2 !== undefined || rect.y2 !== undefined;
      let x1;
      let y1;
      let x2;
      let y2;
      if (hasCorners) {
        x1 = Number(rect.x1) || 0;
        y1 = Number(rect.y1) || 0;
        x2 = Number(rect.x2) || 0;
        y2 = Number(rect.y2) || 0;
      } else {
        x1 = Number(rect.x) || 0;
        y1 = Number(rect.y) || 0;
        x2 = x1 + Math.max(0, Number(rect.width) || 0);
        y2 = y1 + Math.max(0, Number(rect.height) || 0);
      }
      pushAnnotation({
        id: annotationId,
        type: 'box',
        x1,
        y1,
        x2,
        y2,
        label: typeof msg.label === 'string' ? msg.label.slice(0, 64) : '',
        color: typeof msg.color === 'string' ? msg.color : '#38bdf8',
        createdAt: now,
        ttlMs,
      });
    } else if (kind === 'circle' || kind === 'ellipse') {
      const rect = msg.rect && typeof msg.rect === 'object' ? msg.rect : null;
      const pt = msg.point && typeof msg.point === 'object' ? msg.point : msg;
      let cx;
      let cy;
      let rx;
      let ry;
      if (rect) {
        const w = Math.max(2, Number(rect.width) || 40);
        const h = Math.max(2, Number(rect.height) || w);
        cx = (Number(rect.x) || 0) + w / 2;
        cy = (Number(rect.y) || 0) + h / 2;
        rx = w / 2;
        ry = h / 2;
      } else if (msg.width !== undefined && msg.height !== undefined) {
        const w = Math.max(2, Number(msg.width) || 40);
        const h = Math.max(2, Number(msg.height) || w);
        cx = (Number(pt.x) || 0) + w / 2;
        cy = (Number(pt.y) || 0) + h / 2;
        rx = w / 2;
        ry = h / 2;
      } else {
        cx = Number(pt.x) || 0;
        cy = Number(pt.y) || 0;
        const baseR = Number(msg.radius !== undefined ? msg.radius : (msg.r !== undefined ? msg.r : 28));
        const safeR = Number.isFinite(baseR) && baseR > 0 ? baseR : 28;
        const rawRx = Number(msg.rx);
        const rawRy = Number(msg.ry);
        rx = Number.isFinite(rawRx) && rawRx > 0 ? rawRx : safeR;
        ry = Number.isFinite(rawRy) && rawRy > 0 ? rawRy : (kind === 'circle' ? rx : safeR);
      }
      pushAnnotation({
        id: annotationId,
        type: kind,
        x: cx,
        y: cy,
        rx,
        ry,
        label: typeof msg.label === 'string' ? msg.label.slice(0, 64) : '',
        color: typeof msg.color === 'string' ? msg.color : '#38bdf8',
        createdAt: now,
        ttlMs,
      });
    } else if (kind === 'point') {
      const pt = msg.point && typeof msg.point === 'object' ? msg.point : msg;
      const rawR = Number(msg.radius !== undefined ? msg.radius : msg.r);
      const radiusPx = Number.isFinite(rawR) ? Math.max(4, Math.min(36, rawR)) : 8;
      pushAnnotation({
        id: annotationId,
        type: 'point',
        x: Number(pt.x) || 0,
        y: Number(pt.y) || 0,
        radiusPx,
        label: typeof msg.label === 'string' ? msg.label.slice(0, 64) : '',
        color: typeof msg.color === 'string' ? msg.color : '#f43f5e',
        createdAt: now,
        ttlMs,
      });
    } else if (kind === 'arrow') {
      const p1 = msg.point && typeof msg.point === 'object' ? msg.point : null;
      const p2 = msg.end_point && typeof msg.end_point === 'object' ? msg.end_point : null;
      pushAnnotation({
        id: annotationId,
        type: 'arrow',
        x1: Number(msg.x1 !== undefined ? msg.x1 : (p1 ? p1.x : 0)) || 0,
        y1: Number(msg.y1 !== undefined ? msg.y1 : (p1 ? p1.y : 0)) || 0,
        x2: Number(msg.x2 !== undefined ? msg.x2 : (p2 ? p2.x : 0)) || 0,
        y2: Number(msg.y2 !== undefined ? msg.y2 : (p2 ? p2.y : 0)) || 0,
        label: typeof msg.label === 'string' ? msg.label.slice(0, 64) : '',
        color: typeof msg.color === 'string' ? msg.color : '#f59e0b',
        createdAt: now,
        ttlMs,
      });
    } else if (kind === 'pulse') {
      const pt = msg.point && typeof msg.point === 'object' ? msg.point : msg;
      const rawPulseTtl = Number(msg.ttl_ms);
      const pulseTtl = Number.isFinite(rawPulseTtl)
        ? Math.max(400, Math.min(6000, rawPulseTtl))
        : 1100;
      pushAnnotation({
        id: annotationId,
        type: 'pulse',
        x: Number(pt.x) || 0,
        y: Number(pt.y) || 0,
        label: typeof msg.label === 'string' ? msg.label.slice(0, 64) : '',
        color: typeof msg.color === 'string' ? msg.color : '#22c55e',
        createdAt: now,
        ttlMs: pulseTtl,
      });
    } else if ((kind === 'stroke' || kind === 'ink') && Array.isArray(msg.points)) {
      const cleanPts = msg.points
        .map((p) => {
          if (Array.isArray(p) && p.length >= 2) {
            return { x: Number(p[0]) || 0, y: Number(p[1]) || 0 };
          }
          if (p && typeof p === 'object' && p.x !== undefined && p.y !== undefined) {
            return { x: Number(p.x) || 0, y: Number(p.y) || 0 };
          }
          return null;
        })
        .filter(Boolean);
      if (cleanPts.length >= 2) {
        const rawWidth = Number(msg.width);
        const strokeWidth = Number.isFinite(rawWidth)
          ? Math.max(1.5, Math.min(12, rawWidth))
          : 3;
        pushAnnotation({
          id: annotationId,
          type: 'stroke',
          points: cleanPts,
          color: typeof msg.color === 'string' ? msg.color : '#a78bfa',
          width: strokeWidth,
          createdAt: now,
          ttlMs,
        });
      }
    } else if (kind === 'caption') {
      const rawText = typeof msg.label === 'string' && msg.label
        ? msg.label
        : (typeof msg.text === 'string' ? msg.text : '');
      const cleanText = rawText.trim().slice(0, 160);
      if (cleanText) {
        const position = msg.position === 'top' ? 'top' : 'bottom';
        pushAnnotation({
          id: annotationId,
          type: 'caption',
          text: cleanText,
          position,
          color: typeof msg.color === 'string' ? msg.color : '#38bdf8',
          createdAt: now,
          ttlMs,
        });
      }
    }
  }

  function drawRoundedRect(x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function drawStateBorder(width, height, now, isAnimating) {
    const color = TRUST_STATE_COLORS[trustState];
    if (!color || width <= 2 || height <= 2) return;
    const reduced = isReducedMotion();
    const borderAlpha = reduced || !isAnimating
      ? 0.85
      : 0.72 + 0.18 * Math.sin((now || 0) * 0.003);

    ctx.save();
    ctx.globalAlpha = borderAlpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    const inset = 0.75;
    const w = Math.max(0, width - 1.5);
    const h = Math.max(0, height - 1.5);
    if (typeof ctx.strokeRect === 'function') {
      ctx.strokeRect(inset, inset, w, h);
    } else if (typeof ctx.beginPath === 'function' && typeof ctx.moveTo === 'function') {
      ctx.beginPath();
      ctx.moveTo(inset, inset);
      ctx.lineTo(inset + w, inset);
      ctx.lineTo(inset + w, inset + h);
      ctx.lineTo(inset, inset + h);
      ctx.closePath();
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawLabelPill(label, anchorX, anchorY, width) {
    if (!label) return;
    const dir = syncCanvasDirection();
    ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
    const padX = 8;
    const measured = ctx.measureText(label);
    const textW = measured && Number.isFinite(measured.width) ? measured.width : label.length * 8;
    const labelW = textW + padX * 2;
    const labelH = 22;
    const lx = Math.max(4, Math.min(width - labelW - 4, anchorX));
    const ly = anchorY >= labelH + 6 ? anchorY - labelH - 4 : anchorY + 4;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
    drawRoundedRect(lx, ly, labelW, labelH, 6);
    ctx.fill();
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'start';
    const textX = dir === 'rtl' ? lx + labelW - padX : lx + padX;
    ctx.fillText(label, textX, ly + 15);
  }

  function drawBox(item, width, height, alpha) {
    const p1 = norm1000ToPx(item.x1, item.y1, width, height);
    const p2 = norm1000ToPx(item.x2, item.y2, width, height);
    const x = Math.min(p1.x, p2.x);
    const y = Math.min(p1.y, p2.y);
    const w = Math.max(4, Math.abs(p2.x - p1.x));
    const h = Math.max(4, Math.abs(p2.y - p1.y));

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = item.color;
    ctx.lineWidth = 2.5;
    ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
    drawRoundedRect(x, y, w, h, 8);
    ctx.fill();
    ctx.stroke();

    if (item.label) {
      drawLabelPill(item.label, x, y, width);
    }
    ctx.restore();
  }

  function drawCircleOrEllipse(item, width, height, alpha) {
    const center = norm1000ToPx(item.x, item.y, width, height);
    const rxPx = Math.max(4, (item.rx / 1000) * width);
    const ryPx = Math.max(4, (item.ry / 1000) * height);

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = item.color;
    ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    if (item.type === 'ellipse' && typeof ctx.ellipse === 'function') {
      ctx.ellipse(center.x, center.y, rxPx, ryPx, 0, 0, Math.PI * 2);
    } else if (item.type === 'circle') {
      const rPx = Math.min(rxPx, ryPx);
      ctx.arc(center.x, center.y, rPx, 0, Math.PI * 2);
    } else if (typeof ctx.ellipse === 'function') {
      ctx.ellipse(center.x, center.y, rxPx, ryPx, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(center.x, center.y, (rxPx + ryPx) / 2, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.stroke();

    if (item.label) {
      drawLabelPill(item.label, center.x - rxPx, center.y - ryPx, width);
    }
    ctx.restore();
  }

  function drawPoint(item, width, height, alpha) {
    const center = norm1000ToPx(item.x, item.y, width, height);
    const r = item.radiusPx || 8;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = item.color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(center.x, center.y, r + 6, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = item.color;
    ctx.beginPath();
    ctx.arc(center.x, center.y, r, 0, Math.PI * 2);
    ctx.fill();

    if (item.label) {
      drawLabelPill(item.label, center.x + r + 8, center.y - r, width);
    }
    ctx.restore();
  }

  function drawArrow(item, width, height, alpha) {
    const start = norm1000ToPx(item.x1, item.y1, width, height);
    const end = norm1000ToPx(item.x2, item.y2, width, height);
    const angle = Math.atan2(end.y - start.y, end.x - start.x);
    const headLen = 14;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = item.color;
    ctx.fillStyle = item.color;
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.lineTo(end.x, end.y);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(end.x, end.y);
    ctx.lineTo(
      end.x - headLen * Math.cos(angle - Math.PI / 6),
      end.y - headLen * Math.sin(angle - Math.PI / 6),
    );
    ctx.lineTo(
      end.x - headLen * Math.cos(angle + Math.PI / 6),
      end.y - headLen * Math.sin(angle + Math.PI / 6),
    );
    ctx.closePath();
    ctx.fill();
    if (item.label) {
      drawLabelPill(item.label, end.x + 8, end.y - 8, width);
    }
    ctx.restore();
  }

  function drawPulse(item, width, height, progress) {
    const center = norm1000ToPx(item.x, item.y, width, height);
    ctx.save();
    if (isReducedMotion()) {
      // Static highlight ring under prefers-reduced-motion: reduce.
      const alpha = progress > 0.75 ? Math.max(0, (1 - progress) / 0.25) : 0.9;
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(center.x, center.y, 22, 0, Math.PI * 2);
      ctx.stroke();
      if (item.label) {
        drawLabelPill(item.label, center.x + 26, center.y - 12, width);
      }
      ctx.restore();
      return;
    }
    for (let ring = 0; ring < 2; ring += 1) {
      const p = Math.max(0, Math.min(1, progress - ring * 0.22));
      if (p <= 0) continue;
      const radius = 8 + p * 44;
      ctx.globalAlpha = Math.max(0, 1 - p);
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(center.x, center.y, radius, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (item.label) {
      ctx.globalAlpha = progress > 0.75 ? Math.max(0, (1 - progress) / 0.25) : 1;
      drawLabelPill(item.label, center.x + 26, center.y - 12, width);
    }
    ctx.restore();
  }

  function drawStroke(item, width, height, alpha) {
    const pxPts = item.points.map((p) => norm1000ToPx(p.x, p.y, width, height));
    const curve = catmullRomPoints(pxPts, 10);
    if (curve.length < 2) return;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = item.color;
    ctx.lineWidth = item.width;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(curve[0].x, curve[0].y);
    for (let i = 1; i < curve.length; i += 1) {
      ctx.lineTo(curve[i].x, curve[i].y);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawCaption(item, width, height, alpha) {
    if (!item.text) return;
    ctx.save();
    const dir = syncCanvasDirection();
    ctx.globalAlpha = alpha;
    ctx.font = '600 14px -apple-system, BlinkMacSystemFont, sans-serif';
    const padX = 18;
    const pillH = 36;
    const maxTextW = Math.max(120, width - 80);
    let label = item.text;
    const measured = ctx.measureText(label);
    let textW = measured && Number.isFinite(measured.width) ? measured.width : label.length * 8;
    if (textW > maxTextW) {
      while (label.length > 4 && textW > maxTextW) {
        label = label.slice(0, -2) + '…';
        const m = ctx.measureText(label);
        textW = m && Number.isFinite(m.width) ? m.width : label.length * 8;
      }
    }
    const pillW = Math.min(width - 24, textW + padX * 2);
    const x = Math.max(12, (width - pillW) / 2);
    const y = item.position === 'top' ? 28 : Math.max(12, height - pillH - 36);

    ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
    ctx.strokeStyle = item.color;
    ctx.lineWidth = 1.5;
    drawRoundedRect(x, y, pillW, pillH, pillH / 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'start';
    const textX = dir === 'rtl' ? x + pillW - padX : x + padX;
    ctx.fillText(label, textX, y + pillH / 2);
    ctx.restore();
  }

  function drawAiCursor(width, height, dt) {
    if (!cursor.visible) return false;
    if (isReducedMotion()) {
      cursor.x = cursor.targetX;
      cursor.y = cursor.targetY;
    } else {
      const alpha = 1 - Math.exp(-CURSOR_DAMPING_RATE * dt);
      cursor.x += (cursor.targetX - cursor.x) * alpha;
      cursor.y += (cursor.targetY - cursor.y) * alpha;
    }

    let remainingDist = Math.hypot(cursor.targetX - cursor.x, cursor.targetY - cursor.y);
    if (remainingDist <= CURSOR_CONVERGE_EPSILON) {
      cursor.x = cursor.targetX;
      cursor.y = cursor.targetY;
      remainingDist = 0;
    }

    const pos = norm1000ToPx(cursor.x, cursor.y, width, height);

    ctx.save();
    ctx.translate(pos.x, pos.y);
    ctx.fillStyle = cursor.color;
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(0, 20);
    ctx.lineTo(5.5, 15.5);
    ctx.lineTo(10, 23);
    ctx.lineTo(13, 21.5);
    ctx.lineTo(8.5, 14);
    ctx.lineTo(15, 13.5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    if (cursor.label) {
      const dir = syncCanvasDirection();
      ctx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif';
      const pad = 6;
      const w = ctx.measureText(cursor.label).width + pad * 2;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
      drawRoundedRect(16, 12, w, 20, 6);
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'start';
      const textX = dir === 'rtl' ? 16 + w - pad : 16 + pad;
      ctx.fillText(cursor.label, textX, 26);
    }
    ctx.restore();
    return remainingDist > CURSOR_CONVERGE_EPSILON;
  }

  function render(now) {
    if (!canvas || !ctx) {
      rafId = null;
      lastFrameTime = null;
      return;
    }
    const ts = Number.isFinite(now) ? now : performance.now();
    const rawDt = lastFrameTime === null ? (1 / 60) : Math.max(0, (ts - lastFrameTime) / 1000);
    const dt = Math.min(MAX_DT_SECONDS, rawDt);
    lastFrameTime = ts;

    const width = window.innerWidth;
    const height = window.innerHeight;
    syncCanvasDirection();
    ctx.clearRect(0, 0, width, height);

    for (let i = annotations.length - 1; i >= 0; i -= 1) {
      const item = annotations[i];
      const elapsed = ts - item.createdAt;
      if (elapsed >= item.ttlMs) {
        annotations.splice(i, 1);
        continue;
      }
      const progress = elapsed / item.ttlMs;
      const alpha = progress > 0.75 ? (1 - progress) / 0.25 : 1;
      if (item.type === 'box') drawBox(item, width, height, alpha);
      else if (item.type === 'circle' || item.type === 'ellipse') drawCircleOrEllipse(item, width, height, alpha);
      else if (item.type === 'point') drawPoint(item, width, height, alpha);
      else if (item.type === 'arrow') drawArrow(item, width, height, alpha);
      else if (item.type === 'pulse') drawPulse(item, width, height, progress);
      else if (item.type === 'stroke') drawStroke(item, width, height, alpha);
      else if (item.type === 'caption') drawCaption(item, width, height, alpha);
    }

    const cursorStillMoving = drawAiCursor(width, height, dt);
    const needsNextFrame = annotations.length > 0 || cursorStillMoving;

    drawStateBorder(width, height, ts, needsNextFrame);

    if (needsNextFrame && typeof window.requestAnimationFrame === 'function') {
      rafId = window.requestAnimationFrame(render);
    } else {
      rafId = null;
      lastFrameTime = null;
    }
  }

  function ensureLoop() {
    if (rafId === null && typeof window.requestAnimationFrame === 'function') {
      lastFrameTime = null;
      rafId = window.requestAnimationFrame(render);
    }
  }

  /**
   * Connect to the authenticated local overlay WebSocket.
   * Sends `{"type":"auth","token":...}` as the mandatory first frame.
   */
  function connect(wsUrl, token) {
    if (!wsUrl || !token) return null;
    if (ws) {
      try {
        ws.close();
      } catch (_) {}
      ws = null;
    }
    wsAuthenticated = false;
    const socket = new WebSocket(wsUrl);
    ws = socket;

    socket.addEventListener('open', () => {
      socket.send(JSON.stringify({ type: 'auth', token: String(token) }));
    });

    socket.addEventListener('message', (event) => {
      let msg = null;
      try {
        msg = JSON.parse(String(event.data));
      } catch (_) {
        return;
      }
      if (!msg || typeof msg !== 'object') return;
      if (!wsAuthenticated) {
        if (msg.type === 'auth_ok') {
          wsAuthenticated = true;
        }
        return;
      }
      applyAnnotation(msg);
    });

    socket.addEventListener('close', () => {
      if (ws === socket) {
        wsAuthenticated = false;
      }
    });

    return socket;
  }

  async function pullCurrentCanvasState() {
    if (
      !window.__TAURI__ ||
      !window.__TAURI__.core ||
      typeof window.__TAURI__.core.invoke !== 'function'
    ) {
      return null;
    }
    try {
      const current = await window.__TAURI__.core.invoke('computer_canvas_current_state');
      if (!canvasStateReceivedFromEvent && current && typeof current === 'object') {
        if (current.display_id !== undefined && myDisplayId === null) {
          setDisplayId(current.display_id);
        }
        if (current.trust_state !== undefined || current.state !== undefined || current.mode !== undefined) {
          setTrustState(
            current.trust_state !== undefined
              ? current.trust_state
              : (current.state !== undefined ? current.state : current.mode),
          );
        }
        if (current.ws_url && current.token && !ws) {
          connect(current.ws_url, current.token);
        }
        return current;
      }
    } catch (_) {}
    return null;
  }

  initDirection();
  window.addEventListener('resize', resize);
  resize();

  // Listen for trusted Tauri events from the shell.
  if (window.__TAURI__ && window.__TAURI__.event && typeof window.__TAURI__.event.listen === 'function') {
    const safeListen = (name, cb) => {
      try {
        const p = window.__TAURI__.event.listen(name, cb);
        if (p && typeof p.catch === 'function') p.catch(() => {});
      } catch (_) {}
    };
    safeListen('computer-canvas-frame', (event) => {
      applyAnnotation(event.payload);
    });
    safeListen('computer-canvas-connect', (event) => {
      const payload = event.payload || {};
      if (payload.display_id !== undefined) {
        setDisplayId(payload.display_id);
      }
      if (payload.ws_url && payload.token) {
        connect(payload.ws_url, payload.token);
      }
    });
    safeListen('computer-canvas-init', (event) => {
      canvasStateReceivedFromEvent = true;
      const payload = event.payload || {};
      if (payload.display_id !== undefined) {
        setDisplayId(payload.display_id);
      }
      if (payload.trust_state !== undefined || payload.state !== undefined) {
        setTrustState(payload.trust_state !== undefined ? payload.trust_state : payload.state);
      }
    });
    safeListen('computer-canvas-state', (event) => {
      canvasStateReceivedFromEvent = true;
      const payload = event.payload || {};
      setTrustState(payload.trust_state !== undefined ? payload.trust_state : (payload.state !== undefined ? payload.state : payload.mode));
    });
    safeListen('computer-hud-status', (event) => {
      canvasStateReceivedFromEvent = true;
      const payload = event.payload || {};
      if (payload.trust_state !== undefined || payload.state !== undefined || payload.mode !== undefined) {
        setTrustState(payload.trust_state !== undefined ? payload.trust_state : (payload.state !== undefined ? payload.state : payload.mode));
      }
    });
  }

  const canvasStateReady = pullCurrentCanvasState();

  window.__PRAISONAI_OVERLAY_CANVAS__ = {
    TRUST_STATE_COLORS,
    CURSOR_DAMPING_RATE,
    CURSOR_CONVERGE_EPSILON,
    norm1000ToPx,
    catmullRomPoints,
    applyAnnotation,
    clear,
    connect,
    syncCanvasDirection,
    setTrustState,
    getTrustState: () => trustState,
    setDisplayId,
    getDisplayId: () => myDisplayId,
    pullCurrentCanvasState,
    canvasStateReady,
    isReducedMotion,
    isLoopRunning: () => rafId !== null,
    getCursor: () => ({ ...cursor }),
    getAnnotations: () => annotations.slice(),
    renderFrame: (now) => render(now === undefined ? performance.now() : now),
  };
})();
