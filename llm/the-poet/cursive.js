/**
 * Continuous single-stroke Regency cursive renderer for The Poet.
 *
 * Uses Chaikin spline smoothing, arc-length truncation (truncatePts), and
 * angled broad-nib / goose-quill pressure modulation inspired by nt/extras/flora.
 *
 * Coordinate convention for glyph control points (normalized to x-height = 1.0):
 *   y = 0.00 : baseline
 *   y = -0.55: x-height (top of lowercase a, c, e, m, n, o, r, s, u, v, w, x)
 *   y = -1.12: ascender (b, d, f, h, k, l, t, uppercase A-Z)
 *   y = +0.52: descender (g, j, p, q, y, f)
 * Every lowercase glyph starts near (0, -0.06) and exits near (adv, -0.06)
 * so letters flow into one continuous cursive word stroke.
 */

// ── Geometry & Smoothing Primitives ──────────────────────────────────────────

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function smoothChaikin(pts, iterations = 2) {
  let cur = pts;
  for (let it = 0; it < iterations; it++) {
    if (cur.length < 3) break;
    const next = [cur[0]];
    for (let i = 0; i < cur.length - 1; i++) {
      const p = cur[i], q = cur[i + 1];
      next.push([lerp(p[0], q[0], 0.25), lerp(p[1], q[1], 0.25)]);
      next.push([lerp(p[0], q[0], 0.75), lerp(p[1], q[1], 0.75)]);
    }
    next.push(cur[cur.length - 1]);
    cur = next;
  }
  return cur;
}

export function pathLength(pts) {
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  }
  return total;
}

export function truncatePts(pts, t) {
  if (t <= 0) return pts.slice(0, 1);
  if (t >= 1) return pts;
  const total = pathLength(pts);
  const target = t * total;
  const out = [pts[0]];
  let acc = 0;
  for (let i = 1; i < pts.length; i++) {
    const seg = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    if (acc + seg >= target) {
      const f = seg > 0 ? (target - acc) / seg : 0;
      out.push([lerp(pts[i - 1][0], pts[i][0], f), lerp(pts[i - 1][1], pts[i][1], f)]);
      return out;
    }
    acc += seg;
    out.push(pts[i]);
  }
  return out;
}

// ── Single-Stroke Cursive Glyph Definitions ──────────────────────────────────
// Format: { w: advance, s: [mainStrokePts], x?: [extraStrokes] }

const LOWER = {
  a: { w: 0.62, s: [[0,-0.08],[0.18,-0.52],[0.46,-0.52],[0.48,-0.25],[0.26,0.02],[0.08,-0.12],[0.14,-0.46],[0.48,-0.50],[0.44,-0.02],[0.62,-0.08]] },
  b: { w: 0.58, s: [[0,-0.08],[0.26,-0.62],[0.34,-1.12],[0.18,-1.10],[0.12,-0.52],[0.14,-0.02],[0.38,0.02],[0.50,-0.22],[0.42,-0.46],[0.24,-0.38],[0.58,-0.16]] },
  c: { w: 0.50, s: [[0,-0.08],[0.18,-0.48],[0.44,-0.50],[0.38,-0.55],[0.14,-0.42],[0.10,-0.10],[0.28,0.02],[0.50,-0.08]] },
  d: { w: 0.64, s: [[0,-0.08],[0.20,-0.50],[0.44,-0.48],[0.24,0.02],[0.08,-0.14],[0.16,-0.46],[0.46,-0.50],[0.52,-1.12],[0.46,-0.55],[0.44,-0.02],[0.64,-0.08]] },
  e: { w: 0.48, s: [[0,-0.08],[0.26,-0.28],[0.36,-0.50],[0.18,-0.52],[0.10,-0.26],[0.16,0.02],[0.34,0.02],[0.48,-0.08]] },
  f: { w: 0.52, s: [[0,-0.08],[0.24,-0.62],[0.38,-1.12],[0.22,-1.10],[0.18,-0.40],[0.16,0.46],[0.30,0.48],[0.34,0.12],[0.22,-0.10],[0.52,-0.08]] },
  g: { w: 0.60, s: [[0,-0.08],[0.20,-0.50],[0.44,-0.48],[0.22,0.02],[0.08,-0.16],[0.18,-0.48],[0.46,-0.48],[0.40,0.34],[0.24,0.52],[0.14,0.38],[0.32,0.08],[0.60,-0.08]] },
  h: { w: 0.62, s: [[0,-0.08],[0.22,-0.66],[0.30,-1.12],[0.16,-1.08],[0.12,-0.48],[0.12,0.00],[0.24,-0.46],[0.44,-0.50],[0.46,-0.02],[0.62,-0.08]] },
  i: { w: 0.34, s: [[0,-0.08],[0.16,-0.50],[0.18,-0.02],[0.34,-0.08]], x: [[[0.18,-0.74],[0.22,-0.70]]] },
  j: { w: 0.38, s: [[0,-0.08],[0.22,-0.50],[0.22,0.38],[0.08,0.52],[0.02,0.36],[0.22,0.06],[0.38,-0.08]], x: [[[0.24,-0.74],[0.28,-0.70]]] },
  k: { w: 0.60, s: [[0,-0.08],[0.22,-0.66],[0.30,-1.12],[0.16,-1.08],[0.12,0.00],[0.24,-0.42],[0.44,-0.48],[0.34,-0.24],[0.18,-0.22],[0.42,-0.02],[0.60,-0.08]] },
  l: { w: 0.40, s: [[0,-0.08],[0.22,-0.64],[0.30,-1.12],[0.16,-1.08],[0.12,-0.46],[0.16,0.02],[0.40,-0.08]] },
  m: { w: 0.96, s: [[0,-0.08],[0.12,-0.50],[0.22,-0.48],[0.22,-0.02],[0.32,-0.48],[0.50,-0.50],[0.52,-0.02],[0.62,-0.48],[0.78,-0.50],[0.80,-0.02],[0.96,-0.08]] },
  n: { w: 0.66, s: [[0,-0.08],[0.14,-0.50],[0.24,-0.48],[0.24,-0.02],[0.36,-0.48],[0.50,-0.50],[0.50,-0.02],[0.66,-0.08]] },
  o: { w: 0.56, s: [[0,-0.08],[0.20,-0.50],[0.42,-0.48],[0.44,-0.14],[0.26,0.02],[0.10,-0.12],[0.16,-0.46],[0.38,-0.48],[0.44,-0.28],[0.56,-0.24]] },
  p: { w: 0.60, s: [[0,-0.08],[0.18,-0.52],[0.16,0.48],[0.16,-0.44],[0.38,-0.50],[0.48,-0.26],[0.38,0.02],[0.20,-0.04],[0.60,-0.08]] },
  q: { w: 0.60, s: [[0,-0.08],[0.20,-0.50],[0.42,-0.48],[0.22,0.02],[0.08,-0.14],[0.18,-0.48],[0.44,-0.48],[0.42,0.48],[0.54,0.34],[0.44,0.08],[0.60,-0.08]] },
  r: { w: 0.48, s: [[0,-0.08],[0.16,-0.52],[0.26,-0.46],[0.36,-0.50],[0.32,-0.04],[0.48,-0.08]] },
  s: { w: 0.48, s: [[0,-0.08],[0.22,-0.52],[0.34,-0.46],[0.38,-0.16],[0.22,0.02],[0.08,-0.04],[0.26,-0.04],[0.48,-0.08]] },
  t: { w: 0.44, s: [[0,-0.08],[0.20,-0.58],[0.24,-0.98],[0.20,-0.48],[0.20,0.02],[0.44,-0.08]], x: [[[0.06,-0.74],[0.42,-0.78]]] },
  u: { w: 0.62, s: [[0,-0.08],[0.16,-0.50],[0.16,-0.04],[0.32,0.02],[0.46,-0.48],[0.46,-0.02],[0.62,-0.08]] },
  v: { w: 0.56, s: [[0,-0.08],[0.14,-0.50],[0.28,0.02],[0.46,-0.48],[0.56,-0.28]] },
  w: { w: 0.84, s: [[0,-0.08],[0.14,-0.50],[0.22,0.02],[0.38,-0.44],[0.52,0.02],[0.70,-0.48],[0.84,-0.28]] },
  x: { w: 0.54, s: [[0,-0.08],[0.18,-0.48],[0.42,-0.02],[0.54,-0.08]], x: [[[0.10,-0.02],[0.44,-0.50]]] },
  y: { w: 0.60, s: [[0,-0.08],[0.16,-0.50],[0.18,-0.04],[0.32,0.00],[0.44,-0.48],[0.40,0.36],[0.24,0.52],[0.14,0.36],[0.34,0.06],[0.60,-0.08]] },
  z: { w: 0.54, s: [[0,-0.08],[0.14,-0.50],[0.42,-0.48],[0.16,-0.06],[0.38,0.08],[0.40,0.40],[0.22,0.52],[0.14,0.34],[0.36,0.04],[0.54,-0.08]] },
};

// Flourished Regency Capitals
const UPPER = {
  A: { w: 0.90, s: [[0.04,0.02],[0.44,-1.14],[0.78,0.02],[0.90,-0.06]], x: [[[0.18,-0.40],[0.72,-0.44]]] },
  B: { w: 0.82, s: [[0.14,-1.10],[0.12,0.02],[0.18,-1.08],[0.64,-1.08],[0.70,-0.74],[0.30,-0.56],[0.74,-0.42],[0.72,-0.04],[0.24,0.02],[0.82,-0.08]] },
  C: { w: 0.78, s: [[0.72,-0.92],[0.52,-1.14],[0.18,-0.96],[0.08,-0.44],[0.22,0.02],[0.58,0.02],[0.78,-0.12]] },
  D: { w: 0.84, s: [[0.16,-1.12],[0.12,0.02],[0.54,0.02],[0.78,-0.32],[0.76,-0.88],[0.44,-1.14],[0.06,-1.00]] },
  E: { w: 0.76, s: [[0.68,-1.04],[0.36,-1.14],[0.16,-0.86],[0.26,-0.56],[0.56,-0.58],[0.22,-0.54],[0.12,-0.16],[0.38,0.02],[0.76,-0.08]] },
  F: { w: 0.76, s: [[0.06,-1.02],[0.44,-1.14],[0.76,-1.08],[0.38,-1.08],[0.24,-0.44],[0.12,0.04]], x: [[[0.14,-0.54],[0.56,-0.58]]] },
  G: { w: 0.84, s: [[0.68,-0.98],[0.44,-1.14],[0.14,-0.82],[0.12,-0.24],[0.36,0.02],[0.66,-0.16],[0.64,-0.52],[0.44,-0.50],[0.66,-0.48],[0.66,0.02],[0.84,-0.08]] },
  H: { w: 0.90, s: [[0.14,-1.12],[0.12,0.02]], x: [[[0.72,-1.12],[0.68,0.02],[0.90,-0.08]], [[0.10,-0.54],[0.76,-0.58]]] },
  I: { w: 0.60, s: [[0.12,-0.98],[0.46,-1.14],[0.36,-0.54],[0.28,0.02],[0.08,0.04],[0.60,-0.08]] },
  J: { w: 0.64, s: [[0.16,-1.02],[0.52,-1.12],[0.44,-0.26],[0.34,0.44],[0.12,0.46],[0.08,0.22],[0.40,0.00],[0.64,-0.08]] },
  K: { w: 0.86, s: [[0.16,-1.12],[0.12,0.02]], x: [[[0.74,-1.10],[0.18,-0.48],[0.70,0.02],[0.86,-0.08]]] },
  L: { w: 0.78, s: [[0.46,-1.12],[0.28,-0.98],[0.18,-0.22],[0.08,0.02],[0.38,-0.04],[0.62,0.02],[0.78,-0.08]] },
  M: { w: 1.12, s: [[0.06,0.02],[0.24,-1.12],[0.52,-0.32],[0.80,-1.12],[0.96,0.02],[1.12,-0.08]] },
  N: { w: 0.92, s: [[0.08,0.02],[0.22,-1.12],[0.72,0.02],[0.84,-1.12],[0.92,-1.02]] },
  O: { w: 0.84, s: [[0.52,-1.12],[0.18,-0.94],[0.08,-0.40],[0.26,0.02],[0.62,-0.06],[0.76,-0.56],[0.62,-1.08],[0.34,-1.10]] },
  P: { w: 0.80, s: [[0.18,-1.10],[0.12,0.02],[0.20,-1.10],[0.66,-1.08],[0.74,-0.74],[0.52,-0.50],[0.20,-0.52]] },
  Q: { w: 0.88, s: [[0.52,-1.12],[0.18,-0.94],[0.08,-0.40],[0.26,0.02],[0.62,-0.06],[0.76,-0.56],[0.62,-1.08]], x: [[[0.44,-0.22],[0.76,0.12],[0.88,-0.04]]] },
  R: { w: 0.86, s: [[0.18,-1.10],[0.12,0.02],[0.20,-1.10],[0.66,-1.08],[0.70,-0.74],[0.42,-0.52],[0.20,-0.52],[0.68,0.02],[0.86,-0.08]] },
  S: { w: 0.78, s: [[0.66,-1.02],[0.40,-1.14],[0.18,-0.90],[0.36,-0.58],[0.66,-0.32],[0.56,0.02],[0.20,0.02],[0.08,-0.12],[0.78,-0.08]] },
  T: { w: 0.82, s: [[0.06,-1.06],[0.46,-1.14],[0.82,-1.06],[0.44,-1.08],[0.32,-0.34],[0.26,0.02]] },
  U: { w: 0.86, s: [[0.14,-1.10],[0.16,-0.16],[0.40,0.02],[0.68,-0.24],[0.72,-1.10],[0.68,-0.02],[0.86,-0.08]] },
  V: { w: 0.84, s: [[0.10,-1.10],[0.40,0.02],[0.78,-1.12]] },
  W: { w: 1.12, s: [[0.06,-1.10],[0.26,0.02],[0.54,-0.76],[0.78,0.02],[1.06,-1.12]] },
  X: { w: 0.82, s: [[0.12,-1.10],[0.70,0.02]], x: [[[0.72,-1.10],[0.10,0.02]]] },
  Y: { w: 0.82, s: [[0.12,-1.10],[0.40,-0.52],[0.74,-1.10],[0.40,-0.52],[0.32,0.02]] },
  Z: { w: 0.80, s: [[0.12,-1.08],[0.72,-1.10],[0.14,0.02],[0.78,-0.04]] },
};

const PUNCT = {
  '.': { w: 0.28, s: [[0.12,-0.06],[0.16,-0.02]] },
  ',': { w: 0.30, s: [[0.14,-0.06],[0.12,0.14],[0.06,0.22]] },
  ';': { w: 0.32, s: [[0.14,-0.06],[0.12,0.16],[0.06,0.22]], x: [[[0.16,-0.46],[0.18,-0.42]]] },
  ':': { w: 0.30, s: [[0.14,-0.46],[0.16,-0.42]], x: [[[0.14,-0.06],[0.16,-0.02]]] },
  '!': { w: 0.32, s: [[0.18,-1.04],[0.14,-0.28]], x: [[[0.13,-0.06],[0.15,-0.02]]] },
  '?': { w: 0.52, s: [[0.10,-0.88],[0.28,-1.10],[0.46,-0.92],[0.36,-0.64],[0.24,-0.46],[0.24,-0.28]], x: [[[0.24,-0.06],[0.26,-0.02]]] },
  "'": { w: 0.24, s: [[0.14,-1.04],[0.10,-0.78]] },
  '"': { w: 0.38, s: [[0.12,-1.04],[0.08,-0.78]], x: [[[0.26,-1.04],[0.22,-0.78]]] },
  '-': { w: 0.42, s: [[0.06,-0.32],[0.36,-0.34]] },
  '—': { w: 0.72, s: [[0.04,-0.32],[0.68,-0.34]] },
  '(': { w: 0.36, s: [[0.28,-1.06],[0.10,-0.52],[0.28,0.14]] },
  ')': { w: 0.36, s: [[0.08,-1.06],[0.26,-0.52],[0.08,0.14]] },
};

function getGlyph(ch) {
  if (LOWER[ch]) return { ...LOWER[ch], joins: true };
  if (UPPER[ch]) return { ...UPPER[ch], joins: false };
  if (PUNCT[ch]) return { ...PUNCT[ch], joins: false };
  return null;
}

// ── Word-to-Spline Builder (Continuous Connected Cursive + Organic Jitter) ───

/**
 * Convert a single word into an array of smoothed canvas strokes:
 *   { pts: [[x,y], ...], isFlourish: boolean }
 * Lowercase runs connect into one continuous stroke; capitals & crossbars/dots
 * are separate crisp pen-lifts.
 */
export function buildWordStrokes(word, startX, baselineY, scale, slant = 0.28, xStretch = 0.72) {
  const strokes = [];
  let curX = startX;
  let activeRun = [];
  const extras = [];

  // Gentle word-level baseline drift & wave (like an unassisted human wrist)
  const wordSlope = (Math.random() - 0.5) * 0.025;
  const wavePhase = Math.random() * Math.PI * 2;
  const wordSlant = slant + (Math.random() - 0.5) * 0.06;

  const toCanvas = (gx, gy, jitterX, jitterY, scaleJitter, letterSlant, waveY, isJoinPt) => {
    // Keep join endpoints tight so cursive ligatures stay connected, jitter interior control points more
    const ptJx = isJoinPt ? jitterX * 0.35 : jitterX + (Math.random() - 0.5) * scale * 0.075;
    const ptJy = isJoinPt ? jitterY * 0.35 : jitterY + (Math.random() - 0.5) * scale * 0.075;
    const sy = gy * scale * scaleJitter;
    const localX = curX + gx * scale * xStretch;
    const sx = localX - sy * letterSlant + ptJx;
    const slopeY = (localX - startX) * wordSlope;
    return [sx, baselineY + sy + slopeY + waveY + ptJy];
  };

  for (let i = 0; i < word.length; i++) {
    const ch = word[i];
    const g = getGlyph(ch);
    if (!g) {
      curX += scale * xStretch * 0.4;
      continue;
    }

    const jitterX = (Math.random() - 0.5) * scale * 0.045;
    const jitterY = (Math.random() - 0.5) * scale * 0.075;
    const scaleJitter = 0.90 + Math.random() * 0.20;
    const widthJitter = 0.92 + Math.random() * 0.16;
    const letterSlant = wordSlant + (Math.random() - 0.5) * 0.09;
    const waveY = Math.sin(wavePhase + i * 0.75) * scale * 0.04;

    const mapped = g.s.map(([gx, gy], ptIdx) =>
      toCanvas(gx * widthJitter, gy, jitterX, jitterY, scaleJitter, letterSlant, waveY, ptIdx === 0 || ptIdx === g.s.length - 1)
    );

    if (g.joins) {
      if (activeRun.length > 0) {
        activeRun.push(...mapped.slice(1));
      } else {
        activeRun = mapped;
      }
    } else {
      if (activeRun.length >= 2) {
        strokes.push({ pts: smoothChaikin(activeRun, 2), isDot: false });
        activeRun = [];
      }
      strokes.push({ pts: smoothChaikin(mapped, 2), isDot: mapped.length <= 2 });
    }

    if (g.x) {
      for (const ex of g.x) {
        const em = ex.map(([gx, gy]) =>
          toCanvas(gx * widthJitter, gy, jitterX, jitterY, scaleJitter, letterSlant, waveY, false)
        );
        extras.push({ pts: em.length > 2 ? smoothChaikin(em, 2) : em, isDot: em.length <= 2 });
      }
    }

    curX += g.w * scale * xStretch * widthJitter * 0.96;
  }

  if (activeRun.length >= 2) {
    strokes.push({ pts: smoothChaikin(activeRun, 2), isDot: false });
  }
  strokes.push(...extras);

  return { strokes, endX: curX };
}

export function measureWordWidth(word, scale, xStretch = 0.72) {
  let w = 0;
  for (const ch of word) {
    const g = getGlyph(ch);
    w += (g ? g.w : 0.4) * scale * xStretch * 0.96;
  }
  return w;
}

// ── Broad-Nib Goose-Quill Canvas Stroke Renderer ─────────────────────────────

const NIB_ANGLE = (-38 * Math.PI) / 180; // Classic Regency cut goose-quill angle

/**
 * Draw a smoothed stroke onto a 2D canvas with authentic goose-quill nib pressure:
 * thick on downstrokes, hairline on upstrokes & ligatures, subtle iron-gall ink variation.
 */
export function drawQuillStroke(ctx, pts, {
  minW = 0.75,
  maxW = 2.65,
  color = '#2a1a10',
  alpha = 0.90,
  isDot = false,
} = {}) {
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = color;
  ctx.globalAlpha = alpha;

  if (isDot) {
    ctx.lineWidth = maxW * 0.95;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    ctx.lineTo(pts[pts.length - 1][0], pts[pts.length - 1][1]);
    ctx.stroke();
    ctx.restore();
    return;
  }

  for (let i = 1; i < pts.length; i++) {
    const p = pts[i - 1];
    const q = pts[i];
    const dx = q[0] - p[0];
    const dy = q[1] - p[1];
    const segLen = Math.hypot(dx, dy);
    if (segLen < 0.05) continue;

    const ang = Math.atan2(dy, dx);
    // Broad-nib modulation + extra weight on downward strokes (dy > 0)
    const nibFactor = Math.abs(Math.sin(ang - NIB_ANGLE));
    const downBoost = dy > 0 ? 0.35 * (dy / segLen) : 0;
    const w = minW + (maxW - minW) * Math.min(1, nibFactor * 0.82 + downBoost);

    ctx.lineWidth = w;
    ctx.beginPath();
    ctx.moveTo(p[0], p[1]);
    ctx.lineTo(q[0], q[1]);
    ctx.stroke();
  }
  ctx.restore();
}
