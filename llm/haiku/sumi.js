/**
 * Zen Sumi-e & Washi Ink-Wash Renderer for Haiku.
 * Combines:
 *   - Handmade Washi rice paper (sugeta bamboo laid lines + kozo mulberry fibers)
 *   - Physical Xuan-paper capillary watercolor wash (whisper-light Kubelka-Munk absorption)
 *   - High-resolution layered misty mountain silhouettes (Hasegawa Tōhaku / Sesshū style)
 *   - Multi-bristle calligraphic brush strokes with flying-white (feibai) texture
 *   - Carved vermilion hanko seal
 */

import qrcode from 'https://cdn.jsdelivr.net/npm/qrcode-generator@1.4.4/+esm';

const SHARE_URL = 'https://mostlymaths.net/mica/llm/haiku';

function makeRng(seed) {
  let s = (seed >>> 0) || 1337;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2(ix, iy) {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function valueNoise2D(x, y) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function fbm1D(x, seed) {
  return (
    valueNoise2D(x * 1.0, seed * 0.13) * 0.55 +
    valueNoise2D(x * 2.3 + 17.1, seed * 0.27) * 0.30 +
    valueNoise2D(x * 5.1 - 8.4, seed * 0.41) * 0.15
  );
}

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// ── 1. Handmade Washi Paper ──────────────────────────────────────────────────

function drawWashiPaper(ctx, w, h, rng) {
  const bg = ctx.createRadialGradient(w * 0.46, h * 0.42, w * 0.06, w * 0.5, h * 0.5, Math.max(w, h) * 0.78);
  bg.addColorStop(0.0, '#f7f2e6');
  bg.addColorStop(0.62, '#ede4d0');
  bg.addColorStop(1.0, '#ddd0b4');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Warm tea-stained atmospheric clouds
  for (let i = 0; i < 12; i++) {
    const cx = rng() * w;
    const cy = rng() * h;
    const r = 90 + rng() * 200;
    const g = ctx.createRadialGradient(cx, cy, r * 0.1, cx, cy, r);
    const warm = rng() < 0.5;
    g.addColorStop(0, warm ? 'rgba(164, 132, 84, 0.04)' : 'rgba(255, 252, 242, 0.06)');
    g.addColorStop(1, 'rgba(164, 132, 84, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
  }

  // Delicate horizontal sugeta bamboo laid-paper screen lines
  ctx.strokeStyle = 'rgba(116, 92, 58, 0.028)';
  ctx.lineWidth = 1;
  for (let y = 0; y < h; y += 5) {
    ctx.beginPath();
    ctx.moveTo(0, y + (rng() - 0.5) * 0.5);
    ctx.lineTo(w, y + (rng() - 0.5) * 0.5);
    ctx.stroke();
  }

  // Embedded kozo mulberry fibers
  ctx.lineCap = 'round';
  for (let i = 0; i < 280; i++) {
    const x = rng() * w;
    const y = rng() * h;
    const len = 5 + rng() * 18;
    const a = rng() * Math.PI * 2;
    const bend = (rng() - 0.5) * 5;
    const mx = x + Math.cos(a) * len * 0.5 - Math.sin(a) * bend;
    const my = y + Math.sin(a) * len * 0.5 + Math.cos(a) * bend;
    const ex = x + Math.cos(a) * len;
    const ey = y + Math.sin(a) * len;
    ctx.strokeStyle = rng() < 0.55
      ? `rgba(255, 252, 244, ${0.18 + rng() * 0.22})`
      : `rgba(128, 102, 68, ${0.05 + rng() * 0.08})`;
    ctx.lineWidth = 0.5 + rng() * 0.7;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.quadraticCurveTo(mx, my, ex, ey);
    ctx.stroke();
  }
}

// ── 2. Layered Atmospheric Sumi-e Mountains (Hasegawa Tōhaku Mist) ───────────

function drawMistyMountains(ctx, w, h, seed, rng, indigoTint) {
  const layers = [
    { baseY: h * 0.72, amp: h * 0.16, freq: 2.1, alpha: 0.11, col: indigoTint ? [58, 72, 86] : [78, 74, 68] },
    { baseY: h * 0.80, amp: h * 0.12, freq: 2.8, alpha: 0.18, col: indigoTint ? [42, 52, 62] : [52, 48, 44] },
    { baseY: h * 0.88, amp: h * 0.08, freq: 3.6, alpha: 0.26, col: [34, 31, 28] },
  ];

  layers.forEach((L, idx) => {
    const [r, g, b] = L.col;
    const grad = ctx.createLinearGradient(0, L.baseY - L.amp, 0, h);
    grad.addColorStop(0.0, `rgba(${r}, ${g}, ${b}, ${(L.alpha * 1.15).toFixed(3)})`);
    grad.addColorStop(0.45, `rgba(${r}, ${g}, ${b}, ${(L.alpha * 0.72).toFixed(3)})`);
    grad.addColorStop(0.85, `rgba(${r}, ${g}, ${b}, ${(L.alpha * 0.14).toFixed(3)})`);
    grad.addColorStop(1.0, `rgba(${r}, ${g}, ${b}, 0)`);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(-10, h + 10);
    const phase = (seed % 97) * 0.1 + idx * 3.7;
    for (let x = -10; x <= w + 10; x += 6) {
      const u = x / w;
      // Gently rise toward the right or left so negative space stays open
      const envelope = 0.45 + 0.55 * Math.sin(u * Math.PI * (0.85 + idx * 0.15) + idx * 0.8);
      const n = fbm1D(u * L.freq + phase, seed + idx * 19);
      const y = L.baseY - n * L.amp * envelope;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(w + 10, h + 10);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.restore();
  });

  // Soft horizontal mist ribbon floating across the valley floor
  const mistY = h * 0.78;
  const mist = ctx.createLinearGradient(0, mistY - 26, 0, mistY + 34);
  mist.addColorStop(0, 'rgba(244, 238, 224, 0)');
  mist.addColorStop(0.5, 'rgba(244, 238, 224, 0.48)');
  mist.addColorStop(1, 'rgba(244, 238, 224, 0)');
  ctx.fillStyle = mist;
  ctx.fillRect(0, mistY - 26, w, 60);
}

// ── 3. Luminous Pale Moon & Night Wash ───────────────────────────────────────

function drawMoon(ctx, w, h, rng) {
  const mx = w * (0.76 + rng() * 0.08);
  const my = h * (0.20 + rng() * 0.06);
  const mr = 22 + rng() * 8;

  // Broad, whisper-soft indigo twilight cloud behind the moon
  const cloud = ctx.createRadialGradient(mx, my, mr * 0.9, mx, my, mr * 4.8);
  cloud.addColorStop(0.0, 'rgba(48, 60, 74, 0.13)');
  cloud.addColorStop(0.45, 'rgba(54, 66, 78, 0.06)');
  cloud.addColorStop(1.0, 'rgba(54, 66, 78, 0)');
  ctx.fillStyle = cloud;
  ctx.fillRect(mx - mr * 5, my - mr * 5, mr * 10, mr * 10);

  // Luminous pale washi moon disc
  const disc = ctx.createRadialGradient(mx - mr * 0.15, my - mr * 0.15, 2, mx, my, mr);
  disc.addColorStop(0.0, 'rgba(255, 252, 242, 0.92)');
  disc.addColorStop(0.82, 'rgba(248, 242, 228, 0.78)');
  disc.addColorStop(1.0, 'rgba(244, 236, 218, 0)');
  ctx.fillStyle = disc;
  ctx.beginPath();
  ctx.arc(mx, my, mr, 0, Math.PI * 2);
  ctx.fill();
}

// ── 4. Multi-Bristle Calligraphic Sumi Brush (Feibai Flying-White) ───────────

function drawSumiBrushCurve(ctx, pts, { baseWidth = 7, color = [34, 30, 26], alpha = 0.58, rng }) {
  // Interpolate smooth curve points via Catmull-Rom / midpoint sampling
  const dense = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(pts.length - 1, i + 2)];
    const steps = 16;
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      const t2 = t * t, t3 = t2 * t;
      const x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
      const y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
      dense.push([x, y]);
    }
  }
  dense.push(pts[pts.length - 1]);

  const [r, g, b] = color;
  const bristles = 8;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (let br = 0; br < bristles; br++) {
    const offsetFrac = (br / (bristles - 1) - 0.5) * 2;
    const bristleFade = 1 - Math.abs(offsetFrac) * 0.48;
    const dryEnd = Math.floor(dense.length * (Math.abs(offsetFrac) > 0.55 ? (0.58 + rng() * 0.36) : 1.0));
    if (dryEnd < 2) continue;

    // Draw each bristle as a smooth continuous ink ribbon (no segmented dots!)
    const segs = 4;
    for (let s = 0; s < segs; s++) {
      const i0 = Math.floor((s / segs) * (dryEnd - 1));
      const i1 = Math.min(dryEnd - 1, Math.floor(((s + 1) / segs) * (dryEnd - 1)) + 1);
      if (i1 <= i0) continue;
      const uMid = (i0 + i1) / (2 * dense.length);
      const widthAtU = baseWidth * (1.02 - uMid * 0.78);
      const a = (alpha * bristleFade * (1 - uMid * 0.22)) / 3.0;

      ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
      ctx.lineWidth = Math.max(0.55, widthAtU * 0.28);
      ctx.beginPath();
      for (let i = i0; i <= i1; i++) {
        const p = dense[i];
        const prev = dense[Math.max(0, i - 1)];
        const next = dense[Math.min(dense.length - 1, i + 1)];
        const ang = Math.atan2(next[1] - prev[1], next[0] - prev[0]) + Math.PI / 2;
        const u = i / dense.length;
        const off = offsetFrac * baseWidth * (1.02 - u * 0.78) * 0.48;
        const px = p[0] + Math.cos(ang) * off;
        const py = p[1] + Math.sin(ang) * off;
        if (i === i0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
  }
  ctx.restore();
}

function drawPlumOrBambooBranch(ctx, w, h, rng, hasBlossom) {
  const x0 = w + 8;
  const y0 = h * (0.14 + rng() * 0.10);
  const pts = [
    [x0, y0],
    [w * 0.84, y0 + h * 0.05],
    [w * 0.70, y0 + h * 0.10],
    [w * 0.57, y0 + h * 0.07],
    [w * 0.46, y0 + h * 0.12],
  ];
  drawSumiBrushCurve(ctx, pts, { baseWidth: 6.5, color: [36, 31, 27], alpha: 0.68, rng });

  // Delicate upward secondary shoot
  const twig1 = [
    pts[1],
    [pts[1][0] - 28, pts[1][1] - 22],
    [pts[1][0] - 64, pts[1][1] - 32],
  ];
  drawSumiBrushCurve(ctx, twig1, { baseWidth: 3.0, color: [42, 36, 31], alpha: 0.55, rng });

  // Delicate drooping shoot
  const twig2 = [
    pts[2],
    [pts[2][0] - 22, pts[2][1] + 24],
    [pts[2][0] - 54, pts[2][1] + 36],
  ];
  drawSumiBrushCurve(ctx, twig2, { baseWidth: 2.6, color: [44, 38, 33], alpha: 0.50, rng });

  const nodes = [pts[2], pts[3], pts[4], twig1[2], twig2[2]];
  if (hasBlossom) {
    // Soft vermilion/rose watercolor blossom buds
    for (const [nx, ny] of nodes) {
      const count = 2 + Math.floor(rng() * 3);
      for (let k = 0; k < count; k++) {
        const bx = nx + (rng() - 0.5) * 28;
        const by = ny + (rng() - 0.5) * 22;
        const br = 3.5 + rng() * 4.0;
        const g = ctx.createRadialGradient(bx, by, 0.5, bx, by, br);
        g.addColorStop(0, 'rgba(176, 46, 38, 0.52)');
        g.addColorStop(0.65, 'rgba(186, 62, 52, 0.24)');
        g.addColorStop(1, 'rgba(186, 62, 52, 0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  } else {
    // Graceful sumi-e bamboo / willow leaves (single tapered flick strokes!)
    for (const [nx, ny] of nodes) {
      const leaves = 3 + Math.floor(rng() * 3);
      for (let k = 0; k < leaves; k++) {
        const lx = nx + (rng() - 0.5) * 18;
        const ly = ny + (rng() - 0.5) * 14;
        const ang = Math.PI * (0.62 + rng() * 0.55);
        const len = 18 + rng() * 18;
        const mid = [lx + Math.cos(ang - 0.14) * len * 0.5, ly + Math.sin(ang - 0.14) * len * 0.5];
        const tip = [lx + Math.cos(ang) * len, ly + Math.sin(ang) * len];
        drawSumiBrushCurve(ctx, [[lx, ly], mid, tip], {
          baseWidth: 3.4,
          color: [38, 44, 38],
          alpha: 0.42 + rng() * 0.18,
          rng,
        });
      }
    }
  }
}

function drawRainMist(ctx, w, h, rng) {
  ctx.save();
  ctx.lineCap = 'round';
  for (let i = 0; i < 18; i++) {
    const x = w * (0.06 + rng() * 0.88);
    const y = h * (0.04 + rng() * 0.52);
    const len = 34 + rng() * 52;
    const g = ctx.createLinearGradient(x, y, x - len * 0.18, y + len);
    g.addColorStop(0, 'rgba(66, 78, 92, 0)');
    g.addColorStop(0.5, `rgba(66, 78, 92, ${(0.06 + rng() * 0.07).toFixed(3)})`);
    g.addColorStop(1, 'rgba(66, 78, 92, 0)');
    ctx.strokeStyle = g;
    ctx.lineWidth = 0.8 + rng() * 0.6;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x - len * 0.18, y + len);
    ctx.stroke();
  }
  ctx.restore();
}

function drawQrHankoSeal(ctx, url, x, y, size) {
  try {
    const qr = qrcode(0, 'M');
    qr.addData(url);
    qr.make();
    const n = qr.getModuleCount();
    const pad = 5;
    const inner = size - pad * 2;
    const cell = inner / n;

    ctx.save();
    ctx.translate(x + size / 2, y + size / 2);
    ctx.rotate(-0.03);
    ctx.translate(-size / 2, -size / 2);

    ctx.fillStyle = 'rgba(248, 243, 232, 0.88)';
    ctx.beginPath();
    ctx.roundRect(0, 0, size, size, 3);
    ctx.fill();

    ctx.strokeStyle = 'rgba(166, 32, 24, 0.88)';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.roundRect(1, 1, size - 2, size - 2, 3);
    ctx.stroke();

    ctx.fillStyle = '#9e1f18';
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        if (qr.isDark(r, c)) {
          ctx.fillRect(pad + c * cell, pad + r * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
    }
    ctx.restore();
  } catch (e) {
    console.warn('QR seal skipped:', e);
  }
}

// ── 5. Additional Sumi-e Compositions (Fuji Peak, Bamboo, Willow, Ensō) ──────

function drawSteepMountain(ctx, w, h, rng, indigoTint) {
  const peakX = w * (0.68 + rng() * 0.12);
  const peakY = h * (0.26 + rng() * 0.08);
  const baseY = h * 0.90;
  const col = indigoTint ? [44, 54, 64] : [48, 44, 39];
  const seed = Math.floor(rng() * 10000);

  // Organic asymmetric ridge sculpted with multi-octave fBm (no pyramid edges!)
  const grad = ctx.createLinearGradient(0, peakY, 0, baseY);
  grad.addColorStop(0.0, `rgba(${col[0]}, ${col[1]}, ${col[2]}, 0.30)`);
  grad.addColorStop(0.55, `rgba(${col[0]}, ${col[1]}, ${col[2]}, 0.14)`);
  grad.addColorStop(1.0, `rgba(${col[0]}, ${col[1]}, ${col[2]}, 0.0)`);

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(-10, baseY);
  const halfSpan = w * 0.48;
  for (let x = -10; x <= w + 10; x += 5) {
    const dx = (x - peakX) / halfSpan;
    // Broad Gaussian-like mountain shoulder + secondary crag + rocky fBm irregularity
    const mainPeak = Math.exp(-dx * dx * 3.4);
    const shoulder = 0.48 * Math.exp(-Math.pow(dx + 0.48, 2) * 5.2);
    const crag = 0.32 * Math.exp(-Math.pow(dx - 0.36, 2) * 7.5);
    const profile = Math.min(1.05, mainPeak + shoulder + crag);
    const rockNoise = (fbm1D(x * 0.018, seed) - 0.45) * 34 * profile;
    const y = baseY - (baseY - peakY) * profile + rockNoise;
    ctx.lineTo(x, y);
  }
  ctx.lineTo(w + 10, baseY);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Soft mist band dissolving the mountain's waist
  const mistY = peakY + (baseY - peakY) * 0.62;
  const mist = ctx.createLinearGradient(0, mistY - 28, 0, mistY + 36);
  mist.addColorStop(0, 'rgba(244, 238, 224, 0)');
  mist.addColorStop(0.5, 'rgba(244, 238, 224, 0.52)');
  mist.addColorStop(1, 'rgba(244, 238, 224, 0)');
  ctx.fillStyle = mist;
  ctx.fillRect(0, mistY - 28, w, 64);
  ctx.restore();
}

function drawBambooGrove(ctx, w, h, rng) {
  const stalks = [
    { x: w * 0.84, lean: -0.06, width: 7.5, alpha: 0.55 },
    { x: w * 0.74, lean: -0.10, width: 5.2, alpha: 0.36 },
    { x: w * 0.91, lean: -0.04, width: 4.5, alpha: 0.28 },
  ];

  for (const st of stalks) {
    const segs = 5;
    const segH = (h + 20) / segs;
    let cx = st.x;
    let cy = h + 10;

    for (let s = 0; s < segs; s++) {
      const nx = cx + st.lean * segH + (rng() - 0.5) * 6;
      const ny = cy - segH;
      drawSumiBrushCurve(ctx, [[cx, cy], [(cx + nx) * 0.5, (cy + ny) * 0.5], [nx, ny]], {
        baseWidth: st.width * (1 - s * 0.08),
        color: [34, 40, 34],
        alpha: st.alpha,
        rng,
      });

      // Crisp bamboo joint node
      ctx.save();
      ctx.strokeStyle = `rgba(30, 34, 28, ${(st.alpha * 0.65).toFixed(3)})`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(nx - st.width * 0.75, ny + 1);
      ctx.lineTo(nx + st.width * 0.75, ny - 1);
      ctx.stroke();
      ctx.restore();

      // Clusters of sharp flicked bamboo leaves on upper joints
      if (s >= 2) {
        const nLeaves = 3 + Math.floor(rng() * 3);
        for (let k = 0; k < nLeaves; k++) {
          const dir = rng() < 0.7 ? -1 : 1;
          const ang = dir < 0 ? Math.PI * (0.68 + rng() * 0.45) : -Math.PI * (0.1 + rng() * 0.35);
          const len = 24 + rng() * 24;
          const mid = [nx + Math.cos(ang - 0.1) * len * 0.5, ny + Math.sin(ang - 0.1) * len * 0.5];
          const tip = [nx + Math.cos(ang) * len, ny + Math.sin(ang) * len];
          drawSumiBrushCurve(ctx, [[nx, ny], mid, tip], {
            baseWidth: 3.4,
            color: [34, 42, 34],
            alpha: st.alpha * 0.85,
            rng,
          });
        }
      }
      cx = nx;
      cy = ny;
    }
  }
}

function drawReedsAndGeese(ctx, w, h, rng) {
  // Tall slender waterside reeds rising from lower-right
  for (let i = 0; i < 6; i++) {
    const bx = w * (0.66 + i * 0.048) + (rng() - 0.5) * 14;
    const by = h + 6;
    const tall = h * (0.28 + rng() * 0.24);
    const lean = -18 - rng() * 26;
    const pts = [
      [bx, by],
      [bx + lean * 0.25, by - tall * 0.38],
      [bx + lean * 0.65, by - tall * 0.72],
      [bx + lean, by - tall],
    ];
    drawSumiBrushCurve(ctx, pts, {
      baseWidth: 2.6 + rng() * 1.2,
      color: [36, 40, 34],
      alpha: 0.34 + rng() * 0.20,
      rng,
    });
  }

  // Tiny distant wild geese gliding across the upper-right sky
  ctx.save();
  ctx.lineCap = 'round';
  const gx0 = w * (0.62 + rng() * 0.14);
  const gy0 = h * (0.18 + rng() * 0.10);
  const count = 3 + Math.floor(rng() * 3);
  for (let i = 0; i < count; i++) {
    const gx = gx0 + i * (16 + rng() * 8) - (i % 2) * 5;
    const gy = gy0 + i * (7 + rng() * 5);
    const span = 5.5 + rng() * 3.5;
    ctx.strokeStyle = `rgba(38, 35, 32, ${(0.45 - i * 0.05).toFixed(2)})`;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(gx - span, gy + 2);
    ctx.quadraticCurveTo(gx - span * 0.4, gy - 2.5, gx, gy);
    ctx.quadraticCurveTo(gx + span * 0.4, gy - 2.5, gx + span, gy + 1.5);
    ctx.stroke();
  }
  ctx.restore();
}

export function paintSumiScroll(canvas, poemText = '') {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(320, Math.round(rect.width || canvas.width / dpr));
  const h = Math.max(380, Math.round(rect.height || canvas.height / dpr));
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const seed = hashString(poemText || String(Date.now()));
  const rng = makeRng(seed);
  const low = poemText.toLowerCase();

  const hasMoon = /moon|night|star|dark|frost|winter|snow|cold/.test(low);
  const hasBlossom = /blossom|cherry|plum|flower|rose|petal|spring|autumn|maple|red/.test(low);
  const hasRain = /rain|mist|fog|river|pond|sea|water|cloud|storm|wet/.test(low);
  const hasMountain = /mountain|hill|peak|ridge|summit|snow|valley|cliff/.test(low);
  const hasBamboo = /bamboo|stalk|forest|woods|pine/.test(low);
  const hasReeds = /reed|grass|pond|stream|river|goose|geese|bird|lake|wind/.test(low);

  // 1. Handmade Washi paper
  drawWashiPaper(ctx, w, h, rng);

  // 2. Pick one of 4 clean sumi-e compositions
  let scene;
  if (hasMountain) scene = 'fuji';
  else if (hasBamboo) scene = 'bamboo';
  else if (hasBlossom) scene = 'branch';
  else if (hasReeds) scene = 'reeds';
  else {
    const scenes = ['fuji', 'bamboo', 'reeds', 'branch'];
    scene = scenes[seed % scenes.length];
  }

  // Soft horizon mist
  drawMistyMountains(ctx, w, h, seed, rng, hasRain || hasMoon);
  if (hasMoon) {
    drawMoon(ctx, w, h, rng);
  }
  if (hasRain) {
    drawRainMist(ctx, w, h, rng);
  }

  if (scene === 'fuji') {
    drawSteepMountain(ctx, w, h, rng, hasRain || hasMoon);
  } else if (scene === 'bamboo') {
    drawBambooGrove(ctx, w, h, rng);
  } else if (scene === 'reeds') {
    drawReedsAndGeese(ctx, w, h, rng);
  } else {
    drawPlumOrBambooBranch(ctx, w, h, rng, hasBlossom);
  }

  // Vermilion red-seal QR chop in lower-right corner
  const qrSize = 58;
  drawQrHankoSeal(ctx, SHARE_URL, w - qrSize - 24, h - qrSize - 24, qrSize);
}
