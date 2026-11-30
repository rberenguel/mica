import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs';
import { loadTokenizer } from '../tokenizer.js';
import {
  buildWordStrokes,
  drawQuillStroke,
  measureWordWidth,
  pathLength,
  truncatePts,
} from './cursive.js';

// ── Model & Poetic Constants ─────────────────────────────────────────────────

const MODEL_PATH     = '../keats_looped_v3.onnx';
const TOKENIZER_PATH = '../tokenizer_v3.json';
const KEATS_TAG_ID   = 2;
const EOT_ID         = 0;
const BLOCK_SIZE     = 512;
const REP_PENALTY    = 1.18;
const BAD_CHARS      = ['¬', '^', '■', '<|'];

const SONNET_FORMS = {
  shakespeare: {
    scheme: 'ABABCDCDEFEFGG',
    breaks: new Set([4, 8, 12]),
    indent: new Set([13, 14]),
    caption: 'Shakespearean Sonnet · ABAB CDCD EFEF GG',
  },
  petrarchan: {
    scheme: 'ABBAABBACDCDCD',
    breaks: new Set([8]),
    indent: new Set(),
    caption: 'Petrarchan Sonnet · ABBAABBA CDCDCD',
  },
  ode: {
    scheme: null,
    breaks: new Set(),
    indent: new Set(),
    caption: 'Free Romantic Ode',
  },
};

const KEATS_HAUNTS = [
  'WENTWORTH PLACE · HAMPSTEAD',
  'PIAZZA DI SPAGNA · ROME',
  'WINCHESTER · SEPTEMBER 1819',
  'SHANKLIN · ISLE OF WIGHT',
  'TEIGNMOUTH · DEVONSHIRE',
  'BOX HILL · SURREY',
];

const ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII'];
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ── Vellum Cursive Canvas & Live By-Stroke Animator ──────────────────────────

let canvasW = 650;
let canvasH = 680;
let committedStrokes = []; // { pts, color, minW, maxW, isDot }
let cursorX = 56;
let cursorY = 128;

const MARGIN_LEFT = 54;
const MARGIN_RIGHT = 48;
const TOP_START_Y = 140;
const LINE_STEP = 41;
const STANZA_GAP = 20;
const GLYPH_SCALE = 23.0;
const X_STRETCH = 0.72;
const INK_MIN_W = 0.45;
const INK_MAX_W = 1.62;

function setupVellumCanvas() {
  const vellum = $('vellum');
  const canvas = $('vellum-canvas');
  if (!vellum || !canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = vellum.getBoundingClientRect();
  canvasW = rect.width;
  canvasH = rect.height;
  canvas.width = Math.round(canvasW * dpr);
  canvas.height = Math.round(canvasH * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  redrawAllStrokes();
}

function drawRuledLines(ctx) {
  ctx.save();
  ctx.strokeStyle = 'rgba(130, 92, 46, 0.11)';
  ctx.lineWidth = 0.7;
  for (let y = TOP_START_Y + 3; y < canvasH - 72; y += LINE_STEP) {
    ctx.beginPath();
    ctx.moveTo(MARGIN_LEFT - 10, y);
    ctx.lineTo(canvasW - MARGIN_RIGHT + 10, y);
    ctx.stroke();
  }
  ctx.restore();
}

function redrawAllStrokes(activeStroke = null, activeT = 1) {
  const canvas = $('vellum-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvasW, canvasH);
  drawRuledLines(ctx);

  for (const st of committedStrokes) {
    drawQuillStroke(ctx, st.pts, {
      minW: st.minW,
      maxW: st.maxW,
      color: st.color,
      alpha: st.alpha ?? 0.88,
      isDot: st.isDot,
    });
  }

  if (activeStroke && activeT > 0) {
    const sub = truncatePts(activeStroke.pts, activeT);
    drawQuillStroke(ctx, sub, {
      minW: activeStroke.minW,
      maxW: activeStroke.maxW,
      color: activeStroke.wetColor || '#140a04',
      alpha: 0.96,
      isDot: activeStroke.isDot,
    });
    const tip = sub[sub.length - 1];
    if (tip) {
      moveQuillTo(tip[0], tip[1], (Math.random() - 0.5) * 4);
    }
  }
}

function moveQuillTo(x, y, tiltDeg = 0) {
  const nib = $('quill-nib');
  if (!nib) return;
  nib.classList.add('writing');
  nib.style.transform = `translate(${(x - 3).toFixed(1)}px, ${(y - 79).toFixed(1)}px) rotate(${tiltDeg.toFixed(1)}deg)`;
}

function hideQuill() {
  const nib = $('quill-nib');
  if (nib) nib.classList.remove('writing');
}

function clearCanvas() {
  committedStrokes = [];
  cursorX = MARGIN_LEFT;
  cursorY = TOP_START_Y;
  $('canvas-stage').style.minHeight = '680px';
  setupVellumCanvas();
}

function ensureCanvasHeight(neededY) {
  if (neededY + 110 > canvasH) {
    const stage = $('canvas-stage');
    const extra = Math.ceil(neededY + 140 - canvasH);
    const curMin = parseInt(stage.style.minHeight || '680', 10);
    stage.style.minHeight = (curMin + extra) + 'px';
    setupVellumCanvas();
  }
}

/** Animate a single smoothed cursive stroke progressively using requestAnimationFrame. */
function animateStroke(strokeObj, speedPxPerSec = 420) {
  return new Promise((resolve) => {
    const len = Math.max(4, pathLength(strokeObj.pts));
    const durMs = Math.max(24, Math.min(360, (len / speedPxPerSec) * 1000));
    const t0 = performance.now();

    function frame(now) {
      if (stopRequested) {
        committedStrokes.push(strokeObj);
        redrawAllStrokes();
        resolve();
        return;
      }
      const prog = Math.min(1, (now - t0) / durMs);
      if (prog < 1) {
        redrawAllStrokes(strokeObj, prog);
        requestAnimationFrame(frame);
      } else {
        committedStrokes.push(strokeObj);
        redrawAllStrokes();
        resolve();
      }
    }
    requestAnimationFrame(frame);
  });
}

/** Write words onto the current line (or a new line) in tall, fine-nibbed cursive! */
async function inscribeCursiveLine(lineText, {
  indentPx = 0,
  blankBefore = false,
  isFirstLine = false,
  continueLine = false,
  instant = false,
} = {}) {
  if (!continueLine) {
    if (blankBefore) cursorY += STANZA_GAP;
    if (!isFirstLine) cursorY += LINE_STEP;
    ensureCanvasHeight(cursorY);
    cursorX = MARGIN_LEFT + indentPx;
  }

  const maxLineX = canvasW - MARGIN_RIGHT;
  const words = lineText.trim().split(/\s+/).filter(Boolean);
  const scale = GLYPH_SCALE;
  const spaceW = scale * X_STRETCH * 0.56;

  for (let wi = 0; wi < words.length; wi++) {
    if (stopRequested) break;
    const word = words[wi];
    const wordW = measureWordWidth(word, scale, X_STRETCH);

    if ((wi > 0 || continueLine) && cursorX + wordW > maxLineX) {
      cursorY += LINE_STEP * 0.90;
      ensureCanvasHeight(cursorY);
      cursorX = MARGIN_LEFT + indentPx + 18;
    }

    if (isFirstLine && !continueLine && wi === 0 && word.length > 0) {
      const capBuilt = buildWordStrokes(word[0], cursorX, cursorY, scale * 1.42, 0.22, X_STRETCH * 1.05);
      for (const st of capBuilt.strokes) {
        const obj = {
          pts: st.pts,
          minW: 0.7,
          maxW: 2.35,
          color: '#8c241b',
          wetColor: '#a6261b',
          alpha: 0.92,
          isDot: st.isDot,
        };
        if (instant) committedStrokes.push(obj);
        else await animateStroke(obj, 340);
      }
      cursorX = capBuilt.endX + 1;
      if (word.length > 1) {
        const rest = buildWordStrokes(word.slice(1), cursorX, cursorY, scale, 0.28, X_STRETCH);
        for (const st of rest.strokes) {
          const obj = { pts: st.pts, minW: INK_MIN_W, maxW: INK_MAX_W, color: '#2b1b10', isDot: st.isDot };
          if (instant) committedStrokes.push(obj);
          else await animateStroke(obj, 540);
        }
        cursorX = rest.endX + spaceW;
      } else {
        cursorX += spaceW;
      }
    } else {
      const built = buildWordStrokes(word, cursorX, cursorY, scale, 0.28, X_STRETCH);
      for (const st of built.strokes) {
        const obj = { pts: st.pts, minW: INK_MIN_W, maxW: INK_MAX_W, color: '#2b1b10', isDot: st.isDot };
        if (instant) committedStrokes.push(obj);
        else await animateStroke(obj, 560);
      }
      cursorX = built.endX + spaceW;
    }

    if (!instant) await sleep(22);
  }

  if (instant) redrawAllStrokes();
}

// ── Phonetic Rhyme & Syllable Engine (mirrors generate_keats.py) ─────────────

const VOWEL_GROUP_RE = /[aeiouy]+/gi;
const WORD_RE = /[a-zA-Z']+/g;
const WORD_TOK_RE = /^ [a-zA-Z]{2,}$/;
const SHORT_VALID = new Set(['be', 'me', 'he', 'we', 'by', 'my', 'so', 'go', 'no', 'do', 'to', 'in', 'on', 'up']);
const STOP_FRAGS = new Set(['com', 'aw', 'sto', 'ing', 'ed', 'er', 'es', 'ly', 'ti', 'th', 'wh', 'ch', 'sh', 'qu']);

const PHONETIC_RULES = [
  [/eigh$/, 'AY'], [/igh$/, 'AY_I'], [/ight$/, 'AYT'], [/ite$/, 'AYT'],
  [/ign$/, 'AYN'], [/ine$/, 'AYN'], [/ain$/, 'EYN'], [/ane$/, 'EYN'],
  [/ay$/, 'EY'], [/ey$/, 'EY'], [/air$/, 'EHR'], [/are$/, 'EHR'],
  [/ear$/, 'EER'], [/ere$/, 'EER'], [/eer$/, 'EER'],
  [/ore$/, 'OAR'], [/oar$/, 'OAR'], [/oor$/, 'OAR'], [/our$/, 'OAR'],
  [/ow$/, 'OH'], [/oe$/, 'OH'], [/ew$/, 'OO'], [/ue$/, 'OO'], [/oo$/, 'OO'],
  [/all$/, 'AWL'], [/awl$/, 'AWL'], [/ee([a-z]?)$/, 'EE$1'], [/ea([a-z]?)$/, 'EE$1'],
  [/([aeiou])([bcdfghjklmnpqrstvwxz])e$/, '$1$2_LONG'],
];

function countWordSyllables(word) {
  let w = word.toLowerCase().replace(/[^a-z]/g, '');
  if (!w) return 0;
  if (w.length <= 3) return 1;
  if (w.endsWith('e') && !w.endsWith('le') && !w.endsWith('ye') && !w.endsWith('ee')) {
    w = w.slice(0, -1);
  }
  const m = w.match(VOWEL_GROUP_RE);
  return Math.max(1, m ? m.length : 1);
}

function countLineSyllables(line) {
  const words = line.match(WORD_RE) || [];
  return words.reduce((s, w) => s + countWordSyllables(w), 0);
}

function phoneticRhymeKey(line) {
  const words = (line.toLowerCase().match(WORD_RE) || []);
  if (!words.length) return ['', ''];
  const w = words[words.length - 1].replace(/'/g, '');
  if (w.length < 2) return [w, w];
  for (const [pat, repl] of PHONETIC_RULES) {
    const m = w.match(pat);
    if (m) return [w, w.slice(m.index).replace(pat, repl)];
  }
  const vm = w.match(/([aeiouy][a-z]*)$/);
  let tail = vm ? vm[1] : w.slice(-2);
  if (tail.length === 1 && w.length >= 2) tail = w.slice(-2);
  return [w, tail];
}

function buildRhymeIndex(tok) {
  const rhymeToIds = new Map();
  const idToWord = new Map();
  const badIds = [1, 2];
  const nlIds = [];
  const punctEndIds = [];

  for (const idStr of Object.keys(tok.idToToken)) {
    const tid = Number(idStr);
    const s = tok.decode([tid]);
    if (BAD_CHARS.some((c) => s.includes(c))) {
      badIds.push(tid);
      continue;
    }
    if (s.includes('\n') && s.trim() === '') nlIds.push(tid);
    if (['.', ',', ';', '!', '?', ':'].includes(s)) punctEndIds.push(tid);
    if (WORD_TOK_RE.test(s)) {
      const [w, key] = phoneticRhymeKey(s);
      if (!w || !key || STOP_FRAGS.has(w)) continue;
      if (w.length === 2 && !SHORT_VALID.has(w)) continue;
      if (!rhymeToIds.has(key)) rhymeToIds.set(key, []);
      rhymeToIds.get(key).push(tid);
      idToWord.set(tid, w);
    }
  }
  return { rhymeToIds, idToWord, badIds, nlIds, punctEndIds };
}

// ── ONNX Inference & Sampling ────────────────────────────────────────────────

async function runModel(session, ids) {
  const seq = ids.length > BLOCK_SIZE
    ? [KEATS_TAG_ID, ...ids.slice(-(BLOCK_SIZE - 1))]
    : ids;
  const T = seq.length;
  const input = new ort.Tensor('int64', BigInt64Array.from(seq, BigInt), [1, T]);
  const res = await session.run({ input_ids: input });
  const tensor = res.logits;
  const data = tensor.data;
  if (tensor.dims.length === 2) return data.slice();
  const V = Number(tensor.dims[tensor.dims.length - 1]);
  return data.slice((T - 1) * V, T * V);
}

function logSoftmaxAt(logits, idx) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
  return logits[idx] - max - Math.log(sum);
}

function sampleTopK(logits, temperature, topK = 45) {
  const n = logits.length;
  let cutoff = -Infinity;
  if (topK > 0 && topK < n) {
    const sorted = Float32Array.from(logits).sort((a, b) => b - a);
    cutoff = sorted[topK - 1];
  }
  const scaled = new Float32Array(n);
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] >= cutoff ? logits[i] / temperature : -Infinity;
    scaled[i] = v;
    if (v > max) max = v;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    scaled[i] = scaled[i] === -Infinity ? 0 : Math.exp(scaled[i] - max);
    sum += scaled[i];
  }
  let r = Math.random() * sum;
  for (let i = 0; i < n; i++) {
    r -= scaled[i];
    if (r <= 0) return i;
  }
  return n - 1;
}

async function sampleOneLine(session, tok, idxData, prefixIds, opts) {
  const { needRhyme, targetWord, targetKey, candRhymeIds, temperature, rhymeBoost, initialText = '' } = opts;
  const { badIds, nlIds, punctEndIds } = idxData;

  const ids = prefixIds.slice();
  const lineTokens = [];
  const lps = [];
  let rhymeLanded = false;

  for (let step = 0; step < 22; step++) {
    if (stopRequested) break;
    const rawLogits = await runModel(session, ids);
    const logits = rawLogits.slice();

    for (const bid of badIds) if (bid < logits.length) logits[bid] = -Infinity;
    logits[EOT_ID] = -Infinity;

    const seen = new Set();
    for (let j = Math.max(1, ids.length - 64); j < ids.length; j++) {
      const t = ids[j];
      if (seen.has(t)) continue;
      seen.add(t);
      if (logits[t] > 0) logits[t] /= REP_PENALTY;
      else logits[t] *= REP_PENALTY;
    }

    const curLine = initialText + tok.decode(lineTokens);
    const syls = countLineSyllables(curLine);

    if (syls < 8) {
      for (const nid of nlIds) logits[nid] -= 8.0;
    }
    if (needRhyme && !rhymeLanded && syls >= 8 && syls <= 10 && candRhymeIds.length) {
      const boost = syls === 8 ? rhymeBoost : rhymeBoost + 1.8;
      for (const rid of candRhymeIds) logits[rid] += boost;
    }
    if (rhymeLanded) {
      if (!/[.,;!?:]$/.test(curLine.trimEnd())) {
        for (const nid of nlIds) logits[nid] += 5.0;
        for (const pid of punctEndIds) logits[pid] += 2.5;
      } else {
        ids.push(...tok.encode('\n'));
        break;
      }
    } else if (syls >= 10) {
      if (syls >= 11) {
        ids.push(...tok.encode('\n'));
        break;
      }
      for (const nid of nlIds) logits[nid] += 4.5;
    }

    const nxt = sampleTopK(logits, temperature, 45);
    lps.push(logSoftmaxAt(rawLogits, nxt));
    const tokStr = tok.decode([nxt]);
    ids.push(nxt);

    if (tokStr.includes('\n')) {
      if (tokStr.split('\n')[0]) lineTokens.push(nxt);
      break;
    }
    lineTokens.push(nxt);
    if (needRhyme && candRhymeIds.includes(nxt)) rhymeLanded = true;
    await sleep(0);
  }

  let text = tok.decode(lineTokens).replace(/\n/g, '').trim();
  if (text && !initialText) text = text[0].toUpperCase() + text.slice(1);
  const fullLineText = initialText ? (initialText.trimEnd() + ' ' + text).trim() : text;
  const [wEnd, kEnd] = phoneticRhymeKey(fullLineText);
  const rhymed = Boolean(needRhyme && kEnd && kEnd === targetKey && wEnd !== targetWord);
  const avgLp = lps.length ? lps.reduce((a, b) => a + b, 0) / lps.length : -10;
  if (!nlIds.includes(ids[ids.length - 1])) ids.push(...tok.encode('\n'));
  return { newIds: ids.slice(prefixIds.length), text, fullLineText, avgLp, rhymed };
}

// ── State & Main Inscription Loop ────────────────────────────────────────────

let session = null;
let tokenizer = null;
let indexData = null;
let currentForm = 'shakespeare';
let isRunning = false;
let stopRequested = false;
let folioNum = 1;
let lastPlainPoem = '';

function setStatus(msg) {
  $('status-text').textContent = msg;
}

async function onInscribe() {
  if (!session || !tokenizer || isRunning) return;

  let opening = $('opening-input').value.trim();
  if (!opening) {
    opening = 'The';
  }
  opening = opening[0].toUpperCase() + opening.slice(1);

  const temperature = parseFloat($('temperature').value);
  const formCfg = SONNET_FORMS[currentForm];

  isRunning = true;
  stopRequested = false;
  $('inscribe-btn').disabled = true;
  $('clear-btn').disabled = true;
  $('stop-btn').disabled = false;

  clearCanvas();
  const plainLines = [];
  lastPlainPoem = opening;

  try {
    setStatus('Inscribing opening…');
    await inscribeCursiveLine(opening, { isFirstLine: true });

    if (currentForm === 'ode') {
      setStatus('Composing an ode…');
      const isFullLine = countLineSyllables(opening) >= 8;
      const ids = [KEATS_TAG_ID, ...tokenizer.encode(isFullLine ? opening + '\n' : opening)];
      let lineBuf = '';
      let prev = tokenizer.decode(ids.slice(1));
      let continuingFirst = !isFullLine;
      plainLines.push(opening);

      for (let i = 0; i < 150; i++) {
        if (stopRequested) break;
        const logits = await runModel(session, ids);
        for (const bid of indexData.badIds) if (bid < logits.length) logits[bid] = -Infinity;
        if (i < 24) logits[EOT_ID] = -Infinity;
        const seen = new Set();
        for (let j = Math.max(1, ids.length - 48); j < ids.length; j++) {
          const t = ids[j];
          if (seen.has(t)) continue;
          seen.add(t);
          if (logits[t] > 0) logits[t] /= REP_PENALTY;
          else logits[t] *= REP_PENALTY;
        }
        const nxt = sampleTopK(logits, temperature, 45);
        if (nxt === EOT_ID && i >= 24) break;
        ids.push(nxt);
        const full = tokenizer.decode(ids.slice(1));
        if (full.length > prev.length) {
          lineBuf += full.slice(prev.length);
          prev = full;
          if (lineBuf.includes('\n')) {
            const parts = lineBuf.split('\n');
            lineBuf = parts.pop();
            for (const ln of parts) {
              const clean = ln.trim();
              if (clean) {
                if (continuingFirst) {
                  plainLines[0] = (plainLines[0] + ' ' + clean).trim();
                  await inscribeCursiveLine(clean, { continueLine: true });
                  continuingFirst = false;
                } else {
                  plainLines.push(clean);
                  await inscribeCursiveLine(clean);
                }
                lastPlainPoem = plainLines.join('\n');
              }
            }
          }
        }
      }
      if (lineBuf.trim() && !stopRequested) {
        if (continuingFirst) {
          plainLines[0] = (plainLines[0] + ' ' + lineBuf.trim()).trim();
          await inscribeCursiveLine(lineBuf.trim(), { continueLine: true });
        } else {
          plainLines.push(lineBuf.trim());
          await inscribeCursiveLine(lineBuf.trim());
        }
        lastPlainPoem = plainLines.join('\n');
      }
    } else {
      const { scheme, breaks, indent } = formCfg;
      const schemeTargets = new Map();
      let ids;
      let firstLineFull = opening;

      // If the user gave a short phrase (< 8 syllables), finish line 1 naturally first!
      if (countLineSyllables(opening) < 8) {
        setStatus(`Completing line 1 of ${scheme.length}…`);
        const baseIds = [KEATS_TAG_ID, ...tokenizer.encode(opening)];
        const completed = await sampleOneLine(session, tokenizer, indexData, baseIds, {
          needRhyme: false, targetWord: '', targetKey: '', candRhymeIds: [],
          temperature, rhymeBoost: 0, initialText: opening + ' ',
        });
        ids = [...baseIds, ...completed.newIds];
        firstLineFull = completed.fullLineText || opening;
        if (completed.text && !stopRequested) {
          await inscribeCursiveLine(completed.text, { continueLine: true });
        }
      } else {
        ids = [KEATS_TAG_ID, ...tokenizer.encode(opening + '\n')];
      }

      plainLines.push(firstLineFull);
      lastPlainPoem = firstLineFull;

      const [w0, k0] = phoneticRhymeKey(firstLineFull);
      if (k0) schemeTargets.set(scheme[0], [w0, k0]);

      for (let lineIdx = 1; lineIdx < scheme.length; lineIdx++) {
        if (stopRequested) break;
        setStatus(`Composing line ${lineIdx + 1} of ${scheme.length}…`);

        const letter = scheme[lineIdx];
        const needRhyme = schemeTargets.has(letter);
        const [targetWord, targetKey] = needRhyme ? schemeTargets.get(letter) : ['', ''];
        const candRhymeIds = needRhyme
          ? (indexData.rhymeToIds.get(targetKey) || []).filter((tid) => indexData.idToWord.get(tid) !== targetWord)
          : [];

        const nCands = needRhyme ? 3 : 2;
        let best = null;
        let bestScore = -1e9;

        for (let c = 0; c < nCands; c++) {
          if (stopRequested) break;
          const cand = await sampleOneLine(session, tokenizer, indexData, ids, {
            needRhyme, targetWord, targetKey, candRhymeIds, temperature, rhymeBoost: 3.8,
          });
          if (!cand.text) continue;
          const syls = countLineSyllables(cand.text);
          const meterBonus = (syls >= 9 && syls <= 11) ? 0.6 : -0.3 * Math.abs(syls - 10);
          const score = cand.avgLp + (cand.rhymed ? 2.4 : 0) + meterBonus;
          if (score > bestScore) {
            bestScore = score;
            best = cand;
          }
        }

        if (!best || stopRequested) break;
        ids.push(...best.newIds);

        if (!schemeTargets.has(letter)) {
          const [wi, ki] = phoneticRhymeKey(best.text);
          if (ki) schemeTargets.set(letter, [wi, ki]);
        }

        const lineNum1 = lineIdx + 1;
        const blankBefore = breaks.has(lineIdx);
        const indentPx = indent.has(lineNum1) ? 28 : 0;

        if (blankBefore) plainLines.push('');
        plainLines.push((indentPx ? '  ' : '') + best.text);
        lastPlainPoem = plainLines.join('\n');

        setStatus(`Inscribing line ${lineNum1} of ${scheme.length}…`);
        await inscribeCursiveLine(best.text, { indentPx, blankBefore });
      }
    }

    setStatus(stopRequested ? 'Hand stayed.' : 'Inscribed in full.');
  } catch (err) {
    setStatus(`Error: ${err.message}`);
    console.error(err);
  } finally {
    hideQuill();
    isRunning = false;
    $('inscribe-btn').disabled = false;
    $('clear-btn').disabled = false;
    $('stop-btn').disabled = true;
  }
}

function freshVellum(prefill = null) {
  if (isRunning) return;
  folioNum++;
  $('folio-number').textContent = `FOLIO ${ROMAN[(folioNum - 1) % ROMAN.length] || folioNum}`;
  const vellum = $('vellum');
  vellum.classList.remove('fresh-folio');
  void vellum.offsetWidth;
  vellum.classList.add('fresh-folio');

  clearCanvas();
  if (prefill !== null) {
    $('opening-input').value = prefill;
    lastPlainPoem = prefill;
    if (prefill) inscribeCursiveLine(prefill, { isFirstLine: true, instant: true });
  } else {
    lastPlainPoem = '';
  }
  setStatus('Fresh vellum ready.');
}

// ── Init & Event Wiring ──────────────────────────────────────────────────────

async function init() {
  const haunt = KEATS_HAUNTS[Math.floor(Math.random() * KEATS_HAUNTS.length)];
  $('folio-location').textContent = haunt;
  setupVellumCanvas();
  window.addEventListener('resize', setupVellumCanvas);

  // Pick a random incipit on each visit
  const incipits = Array.from(document.querySelectorAll('.incipit-btn')).map((b) => b.dataset.text).filter(Boolean);
  if (incipits.length) {
    $('opening-input').value = incipits[Math.floor(Math.random() * incipits.length)];
  }
  const initialLine = $('opening-input').value.trim();
  if (initialLine) {
    lastPlainPoem = initialLine;
    inscribeCursiveLine(initialLine, { isFirstLine: true, instant: true });
  }

  setStatus('Loading Keats Looped v3 (4.85M)…');
  try {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    const [loadedSession, loadedTok] = await Promise.all([
      ort.InferenceSession.create(MODEL_PATH, { executionProviders: ['wasm'] }),
      loadTokenizer(TOKENIZER_PATH),
    ]);
    session = loadedSession;
    tokenizer = loadedTok;
    indexData = buildRhymeIndex(tokenizer);
    $('inscribe-btn').disabled = false;
    setStatus('Ink ready. Press Inscribe.');
  } catch (err) {
    setStatus(`Load error: ${err.message}`);
    console.error(err);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  $('inscribe-btn').addEventListener('click', onInscribe);
  $('stop-btn').addEventListener('click', () => { stopRequested = true; });
  $('clear-btn').addEventListener('click', () => freshVellum(''));

  $('opening-input').addEventListener('input', () => {
    if (isRunning) return;
    clearCanvas();
    const txt = $('opening-input').value.trim();
    lastPlainPoem = txt;
    if (txt) inscribeCursiveLine(txt, { isFirstLine: true, instant: true });
  });

  $('copy-btn').addEventListener('click', async () => {
    if (!lastPlainPoem.trim()) return;
    try {
      await navigator.clipboard.writeText(lastPlainPoem);
      const btn = $('copy-btn');
      const prev = btn.textContent;
      btn.textContent = 'Copied';
      setTimeout(() => { btn.textContent = prev; }, 1400);
    } catch {}
  });

  $('temperature').addEventListener('input', () => {
    $('temp-display').textContent = parseFloat($('temperature').value).toFixed(2);
  });

  document.querySelectorAll('.form-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      if (isRunning) return;
      document.querySelectorAll('.form-tab').forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      currentForm = tab.dataset.form;
    });
  });

  document.querySelectorAll('.incipit-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (isRunning) return;
      freshVellum(btn.dataset.text);
    });
  });

  init();
});
