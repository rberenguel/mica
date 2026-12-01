import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs';
import { loadTokenizer } from '../tokenizer.js';
import { paintSumiScroll } from './sumi.js';

const MODEL_PATH     = '../haiku_looped_v3.onnx';
const TOKENIZER_PATH = '../tokenizer_v3.json';
const HAIKU_TAG_ID   = 2;
const EOT_ID         = 0;
const BLOCK_SIZE     = 256;
const BAD_CHARS      = ['¬', '^', '■', '<|', '\uFFFD'];
const ALLOWED_TOKEN_RE = /^[a-zA-Z\s.,!?;:'\-—…]+$/;

const DANGLING_END_WORDS = new Set([
  'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'from',
  'and', 'or', 'but', 'nor', 'as', 'if', 'than', 'that', 'which', 'who', 'whom',
  'whose', 'my', 'your', 'his', 'her', 'its', 'our', 'their',
  'into', 'onto', 'upon', 'through', 'about', 'between', 'among',
  'is', 'are', 'was', 'were', 'be', 'been', 'being', 'will', 'shall', 'would',
  'could', 'should', 'may', 'might', 'must', 'can', 'do', 'does', 'did', 'not',
  'like', 'without', 'within', 'under', 'over', 'after', 'before', 'while',
]);

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ── Deterministic Daily Concept Generator (from drawhat Brysbaert/Lancaster norms) ──

const DAILY_QUALITIES = [
  'antique', 'bare', 'bright', 'cloudy', 'cold', 'crimson', 'crooked', 'dark',
  'deep', 'distant', 'dusty', 'empty', 'faded', 'foggy', 'fragile', 'frayed',
  'frosty', 'frozen', 'glassy', 'golden', 'gray', 'hazy', 'hollow', 'icy',
  'indigo', 'leafy', 'luminous', 'misty', 'moonlit', 'motionless', 'muddy',
  'narrow', 'overcast', 'pale', 'quiet', 'rusted', 'rustic', 'scarlet',
  'secluded', 'shadowy', 'shady', 'silvery', 'smoky', 'snowy', 'soggy',
  'steamy', 'still', 'sunny', 'tattered', 'thin', 'tiny', 'translucent',
  'veiled', 'warm', 'weathered', 'weedy', 'withered', 'wooden', 'woolen',
];

const DAILY_OBJECTS = [
  'acorn', 'anchor', 'apple', 'arrow', 'bamboo', 'basket', 'bell', 'bench',
  'bicycle', 'blanket', 'boat', 'book', 'bottle', 'bowl', 'branch', 'bridge',
  'broom', 'candle', 'canoe', 'cat', 'chair', 'clock', 'cloud', 'coat',
  'compass', 'courtyard', 'cup', 'dawn', 'dewdrop', 'dock', 'doorway',
  'dusk', 'feather', 'field', 'fireplace', 'flute', 'footprint', 'garden',
  'gate', 'glass', 'greenhouse', 'harbor', 'horizon', 'hourglass', 'ink',
  'kettle', 'key', 'kite', 'ladder', 'lagoon', 'lamp', 'lantern', 'leaf',
  'locket', 'lotus', 'mirror', 'mist', 'moonlight', 'moth', 'notebook',
  'orchard', 'path', 'pebble', 'petal', 'pier', 'pigeon', 'pine', 'pinecone',
  'pitcher', 'pond', 'quill', 'quilt', 'raincoat', 'rainwater', 'ravine',
  'riverbed', 'rock', 'roof', 'rope', 'rose', 'rowboat', 'scroll', 'seashell',
  'seashore', 'shadow', 'shell', 'stone', 'stream', 'sundial', 'sunset',
  'teapot', 'thicket', 'tide', 'tombstone', 'trail', 'tree', 'twig',
  'twilight', 'umbrella', 'vase', 'willow', 'window', 'windowsill', 'woodpile',
];

function fnvHash(s) {
  let x = 2166136261;
  for (const c of s) x = Math.imul(x ^ c.charCodeAt(0), 16777619);
  return x >>> 0;
}

function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function formatYmd(d) {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

function getDailyConcept(dayOffset = 0) {
  const d = new Date();
  d.setDate(d.getDate() + dayOffset);
  const ymd = formatYmd(d);
  const r = mulberry32(fnvHash('haiku:' + ymd));
  const q = DAILY_QUALITIES[Math.floor(r() * DAILY_QUALITIES.length)];
  const o = DAILY_OBJECTS[Math.floor(r() * DAILY_OBJECTS.length)];
  return { ymd, seed: `${q} ${o}`, rng: r };
}

// ── Syllable & Complete-Thought Helpers ──────────────────────────────────────

function countWordSyllables(word) {
  let w = word.toLowerCase().replace(/[^a-z]/g, '');
  if (!w) return 0;
  if (w.length <= 3) return 1;
  if (w.endsWith('e') && !w.endsWith('le') && !w.endsWith('ye') && !w.endsWith('ee')) {
    w = w.slice(0, -1);
  }
  const m = w.match(/[aeiouy]+/gi);
  return Math.max(1, m ? m.length : 1);
}

function countLineSyllables(line) {
  const words = line.match(/[a-zA-Z']+/g) || [];
  return words.reduce((s, w) => s + countWordSyllables(w), 0);
}

function lastWord(line) {
  const words = line.toLowerCase().match(/[a-zA-Z']+/g) || [];
  return words.length ? words[words.length - 1].replace(/'/g, '') : '';
}

function isCompleteEnding(line3) {
  const trimmed = (line3 || '').trim();
  if (!trimmed) return false;
  if (/[,:;—\-("]$/.test(trimmed)) return false;
  const endW = lastWord(trimmed);
  // Require a real >=3-letter content word (prevents breaking mid-word on BPE fragments like "sh", "st", "th")
  if (!endW || endW.length < 3 || DANGLING_END_WORDS.has(endW)) return false;
  return countLineSyllables(trimmed) >= 2;
}

// ── ONNX Inference & Live Streaming ──────────────────────────────────────────

async function runModel(session, ids) {
  const seq = ids.slice(-BLOCK_SIZE);
  const T = seq.length;
  const input = new ort.Tensor('int64', BigInt64Array.from(seq, BigInt), [1, T]);
  const res = await session.run({ input_ids: input });
  const tensor = res.logits;
  const data = tensor.data;
  if (tensor.dims.length === 2) return data.slice();
  const V = Number(tensor.dims[tensor.dims.length - 1]);
  return data.slice((T - 1) * V, T * V);
}

function sampleTopK(logits, temperature, topK = 18, topP = 0.85, rngFn = Math.random) {
  const n = logits.length;
  // Collect top-K finite candidates sorted by logit descending
  const pairs = [];
  for (let i = 0; i < n; i++) {
    if (logits[i] > -1e30) pairs.push([i, logits[i]]);
  }
  pairs.sort((a, b) => b[1] - a[1]);
  const k = topK > 0 ? Math.min(topK, pairs.length) : pairs.length;
  const top = pairs.slice(0, k);
  const maxLogit = top[0][1];

  const probs = new Float32Array(k);
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.exp((top[i][1] - maxLogit) / temperature);
    probs[i] = p;
    sum += p;
  }

  // Nucleus (top-p) pruning to cut rare BPE gibberish tails
  let keep = k;
  let keptSum = 0;
  for (let i = 0; i < k; i++) {
    keptSum += probs[i];
    if (keptSum / sum >= topP) {
      keep = i + 1;
      break;
    }
  }

  let r = rngFn() * keptSum;
  for (let i = 0; i < keep; i++) {
    r -= probs[i];
    if (r <= 0) return top[i][0];
  }
  return top[keep - 1][0];
}

async function* streamHaiku(session, tok, badIds, nlIds, seedText, temperature, rngFn = Math.random) {
  let cleanSeed = seedText.trim();
  const wordCount = cleanSeed ? cleanSeed.split(/\s+/).filter(Boolean).length : 0;
  // A 2+ word seed (Daily, Unprompted, or preset chip) forms a crisp Line 1;
  // anchor it with '\n' so the model immediately composes Lines 2 & 3 instead of
  // gluing suffixes onto the last word (e.g. "pier" -> "piercing").
  const promptText = wordCount >= 2 ? `${cleanSeed}\n` : (cleanSeed ? `${cleanSeed} ` : '');
  const promptIds = promptText ? tok.encode(promptText) : [];
  const ids = [HAIKU_TAG_ID, ...promptIds];
  let prevText = cleanSeed;

  if (promptText.length > cleanSeed.length) {
    const bridge = promptText.slice(cleanSeed.length);
    prevText = promptText;
    yield bridge;
  }

  for (let step = 0; step < 42; step++) {
    const logits = await runModel(session, ids);

    for (const bid of badIds) if (bid < logits.length) logits[bid] = -Infinity;

    // Never emit back-to-back punctuation (kills ". .", "? .", "?'n't") or lead a line with punctuation
    if (/[.!?,;:'\-—\n]\s*$/.test(prevText)) {
      for (const pid of punctTokenIds) if (pid < logits.length) logits[pid] = -Infinity;
    }

    // Never emit the exact same token twice in a row (kills "herherherher" / "inini")
    if (ids.length > 1) {
      logits[ids[ids.length - 1]] = -Infinity;
    }

    // Penalize echoing any 4+ letter content word already used in the poem
    // (kills "veiled book / in the book / the book" loops)
    const usedWords = new Set((prevText.toLowerCase().match(/[a-z]{4,}/g) || []));
    if (usedWords.size > 0) {
      for (const [tid, word] of tokenContentWords) {
        if (usedWords.has(word) && tid < logits.length) {
          logits[tid] -= 4.5;
        }
      }
    }

    // Repetition penalty over recent tokens
    const seen = new Set();
    for (let j = Math.max(1, ids.length - 32); j < ids.length; j++) {
      const t = ids[j];
      if (seen.has(t)) continue;
      seen.add(t);
      if (logits[t] > 0) logits[t] /= 1.25;
      else logits[t] *= 1.25;
    }

    const rawLines = prevText.split('\n');
    const lineIdx = rawLines.length - 1; // 0, 1, or 2
    const curLine = rawLines[lineIdx] || '';
    const curSyl = countLineSyllables(curLine);

    // Never stop before line 3, and never stop on a dangling function word or punctuation!
    if (lineIdx < 2 || !isCompleteEnding(curLine)) {
      logits[EOT_ID] = -Infinity;
    } else if (curSyl >= 4) {
      // Gently invite natural conclusion once line 3 has landed a complete thought
      logits[EOT_ID] += 2.0 * (curSyl - 3);
    }

    // Guide modern short–long–short line breaks without forcing mid-word cuts
    if (lineIdx === 0) {
      if (curSyl < 2) for (const nid of nlIds) logits[nid] -= 6.0;
      else if (curSyl >= 5) for (const nid of nlIds) logits[nid] += 3.0;
    } else if (lineIdx === 1) {
      if (curSyl < 3) for (const nid of nlIds) logits[nid] -= 6.0;
      else if (curSyl >= 8 || curLine.length >= 30) for (const nid of nlIds) logits[nid] += 6.5;
      else if (curSyl >= 7) for (const nid of nlIds) logits[nid] += 3.0;
    } else {
      // Already on line 3: block a 4th line!
      for (const nid of nlIds) logits[nid] = -Infinity;
    }

    const nxt = sampleTopK(logits, temperature, 18, 0.85, rngFn);
    if (nxt === EOT_ID) break;

    ids.push(nxt);
    const fullText = tok.decode(ids.slice(1));
    if (fullText.length > prevText.length) {
      const delta = fullText.slice(prevText.length);
      prevText = fullText;
      yield delta;
    }

    // Stop immediately on line 3 once it finishes a sentence (. ! ?) or completes a thought past 5 syllables
    const updatedLines = prevText.split('\n');
    if (updatedLines.length >= 3) {
      const l3 = updatedLines[2].trim();
      const l3Syl = countLineSyllables(l3);
      if (l3Syl >= 2 && /[.!?]$/.test(l3)) {
        break;
      }
      if (l3Syl >= 6 && isCompleteEnding(l3)) {
        break;
      }
    }
    await sleep(0);
  }
}

// ── Live Letter-by-Letter Zoom-In Rendering ──────────────────────────────────

let session = null;
let tokenizer = null;
let badTokenIds = [];
let nlTokenIds = [];
let punctTokenIds = [];
let tokenContentWords = [];
let cachedShareBlob = null;
let isBusy = false;
let currentLines = ['autumn rain', 'an empty glass bottle', 'in the cupboard'];

function appendCharsLive(container, lineEls, text) {
  for (const ch of text) {
    if (ch === '\n') {
      if (lineEls.length < 3) {
        const lineEl = document.createElement('span');
        lineEl.className = 'h-line';
        container.appendChild(lineEl);
        lineEls.push(lineEl);
      }
      continue;
    }
    const targetLine = lineEls[lineEls.length - 1];
    const span = document.createElement('span');
    span.className = 'h-char';
    span.textContent = ch;
    targetLine.appendChild(span);
  }
}

function renderHaikuStaggered(lines) {
  currentLines = lines;
  const container = $('haiku-lines');
  container.innerHTML = '';

  let delayMs = 40;
  for (const ln of lines) {
    const lineEl = document.createElement('span');
    lineEl.className = 'h-line';
    for (const ch of ln) {
      const span = document.createElement('span');
      span.className = 'h-char';
      span.textContent = ch;
      span.style.animationDelay = `${delayMs}ms`;
      lineEl.appendChild(span);
      delayMs += ch === ' ' ? 26 : 46;
    }
    container.appendChild(lineEl);
    delayMs += 260;
  }
  const syls = lines.map(countLineSyllables);
  $('syl-badge').textContent = syls.join(' · ');
  paintSumiScroll($('sumi-canvas'), lines.join('\n'));
}

let dayOffset = 0;
let currentArtKey = '';

async function onCompose({ deterministicRng = null, artKey = null } = {}) {
  if (!session || !tokenizer || isBusy) return;
  isBusy = true;
  $('compose-btn').disabled = true;
  $('status').textContent = 'Brushing…';

  let seed = $('seed-input').value.trim();
  const temp = deterministicRng ? 0.68 : parseFloat($('temperature').value);
  const rngFn = deterministicRng || Math.random;

  // When unprompted, seed with a concrete 2-word image (quality + object)
  // so Line 1 stays grounded and Lines 2–3 enter the model's sweet spot
  if (!seed) {
    const q = DAILY_QUALITIES[Math.floor(rngFn() * DAILY_QUALITIES.length)];
    const o = DAILY_OBJECTS[Math.floor(rngFn() * DAILY_OBJECTS.length)];
    seed = `${q} ${o}`;
  }

  // Paint the sumi-e scroll once up front (never swap it out mid-poem or at the end!)
  const nextArtKey = artKey || `${seed}:${Date.now()}`;
  if (nextArtKey !== currentArtKey) {
    currentArtKey = nextArtKey;
    paintSumiScroll($('sumi-canvas'), currentArtKey);
  }

  const container = $('haiku-lines');
  container.innerHTML = '';
  const firstLineEl = document.createElement('span');
  firstLineEl.className = 'h-line';
  container.appendChild(firstLineEl);
  const lineEls = [firstLineEl];

  let fullText = seed;
  if (seed) {
    for (const ch of seed) {
      appendCharsLive(container, lineEls, ch);
      await sleep(36);
    }
  }

  try {
    for await (const delta of streamHaiku(session, tokenizer, badTokenIds, nlTokenIds, seed, temp, rngFn)) {
      fullText += delta;
      for (const ch of delta) {
        appendCharsLive(container, lineEls, ch);
        await sleep(ch === '\n' ? 220 : ch === ' ' ? 22 : 40);
      }
      const liveLines = fullText.split('\n').map((l) => l.trim()).filter(Boolean).slice(0, 3);
      $('syl-badge').textContent = liveLines.map(countLineSyllables).join(' · ');
    }

    currentLines = fullText.split('\n').map((l) => l.trim()).filter(Boolean).slice(0, 3);
    const syls = currentLines.map(countLineSyllables);
    $('syl-badge').textContent = syls.join(' · ');
    $('status').textContent = `${syls.reduce((a, b) => a + b, 0)} syllables`;
    cachedShareBlob = null;
    renderShareBlob().then((b) => { cachedShareBlob = b; });
  } catch (err) {
    $('status').textContent = `Error: ${err.message}`;
    console.error(err);
  } finally {
    isBusy = false;
    $('compose-btn').disabled = false;
  }
}

function loadDayHaiku(offset) {
  dayOffset = offset;
  const { ymd, seed, rng } = getDailyConcept(dayOffset);
  $('today-btn').textContent = dayOffset === 0 ? `${ymd} · today` : ymd;
  $('seed-input').value = seed;
  if (session && !isBusy) {
    onCompose({ deterministicRng: rng, artKey: `${ymd}:${seed}` });
  }
}

// ── Scroll PNG Export + Native Web Share ─────────────────────────────────────

function renderShareBlob() {
  return new Promise((resolve) => {
    const sumi = $('sumi-canvas');
    const out = document.createElement('canvas');
    out.width = sumi.width;
    out.height = sumi.height;
    const ctx = out.getContext('2d');
    ctx.drawImage(sumi, 0, 0);

    const dpr = sumi.width / Math.max(1, sumi.getBoundingClientRect().width);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const h = sumi.height / dpr;

    ctx.fillStyle = '#1e1a16';
    ctx.font = '400 26px "Shippori Mincho", Georgia, serif';
    ctx.textBaseline = 'middle';
    const startY = h * 0.48 - ((currentLines.length - 1) * 42) / 2;
    currentLines.forEach((ln, i) => {
      ctx.fillText(ln, 48, startY + i * 42);
    });

    out.toBlob((blob) => resolve(blob), 'image/png');
  });
}

function downloadBlob(blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `mica-haiku-${Date.now()}.png`;
  a.click();
  URL.revokeObjectURL(url);
}

async function onShare() {
  const text = currentLines.join('\n');
  const shareUrl = 'https://mostlymaths.net/mica/llm/haiku';

  // 1. Synchronous native file share (preserves Safari's user-gesture window using pre-rendered PNG)
  if (cachedShareBlob && navigator.share && navigator.canShare) {
    const file = new File([cachedShareBlob], 'mica-haiku.png', { type: 'image/png' });
    if (navigator.canShare({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: 'Mica Haiku', text });
        return;
      } catch (err) {
        if (err.name === 'AbortError') return;
      }
    }
  }

  // 2. Native text + URL share (for Safari/browsers with Web Share but no file-share support)
  if (navigator.share) {
    try {
      await navigator.share({ title: 'Mica Haiku', text, url: shareUrl });
      return;
    } catch (err) {
      if (err.name === 'AbortError') return;
    }
  }

  // 3. Desktop Chrome/Firefox/Arc fallback: copy PNG directly to clipboard
  const blob = cachedShareBlob || await renderShareBlob();
  if (!blob) return;
  if (navigator.clipboard && window.ClipboardItem) {
    try {
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
      const btn = $('share-btn');
      const prev = btn.textContent;
      btn.textContent = 'Copied PNG';
      setTimeout(() => { btn.textContent = prev; }, 1600);
      return;
    } catch (_) {
      // Fall through to download if clipboard image write is blocked
    }
  }

  // 4. Final fallback: download the QR-stamped PNG
  downloadBlob(blob);
}

async function onSavePng() {
  const blob = await renderShareBlob();
  if (blob) downloadBlob(blob);
}

// ── Init & Event Wiring ──────────────────────────────────────────────────────

async function init() {
  const { ymd, seed, rng } = getDailyConcept(0);
  $('today-btn').textContent = `${ymd} · today`;
  $('seed-input').value = seed;

  // Paint today's scroll once on load; compose today's deterministic daily haiku once ONNX finishes loading
  $('haiku-lines').innerHTML = '';
  $('syl-badge').textContent = '';
  currentArtKey = `${ymd}:${seed}`;
  paintSumiScroll($('sumi-canvas'), currentArtKey);
  window.addEventListener('resize', () => {
    paintSumiScroll($('sumi-canvas'), currentArtKey);
    cachedShareBlob = null;
    if (currentLines.length) renderShareBlob().then((b) => { cachedShareBlob = b; });
  });

  $('status').textContent = 'Grinding sumi ink…';
  try {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    const [loadedSession, loadedTok] = await Promise.all([
      ort.InferenceSession.create(MODEL_PATH, { executionProviders: ['wasm'] }),
      loadTokenizer(TOKENIZER_PATH),
    ]);
    session = loadedSession;
    tokenizer = loadedTok;
    for (const idStr of Object.keys(tokenizer.idToToken)) {
      const id = Number(idStr);
      if (id === EOT_ID) continue;
      const s = tokenizer.decode([id]);
      if (
        id === 1 || id === 2 ||
        !s ||
        BAD_CHARS.some((c) => s.includes(c)) ||
        s.includes('"') ||
        s.includes('..') ||
        !ALLOWED_TOKEN_RE.test(s)
      ) {
        badTokenIds.push(id);
      } else if (s.includes('\n') && s.trim() === '') {
        nlTokenIds.push(id);
      } else if (/^[.!?,;:'\-—…]/.test(s.trim())) {
        punctTokenIds.push(id);
      } else {
        const w = s.trim().toLowerCase();
        if (/^[a-z]{4,}$/.test(w)) {
          tokenContentWords.push([id, w]);
        }
      }
    }

    $('compose-btn').disabled = false;
    await sleep(120);
    onCompose({ deterministicRng: rng, artKey: currentArtKey });
  } catch (err) {
    $('status').textContent = `Load error: ${err.message}`;
    console.error(err);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  $('compose-btn').addEventListener('click', () => onCompose());
  $('prev-day').addEventListener('click', () => loadDayHaiku(dayOffset - 1));
  $('next-day').addEventListener('click', () => loadDayHaiku(dayOffset + 1));
  $('today-btn').addEventListener('click', () => loadDayHaiku(0));
  $('seed-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') onCompose();
  });

  $('temperature').addEventListener('input', () => {
    $('temp-display').textContent = parseFloat($('temperature').value).toFixed(2);
  });

  $('copy-btn').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(currentLines.join('\n'));
      const btn = $('copy-btn');
      btn.textContent = 'Copied';
      setTimeout(() => { btn.textContent = 'Copy'; }, 1300);
    } catch {}
  });

  $('share-btn').addEventListener('click', onShare);
  $('save-btn').addEventListener('click', onSavePng);

  document.querySelectorAll('.kigo-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('seed-input').value = btn.dataset.seed;
      if (!isBusy && session) onCompose();
    });
  });

  init();
});
