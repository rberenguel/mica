import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs';
import { loadTokenizer } from '../tokenizer.js';

// ── Model & Sampling Constants ───────────────────────────────────────────────

const MODEL_PATH   = '../mica_looped_v3.onnx';
const TOKENIZER_PATH = '../tokenizer_v3.json';
const NOIR_TAG_ID  = 2;    // <|noir|> in tokenizer_v3.json
const EOT_ID       = 0;    // <|endoftext|>
const BLOCK_SIZE   = 512;
const TOP_K        = 40;
const REP_PENALTY  = 1.15;
const REP_WINDOW   = 48;
const GRACE_TOKENS = 28;
const BAD_CHARS    = ['¬', '^', '■'];

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ── Mechanical Sound Engine (daktilo samples via Web Audio API) ──────────────

class TypewriterAudio {
  constructor() {
    this.ctx = null;
    this.rawBytes = {};
    this.buffers = {};
    this.enabled = true;
    this.decoding = null;
    this.preloading = this._preloadRaw();
  }

  async _preloadRaw() {
    const files = {
      keydown:   './sounds/keydown.mp3',
      keyup:     './sounds/keyup.mp3',
      keystroke: './sounds/keystroke.mp3',
      ding:      './sounds/ding.mp3',
      newline:   './sounds/newline.mp3',
    };
    await Promise.all(
      Object.entries(files).map(async ([name, url]) => {
        try {
          const resp = await fetch(url);
          if (resp.ok) this.rawBytes[name] = await resp.arrayBuffer();
        } catch {
          // Silently ignore if offline or missing
        }
      })
    );
  }

  _ensureContext() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    if (this.ctx && !this.decoding) {
      this.decoding = this._decodeAll();
    }
  }

  async _decodeAll() {
    await this.preloading;
    await Promise.all(
      Object.entries(this.rawBytes).map(async ([name, raw]) => {
        try {
          this.buffers[name] = await this.ctx.decodeAudioData(raw.slice(0));
        } catch {
          // Ignore decode failures
        }
      })
    );
  }

  async ready() {
    if (!this.enabled) return;
    this._ensureContext();
    if (this.decoding) await this.decoding;
  }

  _playBuffer(name, { gain = 0.5, rateMin = 0.96, rateMax = 1.04, delaySec = 0 } = {}) {
    if (!this.enabled) return;
    this._ensureContext();
    const buf = this.buffers[name];
    if (!this.ctx || !buf) return;

    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = rateMin + Math.random() * (rateMax - rateMin);

    const g = this.ctx.createGain();
    g.gain.value = gain * (0.9 + Math.random() * 0.2);

    src.connect(g);
    g.connect(this.ctx.destination);
    src.onended = () => {
      src.disconnect();
      g.disconnect();
    };
    src.start(this.ctx.currentTime + delaySec);
  }

  playKey(ch) {
    if (!this.enabled) return;
    const now = performance.now();
    if (this._lastKeyMs && now - this._lastKeyMs < 26) return;
    this._lastKeyMs = now;
    if (ch === ' ') {
      this._playBuffer('keystroke', { gain: 0.42, rateMin: 0.86, rateMax: 0.96 });
    } else {
      this._playBuffer('keydown', { gain: 0.48, rateMin: 0.94, rateMax: 1.07 });
    }
  }

  playDing() {
    this._playBuffer('ding', { gain: 0.55, rateMin: 0.99, rateMax: 1.01 });
  }

  playReturn() {
    this._playBuffer('newline', { gain: 0.55, rateMin: 0.97, rateMax: 1.03 });
  }

  playPull() {
    this._playBuffer('newline', { gain: 0.5, rateMin: 1.16, rateMax: 1.24 });
  }

  playButton() {
    this._playBuffer('keystroke', { gain: 0.55, rateMin: 0.82, rateMax: 0.9 });
  }
}

const audio = new TypewriterAudio();

// ── Typebar Basket SVG & Mechanical Visuals ──────────────────────────────────

const NUM_HAMMERS = 17;
const hammerEls = [];
const hammerPivots = [];
let strikeTimer = null;
let colPos = 0;
let bellRungForLine = false;
const MAX_COL = 58;
const BELL_COL = 50;

function buildTypebarBasket() {
  const group = $('hammers-group');
  if (!group) return;
  group.innerHTML = '';
  hammerEls.length = 0;
  hammerPivots.length = 0;

  const cx = 300;
  const cy = 112;
  const rOuter = 90;
  const rInner = 26;

  for (let i = 0; i < NUM_HAMMERS; i++) {
    const t = i / (NUM_HAMMERS - 1);
    const angleDeg = -72 + t * 144;
    const rad = ((angleDeg - 90) * Math.PI) / 180;

    const x1 = cx + Math.cos(rad) * rInner;
    const y1 = cy + Math.sin(rad) * rInner;
    const x2 = cx + Math.cos(rad) * rOuter;
    const y2 = cy + Math.sin(rad) * rOuter;

    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.setAttribute('class', 'hammer');

    // Typebar arm
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', x1.toFixed(1));
    line.setAttribute('y1', y1.toFixed(1));
    line.setAttribute('x2', x2.toFixed(1));
    line.setAttribute('y2', y2.toFixed(1));
    line.setAttribute('stroke', 'url(#steel)');
    line.setAttribute('stroke-width', '3.2');
    line.setAttribute('stroke-linecap', 'round');

    // Type slug head
    const head = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    head.setAttribute('x', (x2 - 4).toFixed(1));
    head.setAttribute('y', (y2 - 5).toFixed(1));
    head.setAttribute('width', '8');
    head.setAttribute('height', '10');
    head.setAttribute('rx', '1.5');
    head.setAttribute('fill', 'url(#slug)');
    head.setAttribute('transform', `rotate(${angleDeg.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)})`);

    g.append(line, head);
    group.appendChild(g);
    hammerEls.push(g);
    hammerPivots.push({ x: x1, y: y1 });
  }
}

function strikeHammer(ch) {
  if (hammerEls.length === 0) return;
  const idx = Math.abs((ch.charCodeAt(0) * 7 + 3) % hammerEls.length);
  const el = hammerEls[idx];
  const pivot = hammerPivots[idx];

  // Lift that bar out of the resting fan and snap the active bar straight onto the center anvil (300, 7)
  el.classList.add('lifted');
  const arm = $('strike-arm');
  const active = $('active-strike');
  if (arm && active) {
    arm.setAttribute('x1', pivot.x.toFixed(1));
    arm.setAttribute('y1', pivot.y.toFixed(1));
    arm.setAttribute('x2', '300');
    arm.setAttribute('y2', '8');
    active.classList.add('visible');
  }

  clearTimeout(strikeTimer);
  strikeTimer = setTimeout(() => {
    hammerEls.forEach((h) => h.classList.remove('lifted'));
    if (active) active.classList.remove('visible');
  }, 52);

  const ribbon = $('ribbon-guide');
  if (ribbon) {
    ribbon.classList.add('hop');
    setTimeout(() => ribbon.classList.remove('hop'), 52);
  }
}

function updateCarriage(isReturn = false) {
  const carriage = $('carriage');
  if (!carriage) return;
  // Subtle ±32px carriage drift across the platen so text stays centered & readable
  const frac = Math.min(colPos, MAX_COL) / MAX_COL;
  const shiftPx = (0.5 - frac) * 52;
  carriage.classList.toggle('returning', isReturn);
  carriage.style.transform = `translateX(${shiftPx.toFixed(1)}px)`;
}

function triggerPaperFeed() {
  const paper = $('paper');
  if (!paper) return;
  paper.classList.remove('feed-bump');
  void paper.offsetWidth;
  paper.classList.add('feed-bump');
}

function advanceMechanicsForChar(ch) {
  if (ch === '\n') {
    if (!bellRungForLine && colPos > 14) {
      audio.playDing();
    }
    audio.playReturn();
    colPos = 0;
    bellRungForLine = false;
    updateCarriage(true);
    triggerPaperFeed();
    return;
  }

  audio.playKey(ch);
  if (ch !== ' ') strikeHammer(ch);

  colPos++;
  if (colPos === BELL_COL && !bellRungForLine) {
    audio.playDing();
    bellRungForLine = true;
  }
  if (colPos >= MAX_COL && ch === ' ') {
    audio.playReturn();
    colPos = 0;
    bellRungForLine = false;
    updateCarriage(true);
    triggerPaperFeed();
  } else {
    updateCarriage(false);
  }
}

// ── Sampling & ONNX Inference ────────────────────────────────────────────────

function findBadTokenIds(tok) {
  const bad = new Set([1, 2]); // Block <|lit|> and <|noir|> mid-story
  for (const idStr of Object.keys(tok.idToToken)) {
    const id = Number(idStr);
    const decoded = tok.decode([id]);
    if (BAD_CHARS.some((ch) => decoded.includes(ch))) bad.add(id);
  }
  return Array.from(bad);
}

function sampleLogits(logits, temperature, topK = TOP_K) {
  const n = logits.length;
  const scaled = new Float32Array(n);

  let cutoff = -Infinity;
  if (topK > 0 && topK < n) {
    const sorted = Float32Array.from(logits).sort((a, b) => b - a);
    cutoff = sorted[topK - 1];
  }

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

  const threshold = Math.random() * sum;
  let cumulative = 0;
  for (let i = 0; i < n; i++) {
    cumulative += scaled[i];
    if (cumulative >= threshold) return i;
  }
  return n - 1;
}

async function runModel(session, ids) {
  const seq = ids.length > BLOCK_SIZE
    ? [NOIR_TAG_ID, ...ids.slice(-(BLOCK_SIZE - 1))]
    : ids;
  const T = seq.length;
  const input = new ort.Tensor('int64', BigInt64Array.from(seq, BigInt), [1, T]);
  const result = await session.run({ input_ids: input });
  const tensor = result.logits;
  const logits = tensor.data;
  if (tensor.dims.length === 2) return logits.slice();
  const vocabSize = Number(tensor.dims[tensor.dims.length - 1]);
  return logits.slice((T - 1) * vocabSize, T * vocabSize);
}

function cleanText(text) {
  if (!text) return text;
  text = text[0].toUpperCase() + text.slice(1);
  text = text.replace(/([.!?] +)([a-z])/g, (_, b, l) => b + l.toUpperCase());
  text = text.replace(/([.!?])\n([a-z])/g, (_, p, l) => p + '\n' + l.toUpperCase());
  text = text.replace(/\n\n([a-z])/g, (_, l) => '\n\n' + l.toUpperCase());
  text = text.replace(/([.!?;,])([A-Za-z])/g, '$1 $2');
  text = text.replace(/ +/g, ' ');
  text = text.replace(/_/g, ' ');
  return text;
}

async function* generateTokens(session, tokenizer, badTokenIds, prompt, temperature, maxTokens) {
  const promptIds = tokenizer.encode(prompt);
  const ids = [NOIR_TAG_ID, ...promptIds];
  if (ids.length === 1) ids.push(EOT_ID);

  const decodeVisible = (arr) => tokenizer.decode(arr.slice(1));
  let prevText = decodeVisible(ids);
  let generated = 0;
  const minTokens = 5;

  for (let i = 0; i < maxTokens + GRACE_TOKENS; i++) {
    if (stopRequested) break;
    const logits = await runModel(session, ids);

    for (const bid of badTokenIds) {
      if (bid >= 0 && bid < logits.length) logits[bid] = -Infinity;
    }
    if (generated < minTokens) logits[EOT_ID] = -Infinity;

    // Light repetition penalty over recent tokens
    const start = Math.max(1, ids.length - REP_WINDOW);
    const seen = new Set();
    for (let j = start; j < ids.length; j++) {
      const tid = ids[j];
      if (seen.has(tid)) continue;
      seen.add(tid);
      if (logits[tid] > 0) logits[tid] /= REP_PENALTY;
      else logits[tid] *= REP_PENALTY;
    }

    const nextId = sampleLogits(logits, temperature);
    generated++;
    if (nextId === EOT_ID && generated >= minTokens) break;

    ids.push(nextId);
    const fullText = decodeVisible(ids);
    if (fullText.length > prevText.length) {
      const delta = fullText.slice(prevText.length);
      prevText = fullText;
      yield delta;
    }

    // Sentence-completion grace window after maxTokens
    if (generated >= maxTokens) {
      const trimmed = fullText.trimEnd();
      const lastPara = trimmed.split('\n\n').pop() || '';
      const openQuote = (lastPara.match(/"/g) || []).length % 2 === 1;
      const endsSentence = openQuote
        ? /[.!?]"$/.test(trimmed) || fullText.endsWith('\n\n')
        : /[.!?]["”']?$/.test(trimmed);
      if (endsSentence) break;
    }
  }
}

// ── State & Paper Rendering ──────────────────────────────────────────────────

const NOIR_LOCATIONS = [
  '891 POST ST · SAN FRANCISCO',
  'CAHUENGA BLDG · ROOM 615 · LOS ANGELES',
  'ROOM 412 · HOTEL ST. MARK · SAN FRANCISCO',
  'HOTEL GREAT FALLS · POISONVILLE',
  'ROOM 208 · BAY CITY',
  'ROOM 518 · BUNKER HILL · LOS ANGELES',
  'ROOM 309 · HOLLYWOOD BLVD · LOS ANGELES',
  'THE ST. FRANCIS · SAN FRANCISCO',
  'ROOM 221 · BUTTE · MONTANA',
  'HOTEL BELVEDERE · BALTIMORE',
  'ROOM 610 · HOTEL PLAZA · NEW YORK',
  'IDLE VALLEY · ROOM 12',
  'LA JOLLA · CAMINO DE LA COSTA',
  'ROOM 114 · KEARNY ST · SAN FRANCISCO',
  'ROOM 304 · LITTLE FAWN LAKE',
  'ROOM 704 · HOTEL SUTRO · SAN FRANCISCO',
];

let lastLocationIdx = -1;
function pickNoirLocation() {
  let idx = Math.floor(Math.random() * NOIR_LOCATIONS.length);
  if (idx === lastLocationIdx) idx = (idx + 1) % NOIR_LOCATIONS.length;
  lastLocationIdx = idx;
  return NOIR_LOCATIONS[idx];
}

let session = null;
let tokenizer = null;
let badTokenIds = [];
let isRunning = false;
let stopRequested = false;
let sheetCount = 1;

function setLamp(state, text) {
  const bulb = $('lamp-bulb');
  bulb.className = 'lamp-bulb ' + state;
  $('status').textContent = text;
}

function getPaperText() {
  return $('paper-text').innerText.replace(/\r\n/g, '\n').replace(/\u00a0/g, ' ');
}

function renderPaper(text, showCaret = false) {
  const el = $('paper-text');
  el.textContent = text;
  if (showCaret) {
    const caret = document.createElement('span');
    caret.className = 'ink-caret';
    el.appendChild(caret);
  }
  const track = $('carriage-track');
  if (track) track.scrollTop = track.scrollHeight;
}

function delayForChar(ch) {
  if (ch === '\n') return 170 + Math.random() * 80;
  if (ch === '.' || ch === '!' || ch === '?') return 120 + Math.random() * 60;
  if (ch === ',' || ch === ';' || ch === ':') return 75 + Math.random() * 40;
  if (ch === ' ') return 32 + Math.random() * 24;
  return 28 + Math.random() * 26;
}

async function runTypewriter() {
  if (!session || !tokenizer || isRunning) return;

  const baseText = getPaperText().trim();
  if (!baseText) {
    $('paper-text').focus();
    setLamp('ready', 'Type an opening line on the sheet first.');
    return;
  }

  const temperature = parseFloat($('temperature').value);
  const maxTokens   = parseInt($('max-tokens').value, 10) || 200;

  await audio.ready();
  audio.playButton();
  isRunning = true;
  stopRequested = false;

  $('generate-btn').disabled = true;
  $('clear-btn').disabled = true;
  $('stop-btn').disabled = false;

  const paperEl = $('paper-text');
  paperEl.contentEditable = 'false';
  paperEl.classList.add('typing-locked');
  setLamp('busy', 'Typing…');

  // Initialize column position from the last line already on the sheet
  const lastLine = baseText.split('\n').pop() || '';
  colPos = lastLine.length % MAX_COL;
  bellRungForLine = colPos >= BELL_COL;
  updateCarriage(false);

  // Use a persistent Text node + caret so streaming appends without rebuilding the DOM
  paperEl.textContent = '';
  const textNode = document.createTextNode(baseText);
  const caret = document.createElement('span');
  caret.className = 'ink-caret';
  paperEl.append(textNode, caret);
  const track = $('carriage-track');
  if (track) track.scrollTop = track.scrollHeight;

  // Producer (ONNX inference) buffers complete words; consumer types in bursts like a real typist
  let pendingRaw = '';
  const wordQueue = [];
  let producerDone = false;
  let producerErr = null;
  let displayed = baseText;

  const flushWords = (force = false) => {
    // Split off complete word chunks ending at whitespace or newline
    while (true) {
      const m = pendingRaw.match(/^(\S*[\s\n]+)/);
      if (!m) break;
      wordQueue.push(m[1]);
      pendingRaw = pendingRaw.slice(m[1].length);
    }
    if (force && pendingRaw.length > 0) {
      wordQueue.push(pendingRaw);
      pendingRaw = '';
    }
  };

  await sleep(16);

  const producer = (async () => {
    try {
      for await (const delta of generateTokens(session, tokenizer, badTokenIds, baseText, temperature, maxTokens)) {
        if (stopRequested) break;
        pendingRaw += delta;
        flushWords(false);
        await sleep(0);
      }
      flushWords(true);
    } catch (err) {
      producerErr = err;
    } finally {
      producerDone = true;
    }
  })();

  // Consumer: rattle off each buffered word in a crisp burst, breathing naturally at spaces/punctuation
  while (!stopRequested && (!producerDone || wordQueue.length > 0)) {
    if (wordQueue.length === 0) {
      await sleep(24);
      continue;
    }
    const word = wordQueue.shift();
    const catchup = wordQueue.length > 6 ? 0.65 : wordQueue.length > 2 ? 0.85 : 1.0;

    for (const ch of word) {
      if (stopRequested) break;
      displayed += ch;
      textNode.appendData(ch);
      advanceMechanicsForChar(ch);
      if (track && (ch === '\n' || ch === ' ')) {
        track.scrollTop = track.scrollHeight;
      }
      await sleep(delayForChar(ch) * catchup);
    }

    // Small human breath between words (lets the inference buffer stay ahead)
    if (!stopRequested && wordQueue.length <= 2) {
      await sleep(35 + Math.random() * 45);
    }
  }

  await producer;

  // Final tidy-up pass
  const finalText = cleanText(displayed);
  renderPaper(finalText, false);

  paperEl.contentEditable = 'true';
  paperEl.classList.remove('typing-locked');

  isRunning = false;
  $('generate-btn').disabled = false;
  $('clear-btn').disabled = false;
  $('stop-btn').disabled = true;

  if (producerErr) {
    setLamp('error', `Error: ${producerErr.message}`);
    console.error(producerErr);
  } else if (stopRequested) {
    setLamp('ready', 'Stopped.');
  } else {
    setLamp('ready', 'Done. Click a roller knob to pull the sheet.');
  }
}

async function insertNewSheet(prefillText = '') {
  if (isRunning) return;
  audio.playDing();
  audio.playReturn();

  sheetCount++;
  $('sheet-number').textContent = `SHEET ${String(sheetCount).padStart(2, '0')}`;
  colPos = 0;
  bellRungForLine = false;
  updateCarriage(true);

  const paper = $('paper');
  paper.classList.remove('new-sheet');
  void paper.offsetWidth;
  paper.classList.add('new-sheet');

  renderPaper(prefillText, false);
  const el = $('paper-text');
  el.focus();

  // Move cursor to end
  const range = document.createRange();
  range.selectNodeContents(el);
  range.collapse(false);
  const sel = window.getSelection();
  sel.removeAllRanges();
  sel.addRange(range);
}

// ── Init & Event Wiring ──────────────────────────────────────────────────────

async function init() {
  buildTypebarBasket();
  $('sheet-location').textContent = pickNoirLocation();
  const slips = Array.from(document.querySelectorAll('.slip-btn')).map((b) => b.dataset.text).filter(Boolean);
  if (slips.length) {
    renderPaper(slips[Math.floor(Math.random() * slips.length)], false);
  }
  setLamp('busy', 'Loading Mica Looped v3…');

  try {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    const [loadedSession, loadedTokenizer] = await Promise.all([
      ort.InferenceSession.create(MODEL_PATH, { executionProviders: ['wasm'] }),
      loadTokenizer(TOKENIZER_PATH),
    ]);
    session = loadedSession;
    tokenizer = loadedTokenizer;
    badTokenIds = findBadTokenIds(tokenizer);

    $('generate-btn').disabled = false;
    setLamp('ready', 'Ready. Click paper or press TYPE.');
  } catch (err) {
    setLamp('error', `Failed to load model: ${err.message}`);
    console.error(err);
  }
}

async function openPulledSheet() {
  const text = getPaperText().trim();
  if (!text) return;
  await audio.ready();
  audio.playPull();
  $('pulled-sheet-location').textContent = $('sheet-location').textContent;
  $('pulled-sheet-number').textContent = $('sheet-number').textContent;
  $('pulled-paper-text').textContent = text;
  $('sheet-modal').hidden = false;
  document.body.style.overflow = 'hidden';
}

function closePulledSheet() {
  if ($('sheet-modal').hidden) return;
  audio.playReturn();
  $('sheet-modal').hidden = true;
  document.body.style.overflow = '';
}

document.addEventListener('DOMContentLoaded', () => {
  $('generate-btn').addEventListener('click', () => runTypewriter());
  $('stop-btn').addEventListener('click', () => {
    audio.playButton();
    stopRequested = true;
  });
  document.querySelectorAll('[data-action="pull-sheet"]').forEach((knob) => {
    knob.addEventListener('click', openPulledSheet);
  });
  $('clear-btn').addEventListener('click', () => insertNewSheet(''));

  $('close-sheet-btn').addEventListener('click', closePulledSheet);
  $('sheet-backdrop').addEventListener('click', closePulledSheet);
  $('copy-sheet-btn').addEventListener('click', async () => {
    const text = $('pulled-paper-text').textContent;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      const btn = $('copy-sheet-btn');
      const prev = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => { btn.textContent = prev; }, 1400);
    } catch {
      // Clipboard API unavailable
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closePulledSheet();
  });

  $('temperature').addEventListener('input', () => {
    $('temperature-display').textContent = parseFloat($('temperature').value).toFixed(2);
  });

  // Sound toggle
  $('sound-toggle').addEventListener('click', () => {
    audio.enabled = !audio.enabled;
    $('sound-toggle').classList.toggle('active', audio.enabled);
    $('sound-label').textContent = audio.enabled ? 'Sound ON' : 'Sound OFF';
    if (audio.enabled) audio.playDing();
  });

  // Case-opening prompt slips
  document.querySelectorAll('.slip-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (isRunning) return;
      insertNewSheet(btn.dataset.text);
    });
  });

  // Live mechanical sound & hammers when the user types directly on the paper!
  const paperText = $('paper-text');
  paperText.addEventListener('keydown', (e) => {
    if (isRunning) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'Enter') {
      advanceMechanicsForChar('\n');
    } else if (e.key.length === 1) {
      advanceMechanicsForChar(e.key);
    }
  });

  // Paste as plain text only so no HTML junk enters the sheet
  paperText.addEventListener('paste', (e) => {
    e.preventDefault();
    const plain = (e.clipboardData || window.clipboardData).getData('text/plain');
    document.execCommand('insertText', false, plain);
  });

  init();
});
