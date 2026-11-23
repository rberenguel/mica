import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs';
import { loadTokenizer } from './tokenizer.js';

const BLOCK_SIZE = 512;
const DEFAULT_MODEL = './mica_looped_v3.onnx';
const DEFAULT_LABEL = 'Mica Looped v3 (4.85M)';
const DEFAULT_TOKENIZER = './tokenizer_v3.json';
const DEFAULT_PREFIX_ID = 2; // <|noir|> in tokenizer_v3.json
const TOP_K = 40;
const REP_PENALTY = 1.15;
const REP_WINDOW = 48;
const GRACE_TOKENS = 28;

const yieldToUI = () => new Promise((resolve) => setTimeout(resolve, 0));

// OCR artifacts from 1920s pulp scans to suppress during sampling
const BAD_CHARS = ['¬', '^', '■'];

function findBadTokenIds(tok, extraBlockedIds = []) {
  const bad = new Set(extraBlockedIds);
  for (const idStr of Object.keys(tok.idToToken)) {
    const id = Number(idStr);
    const decoded = tok.decode([id]);
    if (BAD_CHARS.some((ch) => decoded.includes(ch))) {
      bad.add(id);
    }
  }
  return Array.from(bad);
}

// ── Sampling ──────────────────────────────────────────────────────────────────

function sampleLogits(logits, temperature, topK = TOP_K) {
  const n = logits.length;
  const scaled = new Float32Array(n);

  // Top-k truncation to suppress long-tail OCR / rare-token noise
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

// ── Model ─────────────────────────────────────────────────────────────────────

async function loadModel(modelPath) {
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  return ort.InferenceSession.create(modelPath, {
    executionProviders: ['wasm'],
  });
}

async function runModel(session, ids) {
  const seq = ids.slice(-BLOCK_SIZE);
  const T   = seq.length;
  const input = new ort.Tensor(
    'int64',
    BigInt64Array.from(seq, BigInt),
    [1, T],
  );
  const result = await session.run({ input_ids: input });
  const tensor = result.logits;
  const logits = tensor.data;
  // Inference-only ONNX outputs [1, vocab] (already sliced to last token);
  // trace / full-sequence ONNX outputs [1, T, vocab].
  if (tensor.dims.length === 2) {
    return logits.slice();
  }
  const vocabSize = Number(tensor.dims[tensor.dims.length - 1]);
  return logits.slice((T - 1) * vocabSize, T * vocabSize);
}

// ── Post-processing (mirrors generate_origami.py _postprocess) ──────────────

function postprocess(text) {
  if (!text) return text;

  // 1. Capitalise first character
  text = text[0].toUpperCase() + text.slice(1);

  // 2. Capitalise after sentence-ending punctuation + space
  text = text.replace(/([.!?] +)([a-z])/g, (_, boundary, letter) => boundary + letter.toUpperCase());

  // 3. Capitalise after paragraph break (double newline) or newline preceded by .!?
  //    Don't capitalise after mid-sentence newlines — the corpus has OCR line breaks
  text = text.replace(/([.!?])\n([a-z])/g, (_, punct, letter) => punct + '\n' + letter.toUpperCase());
  text = text.replace(/\n\n([a-z])/g, (_, letter) => '\n\n' + letter.toUpperCase());

  // 4. Insert missing space after punctuation before next word
  text = text.replace(/([.!?;,])([A-Za-z])/g, '$1 $2');

  // 5. Fix common stuck-together BPE words
  text = text.replace(/\bThe(man|office|room|hall|door|boy|gun|car|street|house|hotel)\b/gi, 'The $1');
  text = text.replace(/\bA(man|boy|girl|gun|door|room|car|bullet|knife)\b/gi, 'A $1');
  text = text.replace(/\b(Man|Boy|Girl|Gun|Door)([a-z]+)\b/g, '$1 $2');

  // 6. Collapse multiple spaces
  text = text.replace(/ +/g, ' ');

  // 7. Strip isolated number garbage at line edges
  text = text.replace(/^\d+\.? */gm, '');
  text = text.replace(/ *\d+\.?$/gm, '');

  // 8. Strip underscores (OCR artifacts)
  text = text.replace(/_/g, ' ');

  return text;
}

// ── Generation ────────────────────────────────────────────────────────────────

async function* generate(session, tokenizer, prompt, temperature, maxTokens, minTokens = 5, opts = {}) {
  const { prefixId = null, badTokenIds = [], repPenalty = REP_PENALTY } = opts;
  const eotId = 0;
  // Legacy mica_tokenizer.json uses id 1 as <|eos|>; tokenizer_v3.json uses id 1 as <|lit|>.
  const stopIds = prefixId !== null ? [eotId] : [eotId, 1];

  const promptIds = tokenizer.encode(prompt);
  let ids = prefixId !== null ? [prefixId, ...promptIds] : promptIds;
  if (ids.length === 0) ids = [0];

  const decodeVisible = (arr) =>
    tokenizer.decode(prefixId !== null ? arr.slice(1) : arr);

  let prevText = decodeVisible(ids);
  let generated = 0;

  for (let i = 0; i < maxTokens + GRACE_TOKENS; i++) {
    const modelInput =
      prefixId !== null && ids.length > BLOCK_SIZE
        ? [prefixId, ...ids.slice(-(BLOCK_SIZE - 1))]
        : ids;
    const logits = await runModel(session, modelInput);

    // Mask OCR artifact tokens and non-stop domain tags
    for (const bid of badTokenIds) {
      if (bid >= 0 && bid < logits.length) logits[bid] = -Infinity;
    }

    if (generated < minTokens) {
      for (const sid of stopIds) logits[sid] = -Infinity;
    }

    // Light repetition penalty over recent tokens
    if (repPenalty > 1.0) {
      const start = Math.max(prefixId !== null ? 1 : 0, ids.length - REP_WINDOW);
      const seen = new Set();
      for (let j = start; j < ids.length; j++) {
        const tid = ids[j];
        if (seen.has(tid)) continue;
        seen.add(tid);
        if (logits[tid] > 0) logits[tid] /= repPenalty;
        else logits[tid] *= repPenalty;
      }
    }

    const nextId = sampleLogits(logits, temperature);
    generated++;

    if (stopIds.includes(nextId) && generated >= minTokens) {
      break;
    }

    ids.push(nextId);

    const fullText = decodeVisible(ids);
    if (fullText.length > prevText.length) {
      const newText = fullText.slice(prevText.length);
      prevText = fullText;
      yield newText;
    }

    // After maxTokens, allow a short grace window to land on a sentence boundary (and close open quotes)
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

// ── UI ────────────────────────────────────────────────────────────────────────

const $ = (id) => document.getElementById(id);

const tokenizerCache = new Map();
let session = null;
let tokenizer = null;
let badTokenIds = [];
let stopRequested = false;
let currentModelPath = DEFAULT_MODEL;
let currentModelLabel = DEFAULT_LABEL;
let currentPrefixId = DEFAULT_PREFIX_ID;

async function getTokenizer(url) {
  if (!tokenizerCache.has(url)) {
    tokenizerCache.set(url, await loadTokenizer(url));
  }
  return tokenizerCache.get(url);
}

async function switchModel(path, label, tokenizerPath = './mica_tokenizer.json', prefixId = null) {
  currentModelPath = path;
  currentModelLabel = label;
  currentPrefixId = prefixId;

  $('status').textContent = `Loading ${label}…`;
  $('generate-btn').disabled = true;
  $('continue-btn').disabled = true;

  try {
    const [loadedSession, loadedTokenizer] = await Promise.all([
      loadModel(path),
      getTokenizer(tokenizerPath),
    ]);
    session = loadedSession;
    tokenizer = loadedTokenizer;
    // Block <|lit|> (1) and <|noir|> (2) from being emitted mid-story on v3
    badTokenIds = findBadTokenIds(tokenizer, prefixId !== null ? [1, 2] : []);
    $('status').textContent = `${label} ready.`;
    $('generate-btn').disabled = false;
    $('continue-btn').disabled = false;
  } catch (err) {
    $('status').textContent = `Error loading ${label}: ${err.message}`;
    console.error(err);
  }
}

async function init() {
  await switchModel(DEFAULT_MODEL, DEFAULT_LABEL, DEFAULT_TOKENIZER, DEFAULT_PREFIX_ID);
}

async function onGenerate() {
  if (!session || !tokenizer) return;

  const prompt      = $('prompt').value.trim();
  const temperature = parseFloat($('temperature').value);
  const maxTokens   = parseInt($('max-tokens').value, 10);

  if (!prompt) return;

  $('generate-btn').disabled = true;
  $('continue-btn').disabled = true;
  $('stop-btn').disabled = false;
  $('output').textContent = prompt;
  $('status').textContent = `Generating with ${currentModelLabel}…`;
  stopRequested = false;

  let rawText = prompt;
  try {
    await yieldToUI();
    const genOpts = { prefixId: currentPrefixId, badTokenIds };
    for await (const token of generate(session, tokenizer, prompt, temperature, maxTokens, 5, genOpts)) {
      if (stopRequested) break;
      rawText += token;
      $('output').textContent = postprocess(rawText);
      await yieldToUI();
    }
    $('output').textContent = postprocess(rawText);
    $('status').textContent = stopRequested ? 'Stopped.' : `Done (${currentModelLabel}).`;
  } catch (err) {
    $('status').textContent = `Error: ${err.message}`;
    console.error(err);
  } finally {
    $('generate-btn').disabled = false;
    $('continue-btn').disabled = false;
    $('stop-btn').disabled = true;
  }
}

function onStop() {
  stopRequested = true;
}

function stripSpuriousNewlines(text) {
  // Collapse mid-sentence single newlines (OCR artifacts) to spaces.
  // Keep double newlines (paragraph breaks) and newlines after sentence endings.
  return text
    .replace(/([^\n.!?])\n([^\n])/g, '$1 $2')
    .replace(/\n{3,}/g, '\n\n');
}

async function onContinue() {
  if (!session || !tokenizer) return;

  const output = stripSpuriousNewlines($('output').textContent.trim());
  if (!output) return;

  const temperature = parseFloat($('temperature').value);
  const maxTokens   = parseInt($('max-tokens').value, 10);

  $('generate-btn').disabled = true;
  $('continue-btn').disabled = true;
  $('stop-btn').disabled = false;
  $('status').textContent = `Continuing with ${currentModelLabel}…`;
  stopRequested = false;

  let rawText = output;
  try {
    await yieldToUI();
    const genOpts = { prefixId: currentPrefixId, badTokenIds };
    for await (const token of generate(session, tokenizer, output, temperature, maxTokens, 5, genOpts)) {
      if (stopRequested) break;
      rawText += token;
      $('output').textContent = postprocess(rawText);
      await yieldToUI();
    }
    $('output').textContent = postprocess(rawText);
    $('status').textContent = stopRequested ? 'Stopped.' : `Done (${currentModelLabel}).`;
  } catch (err) {
    $('status').textContent = `Error: ${err.message}`;
    console.error(err);
  } finally {
    $('generate-btn').disabled = false;
    $('continue-btn').disabled = false;
    $('stop-btn').disabled = true;
  }
}

function onTempChange() {
  $('temperature-display').textContent = parseFloat($('temperature').value).toFixed(2);
}

document.addEventListener('DOMContentLoaded', () => {
  $('generate-btn').addEventListener('click', onGenerate);
  $('stop-btn').addEventListener('click', onStop);
  $('continue-btn').addEventListener('click', onContinue);
  $('temperature').addEventListener('input', onTempChange);

  // Wire example prompt buttons
  document.querySelectorAll('.example-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('prompt').value = btn.dataset.text;
      $('prompt').focus();
    });
  });

  // Wire model selector buttons
  document.querySelectorAll('.model-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.model-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const tokPath = './' + (btn.dataset.tokenizer || 'mica_tokenizer.json');
      const prefixId = btn.dataset.prefixId !== undefined ? Number(btn.dataset.prefixId) : null;
      switchModel('./' + btn.dataset.model, btn.dataset.label, tokPath, prefixId);
    });
  });

  init();
});
