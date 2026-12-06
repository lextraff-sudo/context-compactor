'use strict';
// Token estimation.
//
// Counting bytes is the only thing that works for every backend without a
// tokenizer, but bytes are not tokens: Slovak diacritics are 2 bytes per
// character and tool JSON is dense, so a fixed ratio is wrong by up to 2.5x.
// The engine reports the real prompt size in every reply, so the ratio
// (tokens per byte, "bpt") is learned from real traffic and persisted.
//
// Images are not text: they cost a flat, configurable number of tokens and
// never take part in the calibration.

const fs = require('fs');
const path = require('path');
const { messageText } = require('./messages');

const OVERHEAD_BYTES = 2048;   // chat template, role markers, generation prompt
const PER_MESSAGE_BYTES = 8;   // role + separators of one message
const PER_TOOL_BYTES = 16;     // name + schema wrapper of one tool definition

function createEstimator(cal, opts) {
  const options = opts || {};
  const log = options.log || { debug() {}, info() {}, warn() {} };
  const file = options.file ? path.resolve(options.file) : null;
  const clamp = (v) => Math.min(cal.max, Math.max(cal.min, v));

  let bpt = clamp(cal.initial);
  let samples = 0;
  let lastPrompt = 0;

  if (file && fs.existsSync(file)) {
    try {
      const saved = JSON.parse(fs.readFileSync(file, 'utf8'));
      if (saved && typeof saved.bpt === 'number' && Number.isFinite(saved.bpt)) {
        bpt = clamp(saved.bpt);
        samples = Number(saved.samples) || 0;
        lastPrompt = Number(saved.lastPrompt) || 0;
      }
    } catch (e) {
      log.warn(`calibration file ignored (${e.message})`);
    }
  }

  function persist() {
    if (!file) return;
    try {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      const tmp = `${file}.${process.pid}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify({
        bpt: Number(bpt.toFixed(4)),
        samples,
        lastPrompt,
        updated: new Date().toISOString()
      }));
      fs.renameSync(tmp, file);
    } catch (e) {
      log.debug(`calibration not saved: ${e.message}`);
    }
  }

  return {
    get bpt() { return bpt; },
    get samples() { return samples; },
    get lastPrompt() { return lastPrompt; },

    // Text bytes of a request: everything that is proportional to tokens.
    bytesOf(messages, tools) {
      let bytes = OVERHEAD_BYTES;
      let images = 0;
      for (const message of messages || []) {
        const parts = messageText(message);
        bytes += Buffer.byteLength(parts.text, 'utf8') + PER_MESSAGE_BYTES;
        images += parts.images;
      }
      if (tools && tools.length) {
        bytes += Buffer.byteLength(JSON.stringify(tools), 'utf8') + PER_TOOL_BYTES * tools.length;
      }
      return { bytes, images };
    },

    // Tokens of one message WITHOUT the fixed overhead — used when adding up
    // messages one by one (a per-message call must not add the template twice).
    tokensOfMessage(message, imageTokens) {
      const parts = messageText(message);
      const bytes = Buffer.byteLength(parts.text, 'utf8') + PER_MESSAGE_BYTES;
      return Math.round(bytes * bpt) + parts.images * imageTokens;
    },

    tokens(messages, tools, imageTokens) {
      const { bytes, images } = this.bytesOf(messages, tools);
      return Math.round(bytes * bpt) + images * (imageTokens === undefined ? 0 : imageTokens);
    },

    // Feed the engine's real prompt size back into the ratio.
    calibrate(bytes, images, promptTokens) {
      if (!cal.enabled) return false;
      if (images > 0) return false;                       // image cost is a guess, not a ratio
      if (!(bytes >= cal.minBytes) || !(promptTokens > 0)) return false;
      const ratio = clamp(promptTokens / bytes);
      const before = bpt;
      if (samples < 2) bpt = clamp((bpt * samples + ratio) / (samples + 1));
      else bpt = clamp(bpt * (1 - cal.ema) + ratio * cal.ema);
      samples += 1;
      lastPrompt = promptTokens;
      persist();
      if (Math.abs(bpt - before) / before > 0.05) {
        log.info(`calibration: ${ratio.toFixed(3)} tok/B (real ${promptTokens} / ${Math.round(bytes)} B) -> bpt ${bpt.toFixed(3)}`);
      }
      return true;
    },

    stats() {
      return { bpt: Number(bpt.toFixed(4)), samples, lastPrompt, file };
    }
  };
}

module.exports = { createEstimator, OVERHEAD_BYTES, PER_MESSAGE_BYTES, PER_TOOL_BYTES };
