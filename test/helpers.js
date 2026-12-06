'use strict';
const { DEFAULTS, deepMerge } = require('../lib/config');
const { createEstimator } = require('../lib/estimate');
const { SessionStore } = require('../lib/session');
const { createCompactor } = require('../lib/compact');
const { createLogger } = require('../lib/log');

const silent = createLogger('silent');

// Deterministic estimator: 1 byte = 1 token, no calibration, no file.
function makeEstimator(bpt) {
  return createEstimator(
    { enabled: false, initial: bpt || 1, min: 0.05, max: 5, ema: 0.2, minBytes: 0, file: 'x' },
    { file: null, log: silent }
  );
}

function makeConfig(overrides) {
  const cfg = deepMerge(DEFAULTS, overrides || {});
  cfg.calibration.enabled = false;
  cfg.calibration.initial = 1;
  cfg.log.level = 'silent';
  cfg.compaction.imageTokens = 100;
  return cfg;
}

function makeCompactor(overrides, summarizer) {
  const config = makeConfig(overrides);
  const estimator = makeEstimator(1);
  const store = new SessionStore({ ttlMinutes: 60, max: 50 });
  const calls = { summaries: 0, lastProbe: null };
  const sum = summarizer === undefined
    ? async (messages) => {
      calls.summaries += 1;
      calls.lastProbe = messages;
      return { text: 'SUMMARY TEXT', finishReason: 'stop' };
    }
    : summarizer;
  const compactor = createCompactor({
    estimator,
    summarizer: sum,
    store,
    log: silent,
    getConfig: () => config
  });
  return { compactor, config, estimator, store, calls };
}

const ctx = { headers: {}, upstreamUrl: new URL('http://127.0.0.1:8080'), upstreamPort: 8080 };

function user(text) { return { role: 'user', content: text }; }
function assistant(text) { return { role: 'assistant', content: text }; }
function pad(n, ch) { return (ch || 'x').repeat(n); }

// A history of `turns` user/assistant pairs, each message `size` bytes.
function history(turns, size) {
  const out = [];
  for (let i = 0; i < turns; i++) {
    out.push(user(`u${i} ` + pad(size)));
    out.push(assistant(`a${i} ` + pad(size)));
  }
  return out;
}

// Does the engine accept this message list?
function validityErrors(messages) {
  const errors = [];
  const open = new Set();
  messages.forEach((m, i) => {
    if (m.role === 'tool') {
      if (!open.has(m.tool_call_id)) errors.push(`tool result at ${i} has no tool_call`);
      open.delete(m.tool_call_id);
    }
    if (m.role === 'assistant' && Array.isArray(m.tool_calls)) {
      for (const c of m.tool_calls) open.add(c.id);
    }
    if (Array.isArray(m.content)) {
      for (const p of m.content) {
        if (p && p.type === 'tool_result') {
          if (!open.has(p.tool_use_id)) errors.push(`tool_result at ${i} has no tool_use`);
          open.delete(p.tool_use_id);
        }
        if (p && p.type === 'tool_use') open.add(p.id);
      }
    }
  });
  for (const id of open) errors.push(`tool_call ${id} has no result`);
  return errors;
}

module.exports = {
  silent, makeEstimator, makeConfig, makeCompactor, ctx,
  user, assistant, pad, history, validityErrors
};
