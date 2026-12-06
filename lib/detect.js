'use strict';
// Find out the engine's real context window, so the proxy works with zero
// configuration on any backend instead of assuming 262144.
//
// Two shapes are tried, both cheap and side-effect free:
//   GET /props      llama.cpp        -> default_generation_settings.n_ctx
//   GET /v1/models  vLLM / OpenAI-ish -> data[0].max_model_len | context_length
//
// A wrong guess is worse than no guess, so the answer is only used when it is a
// plausible window (>= 8k, <= 10M) and the caller still has a fallback.

const http = require('http');
const https = require('https');

const MIN_CTX = 8192;
const MAX_CTX = 10000000;

function getJson(url, path, timeoutMs) {
  const isTls = url.protocol === 'https:';
  const lib = isTls ? https : http;
  return new Promise((resolve, reject) => {
    let settled = false;
    const done = (err, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (err) reject(err); else resolve(value);
    };
    const req = lib.request({
      host: url.hostname,
      port: url.port || (isTls ? 443 : 80),
      path,
      method: 'GET',
      headers: { Accept: 'application/json' }
    }, (res) => {
      if (res.statusCode < 200 || res.statusCode >= 300) {
        res.resume();
        return done(new Error(`${path} -> HTTP ${res.statusCode}`));
      }
      const chunks = [];
      let size = 0;
      res.on('data', (c) => {
        size += c.length;
        if (size > 1048576) { req.destroy(new Error('too large')); return; }
        chunks.push(c);
      });
      res.on('end', () => {
        try { done(null, JSON.parse(Buffer.concat(chunks).toString('utf8'))); }
        catch (e) { done(e); }
      });
      res.on('error', (e) => done(e));
    });
    const timer = setTimeout(() => {
      req.destroy(new Error('timeout'));
      done(new Error(`timeout after ${timeoutMs} ms`));
    }, timeoutMs);
    req.on('error', (e) => done(e));
    req.end();
  });
}

const SOURCES = [
  {
    path: '/props',
    pick: (j) => (j && j.default_generation_settings && j.default_generation_settings.n_ctx) || (j && j.n_ctx)
  },
  {
    path: '/v1/models',
    pick: (j) => {
      const m = j && Array.isArray(j.data) ? j.data[0] : null;
      if (!m) return null;
      return m.max_model_len || m.context_length || m.context_window || null;
    }
  }
];

// Returns { ctx, source } or null when nothing plausible was found.
async function detectContextWindow(url, opts) {
  const options = opts || {};
  const timeoutMs = options.timeoutMs || 2000;
  const log = options.log || { debug() {} };
  for (const source of SOURCES) {
    let json;
    try {
      json = await getJson(url, source.path, timeoutMs);
    } catch (e) {
      log.debug(`ctx detection: ${source.path} failed (${e.message})`);
      continue;
    }
    let value = null;
    try { value = Number(source.pick(json)); } catch { value = null; }
    if (Number.isFinite(value) && value >= MIN_CTX && value <= MAX_CTX) {
      return { ctx: Math.floor(value), source: source.path };
    }
    log.debug(`ctx detection: ${source.path} gave ${JSON.stringify(value)}`);
  }
  return null;
}

module.exports = { detectContextWindow, getJson, MIN_CTX, MAX_CTX };
