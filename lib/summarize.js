'use strict';
// The summary call: one non-streaming request to the same engine that
// rewrites the older turns into a short block of text.
//
// It is the only part of the proxy that can be slow, so it gets a timeout, a
// retry and a fallback: if the backend rejects the optional sampling fields
// (some engines 400 on `reasoning_effort`), the call is repeated without them.

const http = require('http');
const https = require('https');

function postJson(opts) {
  const url = opts.url;
  const isTls = url.protocol === 'https:';
  const lib = isTls ? https : http;
  const raw = Buffer.from(JSON.stringify(opts.body));
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (err, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (opts.signal) opts.signal.removeEventListener('abort', onAbort);
      if (err) reject(err); else resolve(value);
    };
    const req = lib.request({
      host: url.hostname,
      port: opts.port || url.port || (isTls ? 443 : 80),
      path: opts.path,
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Content-Length': raw.length,
        Authorization: opts.authorization || 'Bearer local'
      },
      agent: opts.agent
    }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => finish(null, { status: res.statusCode, text: Buffer.concat(chunks).toString('utf8') }));
      res.on('error', (e) => finish(e));
    });
    const onAbort = () => { req.destroy(new Error('aborted')); finish(new Error('aborted')); };
    if (opts.signal) {
      if (opts.signal.aborted) return onAbort();
      opts.signal.addEventListener('abort', onAbort, { once: true });
    }
    const timer = opts.timeoutMs > 0
      ? setTimeout(() => { req.destroy(new Error(`timeout after ${opts.timeoutMs} ms`)); finish(new Error(`timeout after ${opts.timeoutMs} ms`)); }, opts.timeoutMs)
      : null;
    req.on('error', (e) => finish(e));
    req.end(raw);
  });
}

function extractText(response) {
  const choice = (response && response.choices && response.choices[0]) || {};
  const message = choice.message || {};
  const text = (message.content || message.reasoning_content || '').trim();
  return { text, finishReason: choice.finish_reason || null, usage: response.usage || null };
}

function createSummarizer(opts) {
  const options = opts || {};
  const log = options.log || { debug() {}, warn() {} };
  const agent = options.agent;

  async function attempt(params, ctx) {
    const res = await postJson({
      url: ctx.url,
      port: ctx.port,
      path: ctx.path,
      body: params,
      authorization: ctx.authorization,
      timeoutMs: ctx.timeoutMs,
      agent,
      signal: ctx.signal
    });
    if (res.status >= 400) {
      const err = new Error(`summary HTTP ${res.status}: ${res.text.slice(0, 300)}`);
      err.status = res.status;
      err.retryable = res.status === 408 || res.status === 429 || res.status >= 500;
      err.unsupportedParams = res.status >= 400 && res.status < 500 && !err.retryable;
      throw err;
    }
    let parsed;
    try { parsed = JSON.parse(res.text); } catch (e) { throw new Error(`summary: bad JSON (${e.message})`); }
    return extractText(parsed);
  }

  // messages: the turns to summarize (already fitted to the window).
  // ctx: { url, port, path, authorization, model, maxTokens, temperature,
  //        reasoningEffort, prompt, timeoutMs, retries, signal }
  return async function summarize(messages, ctx) {
    const base = {
      model: ctx.model,
      messages: messages.concat([{ role: 'user', content: ctx.prompt }]),
      max_tokens: ctx.maxTokens,
      stream: false
    };
    const withOptional = Object.assign({}, base);
    if (typeof ctx.temperature === 'number') withOptional.temperature = ctx.temperature;
    if (ctx.reasoningEffort) withOptional.reasoning_effort = ctx.reasoningEffort;

    const tries = Math.max(1, (ctx.retries || 0) + 1);
    let lastError = null;
    for (let i = 0; i < tries; i++) {
      try {
        return await attempt(withOptional, ctx);
      } catch (e) {
        lastError = e;
        if (e.unsupportedParams && (withOptional.temperature !== undefined || withOptional.reasoning_effort !== undefined)) {
          log.debug('summary: backend rejected optional fields, retrying without them');
          try {
            return await attempt(base, ctx);
          } catch (e2) {
            lastError = e2;
          }
        }
        if (!e.retryable && !e.unsupportedParams) break;
        if (i < tries - 1) log.debug(`summary attempt ${i + 1} failed (${e.message}), retrying`);
      }
    }
    throw lastError || new Error('summary failed');
  };
}

module.exports = { createSummarizer, postJson, extractText };
