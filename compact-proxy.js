#!/usr/bin/env node
'use strict';
// Context compaction proxy for a local LLM server.
//
// The engine keeps its real window (say 262144). The agent is told the window
// is much larger (say 1M), so it never cuts the history itself. This proxy
// forwards the full transcript while it fits — which keeps the prefix cache
// warm — and once the real window is nearly full it summarizes the older turns
// once and keeps the recent tail verbatim. The engine never sees more than it
// has.
//
// Node.js standard library only. No dashboard, no dependencies.
//
//   node compact-proxy.js --upstream http://127.0.0.1:8080 --port 8081
//   node compact-proxy.js --config ./config.json --print-config
//   node compact-proxy.js --help
//
// Every threshold lives in config.json; every value can be overridden on the
// command line (--set key=value, or the dedicated flags). Run with --help for
// the full list.

const fs = require('fs');
const http = require('http');
const https = require('https');
const path = require('path');

const { USAGE, buildConfig, settingsFor, resolveCtx, FALLBACK_CTX } = require('./lib/config');
const { createLogger } = require('./lib/log');
const { createEstimator } = require('./lib/estimate');
const { createSummarizer } = require('./lib/summarize');
const { SessionStore } = require('./lib/session');
const { createCompactor } = require('./lib/compact');
const { detectContextWindow } = require('./lib/detect');

const HOP_BY_HOP = new Set([
  'connection', 'keep-alive', 'proxy-connection', 'transfer-encoding', 'upgrade', 'te', 'trailer'
]);
const SKIP_RES_HEADERS = new Set(['connection', 'keep-alive', 'transfer-encoding']);

function routeFor(url) {
  const p = (url || '').split('?')[0];
  if (/\/v1\/messages\/?$/.test(p) || /\/messages\/?$/.test(p)) return 'anthropic';
  if (/\/(chat\/)?completions\/?$/.test(p)) return 'openai';
  return null;
}

function readBody(req, maxBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let overflow = false;
    req.on('data', (c) => {
      size += c.length;
      if (size > maxBytes) {
        if (!overflow) {
          overflow = true;
          const err = new Error(`request body larger than ${Math.round(maxBytes / 1048576)} MB`);
          err.statusCode = 413;
          reject(err);
        }
        return;   // keep draining so the client gets the answer instead of a reset
      }
      if (!overflow) chunks.push(c);
    });
    req.on('end', () => { if (!overflow) resolve(Buffer.concat(chunks)); });
    req.on('error', reject);
  });
}

function forwardHeaders(src, host) {
  const out = {};
  for (const [k, v] of Object.entries(src)) {
    if (!HOP_BY_HOP.has(k.toLowerCase())) out[k] = v;
  }
  if (host) out.host = host;
  delete out.origin;
  delete out['sec-fetch-site'];
  delete out['sec-fetch-mode'];
  delete out['sec-fetch-dest'];
  return out;
}

function copyResHeaders(src) {
  const out = {};
  for (const [k, v] of Object.entries(src)) {
    if (!SKIP_RES_HEADERS.has(k.toLowerCase())) out[k] = v;
  }
  return out;
}

// Real prompt size out of either usage shape:
//   openai    { prompt_tokens, completion_tokens }
//   anthropic { input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens }
// Anthropic reports cached tokens outside input_tokens, so they are added back
// to get the size of the prompt the engine actually had to hold.
function promptTokensOf(usage) {
  if (!usage || typeof usage !== 'object') return 0;
  const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
  const openai = num(usage.prompt_tokens);
  if (openai > 0) return openai;
  return num(usage.input_tokens) + num(usage.cache_read_input_tokens) + num(usage.cache_creation_input_tokens);
}

// Input/output split for the optional usage hook (same rules as above).
function usageOf(usage) {
  return { input: promptTokensOf(usage), output: completionTokensOf(usage) };
}

function completionTokensOf(usage) {
  if (!usage || typeof usage !== 'object') return 0;
  const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
  return num(usage.completion_tokens) || num(usage.output_tokens);
}

function parseSseUsage(line) {
  const s = line.trim();
  if (!s.startsWith('data:')) return null;
  const payload = s.slice(5).trim();
  if (!payload || payload === '[DONE]') return null;
  try {
    const obj = JSON.parse(payload);
    if (!obj || typeof obj !== 'object') return null;
    if (obj.usage) return obj.usage;
    if (obj.message && obj.message.usage) return obj.message.usage;
    if (obj.delta && obj.delta.usage) return obj.delta.usage;
    return null;
  } catch {
    return null;
  }
}

function redactConfig(cfg) {
  const copy = JSON.parse(JSON.stringify(cfg));
  if (copy.upstream && copy.upstream.authorization) copy.upstream.authorization = '***';
  return copy;
}

// ---------------------------------------------------------------------------
// server
// ---------------------------------------------------------------------------
function createServer(opts) {
  const options = opts || {};
  const log = options.log || createLogger('info');
  let config = options.config;
  const getConfig = () => config;

  let ctxSource = 'config';
  const upstreamUrl = () => new URL(getConfig().upstream.url);
  const agent = options.agent || new (upstreamUrl().protocol === 'https:' ? https : http).Agent({
    keepAlive: true,
    maxSockets: 32
  });

  const counters = {
    started: Date.now(),
    requests: 0,
    compactions: 0,
    trims: 0,
    passthrough: 0,
    errors: 0,
    summaries: 0,
    summaryFailures: 0
  };

  const estimator = options.estimator || createEstimator(getConfig().calibration, {
    log,
    file: options.calibrationFile !== undefined
      ? options.calibrationFile
      : path.resolve(options.baseDir || __dirname, getConfig().calibration.file)
  });
  const rawSummarizer = options.summarizer !== undefined
    ? options.summarizer
    : createSummarizer({ log, agent });
  const summarizer = rawSummarizer
    ? async (messages, ctx) => {
      counters.summaries += 1;
      try {
        return await rawSummarizer(messages, ctx);
      } catch (e) {
        counters.summaryFailures += 1;
        throw e;
      }
    }
    : null;
  const store = options.store || new SessionStore(Object.assign({}, getConfig().sessions));
  const compactor = createCompactor({ estimator, summarizer, store, log, getConfig });

  function sendJson(res, code, obj) {
    const payload = Buffer.from(JSON.stringify(obj));
    res.writeHead(code, {
      'Content-Type': 'application/json; charset=utf-8',
      'Content-Length': payload.length,
      'Access-Control-Allow-Origin': '*'
    });
    res.end(payload);
  }

  function upstreamFor(port) {
    const url = upstreamUrl();
    return {
      lib: url.protocol === 'https:' ? https : http,
      host: url.hostname,
      port: port || url.port || (url.protocol === 'https:' ? 443 : 80)
    };
  }

  function pipeUpstream(req, res, headers, bodyBuf, ctx) {
    const cfg = getConfig();
    const target = upstreamFor(ctx.port);
    let clientGone = false;
    let upstreamReq = null;
    let finished = false;
    const sentAt = performance.now();
    let firstByteMs = null;
    const onUsage = typeof options.onUsage === 'function' ? options.onUsage : null;

    // Registered before the upstream request exists: a client that disconnects
    // while the engine is still thinking must stop the generation too.
    res.on('close', () => {
      if (finished || res.writableEnded) return;
      clientGone = true;
      log.debug(`${ctx.label}: client disconnected, stopping upstream`);
      if (upstreamReq) upstreamReq.destroy();
    });

    const upstream = upstreamReq = target.lib.request({
      host: target.host,
      port: target.port,
      path: req.url,
      method: req.method,
      headers,
      agent
    }, (up) => {
      if (clientGone) { up.destroy(); return; }
      res.writeHead(up.statusCode, copyResHeaders(up.headers));
      res.flushHeaders();
      const contentType = up.headers['content-type'] || '';
      const isSse = contentType.includes('event-stream');
      const isJson = contentType.includes('json') && !isSse;
      const jsonChunks = [];
      let jsonSize = 0;
      let sseBuf = '';
      let usage = null;

      up.on('data', (chunk) => {
        if (firstByteMs === null) firstByteMs = performance.now() - sentAt;
        res.write(chunk);
        if (isSse) {
          sseBuf += chunk.toString('utf8');
          let idx;
          while ((idx = sseBuf.indexOf('\n')) >= 0) {
            const found = parseSseUsage(sseBuf.slice(0, idx));
            sseBuf = sseBuf.slice(idx + 1);
            if (found) usage = found;
          }
        } else if (isJson && jsonSize < 64 * 1048576) {
          jsonSize += chunk.length;
          jsonChunks.push(chunk);
        }
      });

      up.on('end', () => {
        finished = true;
        res.end();
        if (isSse) {
          const found = parseSseUsage(sseBuf);
          if (found) usage = found;
        } else if (isJson) {
          try { usage = JSON.parse(Buffer.concat(jsonChunks).toString('utf8')).usage || null; } catch { usage = null; }
        }
        const promptTokens = promptTokensOf(usage);
        if (onUsage && usage) {
          // dur/ttft are measured from the moment the request was sent, not from
          // the response headers, so a slow first token shows up as a slow ttft.
          const durMs = performance.now() - sentAt;
          try {
            onUsage({
              model: ctx.model || null,
              usage: usageOf(usage),
              promptTokens,
              durMs,
              ttftMs: firstByteMs === null ? 0 : firstByteMs,
              streaming: isSse,
              port: target.port,
              path: req.url
            });
          } catch (e) {
            log.warn(`usage hook failed: ${e.message}`);
          }
        }
        if (promptTokens > 0) {
          if (ctx.sentBytes && ctx.sentImages === 0) {
            estimator.calibrate(ctx.sentBytes, ctx.sentImages, promptTokens);
          }
          if (ctx.key && ctx.ref) {
            const conv = store.peek(ctx.key);
            // only if no newer request of this session has been prepared meanwhile
            if (conv && conv.pendingRef === ctx.ref) {
              conv.realTokens = promptTokens;
              conv.realClientLen = conv.client.length;
            }
          }
          log.debug(`${ctx.label}: engine prompt ${promptTokens} tok`);
        }
      });

      up.on('error', (e) => {
        if (clientGone) return;
        counters.errors += 1;
        log.warn(`upstream error: ${e.message}`);
        if (!res.headersSent) {
          res.writeHead(502, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { message: `upstream unreachable: ${e.message}` } }));
        } else {
          res.end();
        }
      });
    });

    upstream.on('error', (e) => {
      if (clientGone || res.writableEnded) return;
      counters.errors += 1;
      if (!res.headersSent) {
        res.writeHead(502, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { message: `upstream unreachable: ${e.message}` } }));
      } else {
        res.end();
      }
    });
    if (cfg.upstream.timeoutMs > 0) {
      upstream.setTimeout(cfg.upstream.timeoutMs, () => {
        counters.errors += 1;
        log.warn(`upstream timeout after ${cfg.upstream.timeoutMs} ms`);
        upstream.destroy(new Error('upstream timeout'));
      });
    }

    if (bodyBuf) upstream.end(bodyBuf);
    else req.pipe(upstream);
    return upstream;
  }

  async function handleCompletion(req, res, mode) {
    const cfg = getConfig();
    let raw;
    try {
      raw = await readBody(req, cfg.upstream.maxBodyMb * 1048576);
    } catch (e) {
      if (res.headersSent) return;
      return sendJson(res, e.statusCode || 400, { error: { message: e.message } });
    }

    let obj = null;
    try {
      obj = JSON.parse(raw.toString('utf8'));
    } catch {
      obj = null;
    }
    if (!obj || typeof obj !== 'object') {
      // not JSON: forward untouched
      counters.passthrough += 1;
      const headers = forwardHeaders(req.headers, null);
      headers['content-length'] = raw.length;
      return pipeUpstream(req, res, headers, raw, { port: null, label: 'raw' });
    }

    if (cfg.injectStreamUsage && mode === 'openai' && obj.stream) {
      obj.stream_options = Object.assign({}, obj.stream_options, { include_usage: true });
    }

    const controller = new AbortController();
    res.on('close', () => controller.abort());

    let result = { body: obj, changed: false, action: 'disabled' };
    try {
      result = await compactor.apply(obj, {
        headers: req.headers,
        upstreamUrl: upstreamUrl(),
        upstreamPort: upstreamUrl().port || (upstreamUrl().protocol === 'https:' ? 443 : 80),
        signal: controller.signal
      });
    } catch (e) {
      counters.errors += 1;
      log.warn(`compaction error, forwarding untouched: ${e.message}`);
      result = { body: obj, changed: false, action: 'error' };
    }
    if (controller.signal.aborted || res.writableEnded) return;   // client gave up while we were summarizing

    if (result.action === 'compacted') counters.compactions += 1;
    else if (result.action === 'trimmed') counters.trims += 1;
    else if (result.action === 'pass') counters.passthrough += 1;

    const outBody = result.body;
    const bodyBuf = Buffer.from(JSON.stringify(outBody));
    const settings = result.settings || settingsFor(cfg, outBody.model);
    const port = settings.port || null;

    const headers = forwardHeaders(req.headers, null);
    headers['content-length'] = bodyBuf.length;
    if (!headers.authorization) headers.authorization = cfg.upstream.authorization;
    const target = upstreamFor(port);
    headers.host = `${target.host}:${target.port}`;

    let sentBytes = 0;
    let sentImages = 0;
    if (Array.isArray(outBody.messages)) {
      const measured = estimator.bytesOf(outBody.messages, outBody.tools || null);
      sentBytes = measured.bytes;
      sentImages = measured.images;
    }

    pipeUpstream(req, res, headers, bodyBuf, {
      port,
      key: result.key,
      ref: result.ref,
      sentBytes,
      sentImages,
      model: outBody.model || null,
      label: settings.name
    });
  }

  const server = http.createServer((req, res) => {
    counters.requests += 1;
    const cfg = getConfig();
    const pathname = (req.url || '').split('?')[0];

    if (req.method === 'GET' && pathname === '/health') {
      return sendJson(res, 200, {
        ok: true,
        uptimeSeconds: Math.round((Date.now() - counters.started) / 1000),
        upstream: cfg.upstream.url
      });
    }
    if (req.method === 'GET' && pathname === '/stats') {
      return sendJson(res, 200, {
        upstream: cfg.upstream.url,
        thresholds: {
          ctx: resolveCtx(cfg),
          ctxSource: getConfig().compaction.ctx === 'auto' ? 'auto (fallback until detected)' : ctxSource,
          compactAt: cfg.compaction.compactAt,
          hardAt: settingsFor(cfg, null).hardAt,
          tail: cfg.compaction.tail,
          reserve: cfg.compaction.reserve
        },
        counters: Object.assign({}, counters, { sessions: store.size() }),
        calibration: estimator.stats(),
        sessions: store.snapshot()
      });
    }
    if (req.method === 'GET' && pathname === '/config') {
      return sendJson(res, 200, redactConfig(cfg));
    }

    const mode = req.method === 'POST' ? routeFor(req.url) : null;
    if (!mode) {
      counters.passthrough += 1;
      const target = upstreamFor(null);
      const headers = forwardHeaders(req.headers, `${target.host}:${target.port}`);
      return pipeUpstream(req, res, headers, null, { port: null, label: 'passthrough' });
    }
    handleCompletion(req, res, mode).catch((e) => {
      counters.errors += 1;
      log.warn(`request failed: ${e.message}`);
      if (!res.headersSent) sendJson(res, 500, { error: { message: e.message } });
      else res.end();
    });
  });

  server.keepAliveTimeout = 65000;
  server.headersTimeout = 70000;
  server.requestTimeout = 0;

  return {
    server, store, estimator, counters, agent,
    get config() { return config; },
    setConfig(next) { config = next; },

    // 'auto' ctx: ask the engine for its real window. Safe to call again
    // (config reload); a failed detection falls back to compaction.fallbackCtx.
    async detect() {
      const cfg = getConfig();
      if (cfg.compaction.ctx !== 'auto') return null;
      const found = await detectContextWindow(upstreamUrl(), {
        timeoutMs: cfg.compaction.detectTimeoutMs,
        log
      });
      if (found) {
        cfg.compaction.ctx = found.ctx;
        ctxSource = `detected (${found.source})`;
        log.info(`context window detected from ${found.source}: ${found.ctx} tokens`);
      } else {
        cfg.compaction.ctx = cfg.compaction.fallbackCtx || FALLBACK_CTX;
        ctxSource = 'fallback (detection failed)';
        log.warn(`could not detect the engine context window, using ${cfg.compaction.ctx}` +
          ' — set compaction.ctx in config.json if that is wrong');
      }
      return found;
    },

    close() {
      return new Promise((resolve) => {
        server.close(() => resolve());
        agent.destroy();
        if (typeof server.closeAllConnections === 'function') server.closeAllConnections();
      });
    }
  };
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
function main() {
  let built;
  try {
    built = buildConfig({ argv: process.argv.slice(2), baseDir: __dirname });
  } catch (e) {
    process.stderr.write(`config error: ${e.message}\n`);
    process.exit(1);
  }
  const { config, file, fileExists, errors, warnings, actions, unknown } = built;

  if (actions.includes('--help') || actions.includes('-h')) {
    process.stdout.write(USAGE);
    return;
  }
  if (actions.includes('--version') || actions.includes('-v')) {
    let version = '0.0.0';
    try { version = require('./package.json').version; } catch { /* keep default */ }
    process.stdout.write(`${version}\n`);
    return;
  }
  for (const w of warnings) process.stderr.write(`warning: ${w}\n`);
  for (const u of unknown) process.stderr.write(`warning: unknown argument "${u}" ignored\n`);

  if (actions.includes('--check-config')) {
    if (errors.length) {
      for (const e of errors) process.stderr.write(`error: ${e}\n`);
      process.exit(1);
    }
    process.stdout.write(`config ok: ${fileExists ? file : '(no file, using defaults)'}\n`);
    return;
  }
  if (errors.length) {
    for (const e of errors) process.stderr.write(`error: ${e}\n`);
    process.stderr.write('fix config.json or pass --set key=value (see --help)\n');
    process.exit(1);
  }
  if (actions.includes('--print-config')) {
    process.stdout.write(JSON.stringify(config, null, 2) + '\n');
    return;
  }

  const log = createLogger(config.log.level, { timestamps: config.log.timestamps });
  const app = createServer({ config, log, baseDir: __dirname });

  app.detect().catch((e) => log.warn(`context detection failed: ${e.message}`)).then(() => {
    app.server.on('error', (e) => {
      log.error(`cannot listen on ${config.listen.host}:${config.listen.port}: ${e.message}`);
      process.exit(1);
    });
    app.server.listen(config.listen.port, config.listen.host, () => {
      const c = app.config.compaction;
      const s = settingsFor(app.config, null);
      log.info(`context compactor: http://${config.listen.host}:${config.listen.port} -> ${config.upstream.url}`);
      log.info(`ctx ${c.ctx}, compact above ${c.compactAt}, force-trim above ${s.hardAt}, ` +
        `tail ${c.tail}, reserve ${c.reserve}`);
      log.info(`config: ${fileExists ? file : '(defaults)'}` +
        (c.enabled ? '' : ' — compaction DISABLED') + (c.dryRun ? ' — DRY RUN' : ''));
      if (config.profiles.length) {
        log.info(`profiles: ${config.profiles.map((p) => `${p.name}${p.port ? '->' + p.port : ''}`).join(', ')}`);
      }
      if (!fileExists) log.warn('no config.json found: running on built-in defaults');
    });
  });

  // Hot reload: thresholds can be tuned while the proxy keeps serving.
  let watching = null;
  const watch = () => {
    if (!config.watchConfig || !fileExists || watching) return;
    watching = file;
    let last = fs.statSync(file).mtimeMs;
    fs.watchFile(file, { interval: 2000 }, (curr) => {
      if (curr.mtimeMs === last) return;
      last = curr.mtimeMs;
      try {
        const next = buildConfig({ argv: process.argv.slice(2), baseDir: __dirname });
        if (next.errors.length) {
          log.error(`config reload rejected: ${next.errors.join('; ')}`);
          return;
        }
        app.setConfig(next.config);
        log.setLevel(next.config.log.level);
        for (const w of next.warnings) log.warn(w);
        log.info(`config reloaded: compactAt ${next.config.compaction.compactAt}, ` +
          `hardAt ${settingsFor(next.config, null).hardAt}, tail ${next.config.compaction.tail}`);
        if (next.config.compaction.ctx === 'auto') app.detect().catch(() => {});
      } catch (e) {
        log.error(`config reload failed: ${e.message}`);
      }
    });
  };
  watch();

  let closing = false;
  const shutdown = (signal) => {
    if (closing) return;
    closing = true;
    log.info(`${signal}: shutting down`);
    if (watching) fs.unwatchFile(watching);
    app.close().then(() => process.exit(0), () => process.exit(0));
    setTimeout(() => process.exit(0), 3000).unref();
  };
  process.on('SIGINT', () => shutdown('SIGINT'));
  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('uncaughtException', (e) => log.error(`uncaught: ${e && e.stack ? e.stack : e}`));
  process.on('unhandledRejection', (e) => log.error(`unhandled rejection: ${e && e.stack ? e.stack : e}`));
}

if (require.main === module) main();

module.exports = { createServer, promptTokensOf, completionTokensOf, usageOf, parseSseUsage, routeFor };
