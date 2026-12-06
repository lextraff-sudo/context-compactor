'use strict';
// End to end: a fake engine behind the proxy, real HTTP on both sides.
const test = require('node:test');
const assert = require('node:assert');
const http = require('http');

const { createServer } = require('../compact-proxy');
const { makeConfig, silent, history, validityErrors } = require('./helpers');

function listen(server) {
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));
}

function close(server) {
  return new Promise((resolve) => server.close(resolve));
}

function fakeEngine(received) {
  return http.createServer((req, res) => {
    let raw = '';
    req.on('data', (c) => { raw += c; });
    req.on('end', () => {
      let obj = null;
      try { obj = JSON.parse(raw); } catch { obj = null; }
      received.push({ url: req.url, headers: req.headers, body: obj });

      if (req.url === '/props') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ default_generation_settings: { n_ctx: 20000 } }));
      }
      if (req.url === '/health-upstream') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end('{"ok":true}');
      }
      const last = obj && obj.messages && obj.messages[obj.messages.length - 1];
      const isSummary = last && typeof last.content === 'string' && last.content.startsWith('You compact');
      if (isSummary) {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({
          choices: [{ message: { content: 'SUMMARY TEXT' }, finish_reason: 'stop' }],
          usage: { prompt_tokens: 100, completion_tokens: 10 }
        }));
      }
      if (obj && obj.stream) {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n');
        res.write('data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":4242,"completion_tokens":7}}\n\n');
        return res.end('data: [DONE]\n\n');
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        choices: [{ message: { content: 'hi' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 1234, completion_tokens: 5 }
      }));
    });
  });
}

async function withProxy(overrides, fn) {
  const received = [];
  const engine = fakeEngine(received);
  const enginePort = await listen(engine);
  const config = makeConfig(Object.assign({
    listen: { port: 0 },
    upstream: { url: `http://127.0.0.1:${enginePort}` },
    compaction: { ctx: 20000, compactAt: 8000, tail: 2000, reserve: 1000, minGainRatio: 0.2, imageTokens: 100 }
  }, overrides || {}));
  const app = createServer({ config, log: silent, calibrationFile: null });
  const port = await listen(app.server);
  try {
    return await fn({ port, received, app, enginePort });
  } finally {
    await app.close();
    await close(engine);
  }
}

test('a long history is compacted before it reaches the engine', async () => {
  await withProxy({}, async ({ port, received, app }) => {
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', messages: history(30, 500) })
    });
    assert.strictEqual(res.status, 200);
    const json = await res.json();
    assert.strictEqual(json.choices[0].message.content, 'hi');

    const summaryCall = received.find((r) => r.body && r.body.messages &&
      String(r.body.messages[r.body.messages.length - 1].content).startsWith('You compact'));
    assert.ok(summaryCall, 'the engine was asked for a summary');

    const forwarded = received[received.length - 1].body;
    assert.ok(forwarded.messages.some((m) => String(m.content).includes('SUMMARY OF EARLIER TURNS')));
    assert.ok(forwarded.messages.length < 60);
    assert.deepStrictEqual(validityErrors(forwarded.messages), []);
    assert.ok(app.counters.compactions === 1);
  });
});

test('a short history is forwarded untouched', async () => {
  await withProxy({}, async ({ port, received }) => {
    const messages = history(2, 100);
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', messages })
    });
    assert.strictEqual(res.status, 200);
    assert.strictEqual(received.length, 1);
    assert.deepStrictEqual(received[0].body.messages, messages);
  });
});

test('streaming works and the engine prompt size is remembered', async () => {
  await withProxy({}, async ({ port, app }) => {
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', stream: true, messages: history(2, 100) })
    });
    assert.strictEqual(res.status, 200);
    const text = await res.text();
    assert.ok(text.includes('data: [DONE]'));

    const stats = await (await fetch(`http://127.0.0.1:${port}/stats`)).json();
    const session = Object.values(stats.sessions)[0];
    assert.strictEqual(session.realTokens, 4242);
    assert.ok(app.counters.passthrough >= 1);
  });
});

test('stream_options.include_usage is added only when asked for', async () => {
  await withProxy({}, async ({ port, received }) => {
    await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', stream: true, messages: history(2, 100) })
    });
    assert.strictEqual(received[0].body.stream_options.include_usage, true);
  });
});

test('health, stats and config endpoints answer', async () => {
  await withProxy({}, async ({ port }) => {
    const health = await (await fetch(`http://127.0.0.1:${port}/health`)).json();
    assert.strictEqual(health.ok, true);
    const stats = await (await fetch(`http://127.0.0.1:${port}/stats`)).json();
    assert.strictEqual(stats.thresholds.compactAt, 8000);
    assert.strictEqual(stats.thresholds.hardAt, 19000);
    const cfg = await (await fetch(`http://127.0.0.1:${port}/config`)).json();
    assert.strictEqual(cfg.upstream.authorization, '***');
  });
});

test('other routes are passed through', async () => {
  await withProxy({}, async ({ port, received }) => {
    const res = await fetch(`http://127.0.0.1:${port}/health-upstream`);
    assert.strictEqual(res.status, 200);
    assert.strictEqual((await res.json()).ok, true);
    assert.ok(received.some((r) => r.url === '/health-upstream'));
  });
});

test('a body over the limit is rejected with 413', async () => {
  await withProxy({ upstream: { maxBodyMb: 1 } }, async ({ port }) => {
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', messages: [{ role: 'user', content: 'x'.repeat(2 * 1048576) }] })
    });
    assert.strictEqual(res.status, 413);
  });
});

test('compaction disabled is a plain proxy', async () => {
  await withProxy({ compaction: { enabled: false } }, async ({ port, received }) => {
    await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', messages: history(30, 500) })
    });
    assert.strictEqual(received.length, 1);
    assert.strictEqual(received[0].body.messages.length, 60);
  });
});

test('a broken engine gives 502, not a crash', async () => {
  const received = [];
  const engine = fakeEngine(received);
  const enginePort = await listen(engine);
  await close(engine);   // nothing is listening any more

  const config = makeConfig({
    listen: { port: 0 },
    upstream: { url: `http://127.0.0.1:${enginePort}` },
    compaction: { ctx: 20000, compactAt: 8000, tail: 2000, reserve: 1000 }
  });
  const app = createServer({ config, log: silent, calibrationFile: null });
  const port = await listen(app.server);
  try {
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', messages: history(2, 100) })
    });
    assert.strictEqual(res.status, 502);
  } finally {
    await app.close();
  }
});

test('the context window is detected from the engine when ctx is auto', async () => {
  const received = [];
  const engine = fakeEngine(received);
  const enginePort = await listen(engine);
  const config = makeConfig({
    listen: { port: 0 },
    upstream: { url: `http://127.0.0.1:${enginePort}` },
    compaction: { ctx: 'auto', fallbackCtx: 262144, compactAt: 8000, tail: 2000, reserve: 1000 }
  });
  const app = createServer({ config, log: silent, calibrationFile: null });
  const port = await listen(app.server);
  try {
    assert.strictEqual((await (await fetch(`http://127.0.0.1:${port}/stats`)).json()).thresholds.ctx, 262144);
    const found = await app.detect();
    assert.deepStrictEqual(found, { ctx: 20000, source: '/props' });
    const stats = await (await fetch(`http://127.0.0.1:${port}/stats`)).json();
    assert.strictEqual(stats.thresholds.ctx, 20000);
    assert.strictEqual(stats.thresholds.hardAt, 19000);
  } finally {
    await app.close();
    await close(engine);
  }
});

test('detection is skipped when ctx is a number', async () => {
  await withProxy({}, async ({ app }) => {
    assert.strictEqual(await app.detect(), null);
  });
});

test('a client that disconnects stops the engine', async () => {
  let upstreamClosed = false;
  let upstreamSawRequest = false;
  const engine = http.createServer((req, res) => {
    upstreamSawRequest = true;
    req.on('close', () => { upstreamClosed = true; });
    // never answer: the client gives up first
  });
  const enginePort = await listen(engine);
  const config = makeConfig({
    listen: { port: 0 },
    upstream: { url: `http://127.0.0.1:${enginePort}` },
    compaction: { ctx: 20000, compactAt: 8000, tail: 2000, reserve: 1000 }
  });
  const app = createServer({ config, log: silent, calibrationFile: null });
  const port = await listen(app.server);
  try {
    const ac = new AbortController();
    const p = fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      signal: ac.signal,
      body: JSON.stringify({ model: 'm', messages: [{ role: 'user', content: 'hi' }] })
    }).catch(() => 'aborted');
    await new Promise((r) => setTimeout(r, 300));
    assert.ok(upstreamSawRequest, 'the request reached the engine');
    ac.abort();
    assert.strictEqual(await p, 'aborted');
    for (let i = 0; i < 40 && !upstreamClosed; i++) await new Promise((r) => setTimeout(r, 50));
    assert.ok(upstreamClosed, 'the engine connection was closed, not left generating');
  } finally {
    await app.close();
    await close(engine);
  }
});

test('the optional usage hook reports tokens, duration and time to first token', async () => {
  const seen = [];
  const received = [];
  const engine = fakeEngine(received);
  const enginePort = await listen(engine);
  const config = makeConfig({
    listen: { port: 0 },
    upstream: { url: `http://127.0.0.1:${enginePort}` },
    compaction: { ctx: 20000, compactAt: 8000, tail: 2000, reserve: 1000 }
  });
  const app = createServer({
    config, log: silent, calibrationFile: null,
    onUsage: (u) => seen.push(u)
  });
  const port = await listen(app.server);
  try {
    await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', messages: [{ role: 'user', content: 'hi' }] })
    });
    assert.strictEqual(seen.length, 1);
    assert.strictEqual(seen[0].model, 'm');
    assert.strictEqual(seen[0].usage.input, 1234);
    assert.strictEqual(seen[0].usage.output, 5);
    assert.strictEqual(seen[0].streaming, false);
    assert.ok(seen[0].durMs >= 0);
    assert.ok(seen[0].ttftMs >= 0 && seen[0].ttftMs <= seen[0].durMs + 1);
  } finally {
    await app.close();
    await close(engine);
  }
});

test('a throwing usage hook does not break the request', async () => {
  const received = [];
  const engine = fakeEngine(received);
  const enginePort = await listen(engine);
  const config = makeConfig({ listen: { port: 0 }, upstream: { url: `http://127.0.0.1:${enginePort}` } });
  const app = createServer({
    config, log: silent, calibrationFile: null,
    onUsage: () => { throw new Error('store is down'); }
  });
  const port = await listen(app.server);
  try {
    const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', messages: [{ role: 'user', content: 'hi' }] })
    });
    assert.strictEqual(res.status, 200);
  } finally {
    await app.close();
    await close(engine);
  }
});

test('anthropic style requests are compacted too', async () => {
  await withProxy({}, async ({ port, received }) => {
    const messages = [];
    for (let i = 0; i < 30; i++) {
      messages.push({ role: 'user', content: [{ type: 'text', text: `u${i} ` + 'x'.repeat(500) }] });
      messages.push({ role: 'assistant', content: [{ type: 'text', text: `a${i} ` + 'x'.repeat(500) }] });
    }
    const res = await fetch(`http://127.0.0.1:${port}/v1/messages`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'm', max_tokens: 100, system: 'be nice', messages })
    });
    assert.strictEqual(res.status, 200);
    const forwarded = received[received.length - 1].body;
    assert.strictEqual(forwarded.system, 'be nice');
    assert.ok(forwarded.messages.length < 60);
    assert.ok(forwarded.messages.some((m) => JSON.stringify(m.content).includes('SUMMARY OF EARLIER TURNS')));
  });
});
