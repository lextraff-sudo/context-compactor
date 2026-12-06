'use strict';
// Agent-shaped scenarios: interruptions, retries, re-reads, parallel requests,
// restarts and huge tool results. Every request that reaches the engine is
// validated, so a proxy that would send a broken history fails the suite.
const test = require('node:test');
const assert = require('node:assert');
const http = require('http');

const { createServer } = require('../compact-proxy');
const { SessionStore } = require('../lib/session');
const { makeConfig, silent, validityErrors } = require('./helpers');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pad = (n, ch) => (ch || 'x').repeat(n);

function listen(server) {
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));
}
function close(server) {
  return new Promise((resolve) => server.close(resolve));
}

// A fake engine that records what it was asked to do.
function makeEngine(opts) {
  const options = opts || {};
  const state = { forwarded: [], summaryCalls: 0, abortedUpstreams: 0, summaryAborted: 0 };
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (c) => { raw += c; });
    req.on('end', async () => {
      let obj = null;
      try { obj = JSON.parse(raw); } catch { obj = null; }
      const last = obj && obj.messages && obj.messages[obj.messages.length - 1];
      const isSummary = !!(last && typeof last.content === 'string' && last.content.startsWith('You compact'));
      if (isSummary) state.summaryCalls += 1;
      else if (obj) state.forwarded.push(obj);
      if (options.summaryDelayMs && isSummary) await sleep(options.summaryDelayMs);
      if (options.delayMs) await sleep(options.delayMs);
      if (res.writableEnded || res.destroyed) {
        if (isSummary) state.summaryAborted += 1; else state.abortedUpstreams += 1;
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        choices: [{ message: { content: isSummary ? 'SUMMARY TEXT' : 'ok' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 500, completion_tokens: 5 }
      }));
    });
    req.on('close', () => {
      if (!res.writableEnded) {
        if (state.forwarded.length && !state.forwarded._summary) state.abortedUpstreams += 1;
      }
    });
  });
  return { server, state };
}

async function withProxy(overrides, fn, engineOpts) {
  const { server: engine, state } = makeEngine(engineOpts);
  const enginePort = await listen(engine);
  const config = makeConfig(Object.assign({
    listen: { port: 0 },
    upstream: { url: `http://127.0.0.1:${enginePort}` },
    compaction: { ctx: 20000, compactAt: 8000, hardAt: null, tail: 2000, reserve: 1000, minGainRatio: 0.2, imageTokens: 100 }
  }, overrides || {}));
  const app = createServer({ config, log: silent, calibrationFile: null });
  const port = await listen(app.server);
  try {
    return await fn({ port, state, app, config });
  } finally {
    await app.close();
    await close(engine);
  }
}

// One agent step: ask -> tool call -> tool result -> answer.
function agentTurn(i, toolResultSize) {
  return [
    { role: 'user', content: `Step ${i}: ` + pad(200) },
    {
      role: 'assistant',
      content: null,
      reasoning_content: `Thinking about step ${i}...`,
      tool_calls: [{ id: `t${i}`, type: 'function', function: { name: 'read_file', arguments: JSON.stringify({ path: `/src/f${i}.ts` }) } }]
    },
    { role: 'tool', tool_call_id: `t${i}`, content: `Obsah suboru ${i}:\n` + pad(toolResultSize || 900) },
    { role: 'assistant', content: `Hotovo ${i}: ` + pad(200) }
  ];
}

function agentSession(turns, toolResultSize) {
  const out = [{ role: 'system', content: 'You are an agent. Use the tools.' }];
  for (let i = 1; i <= turns; i++) out.push(...agentTurn(i, toolResultSize));
  out.push({ role: 'user', content: 'What is the next step?' });
  return out;
}

function post(port, body, signal) {
  return fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal
  }).then(async (r) => ({ status: r.status, json: await r.json().catch(() => null) }));
}

// Nothing the engine would reject may ever be forwarded.
function assertForwardedIsValid(state, label) {
  assert.ok(state.forwarded.length > 0, `${label}: nothing was forwarded`);
  for (const body of state.forwarded) {
    assert.deepStrictEqual(validityErrors(body.messages), [], `${label}: invalid history`);
    assert.ok(body.messages.length > 0, `${label}: empty history`);
    const first = body.messages.find((m) => m.role !== 'system');
    assert.ok(first && first.role !== 'tool', `${label}: history starts with an orphaned tool result`);
  }
}

test('a retry after an interrupted turn does not compact twice or duplicate messages', async () => {
  await withProxy({}, async ({ port, state, app }) => {
    // ~13k tokens: above compactAt (8000), below the hard limit (19000), so a
    // failed summary must never cost history.
    const messages = agentSession(12, 400);

    // turn 1: interrupted while the summary is being written
    const ac = new AbortController();
    const first = post(port, { model: 'm', max_tokens: 50, messages }, ac.signal).catch(() => 'aborted');
    await sleep(60);
    ac.abort();
    assert.strictEqual(await first, 'aborted');
    assert.strictEqual(app.counters.trims, 0, 'nothing was trimmed while the summary was in flight');

    // turn 1 again, exactly the same history (what an agent does after ESC)
    const retry = await post(port, { model: 'm', max_tokens: 50, messages });
    assert.strictEqual(retry.status, 200);

    assertForwardedIsValid(state, 'retry');
    const body = state.forwarded[state.forwarded.length - 1].messages;
    const summaries = body.filter((m) => String(m.content).includes('SUMMARY OF EARLIER TURNS'));
    assert.strictEqual(summaries.length, 1, 'exactly one summary block');
    assert.strictEqual(app.counters.compactions, 1, 'compacted exactly once');
    assert.strictEqual(app.counters.trims, 0, 'no history was dropped without a summary');
    assert.ok(body.length < messages.length, 'the history really was shortened');
  }, { delayMs: 120 });
});

test('a client that disconnects during the summary leaves the session usable', async () => {
  await withProxy({}, async ({ port, state, app }) => {
    const messages = agentSession(12, 900);
    const ac = new AbortController();
    const first = post(port, { model: 'm', max_tokens: 50, messages }, ac.signal).catch(() => 'aborted');
    await sleep(80);                 // the summary call is in flight
    ac.abort();
    assert.strictEqual(await first, 'aborted');
    await sleep(150);

    assert.ok(state.summaryCalls >= 1, 'the summary was attempted');
    assert.strictEqual(app.counters.errors, 0, 'no internal error');

    // the next turn must work and must not see a corrupted session
    const again = await post(port, { model: 'm', max_tokens: 50, messages: messages.concat([{ role: 'assistant', content: 'ok' }]) });
    assert.strictEqual(again.status, 200);
    assertForwardedIsValid(state, 'after aborted summary');
  }, { summaryDelayMs: 400 });
});

test('re-reading the same file over and over does not break the cut', async () => {
  await withProxy({}, async ({ port, state }) => {
    const messages = [{ role: 'system', content: 'You are an agent.' }];
    const sameFile = 'Obsah suboru:\n' + pad(1500);
    for (let i = 1; i <= 14; i++) {
      messages.push({ role: 'user', content: `Read the file (${i})` });
      messages.push({ role: 'assistant', content: null, tool_calls: [{ id: `r${i}`, type: 'function', function: { name: 'read_file', arguments: '{"path":"/same.txt"}' } }] });
      messages.push({ role: 'tool', tool_call_id: `r${i}`, content: sameFile });
      messages.push({ role: 'assistant', content: `Precitane ${i}` });
    }
    messages.push({ role: 'user', content: 'Summarize it.' });
    const res = await post(port, { model: 'm', max_tokens: 50, messages });
    assert.strictEqual(res.status, 200);
    assertForwardedIsValid(state, 're-reads');
    assert.ok(state.summaryCalls >= 1, 'compaction happened');
  });
});

test('two parallel requests of one session stay consistent', async () => {
  await withProxy({}, async ({ port, state, app }) => {
    const messages = agentSession(12, 900);
    const [a, b] = await Promise.all([
      post(port, { model: 'm', max_tokens: 50, messages }),
      post(port, { model: 'm', max_tokens: 50, messages: messages.concat([{ role: 'user', content: 'a druhy request' }]) })
    ]);
    assert.strictEqual(a.status, 200);
    assert.strictEqual(b.status, 200);
    assertForwardedIsValid(state, 'parallel');
    assert.ok(app.counters.errors === 0);
  }, { delayMs: 60 });
});

test('the engine never receives more than ctx - reserve, whatever the client sends', async () => {
  await withProxy({ summary: { enabled: false } }, async ({ port, state }) => {
    const messages = agentSession(40, 2500);   // far above the 20k window
    const res = await post(port, { model: 'm', max_tokens: 50, messages });
    assert.strictEqual(res.status, 200);
    assertForwardedIsValid(state, 'overflow');
    const biggest = Math.max(...state.forwarded.map((b) => Buffer.byteLength(JSON.stringify(b.messages))));
    assert.ok(biggest < 20000 * 4, `forwarded body is ${biggest} bytes`);
  });
});

test('one huge tool result is shortened instead of overflowing', async () => {
  await withProxy({}, async ({ port, state }) => {
    const messages = agentSession(6, 900);
    messages.splice(3, 0, { role: 'tool', tool_call_id: 't1', content: pad(40000) });
    const res = await post(port, { model: 'm', max_tokens: 50, messages });
    assert.strictEqual(res.status, 200);
    assertForwardedIsValid(state, 'huge tool result');
  });
});

test('a restarted proxy (empty session state) keeps working', async () => {
  await withProxy({}, async ({ port, state }) => {
    const messages = agentSession(12, 900);
    const first = await post(port, { model: 'm', max_tokens: 50, messages });
    assert.strictEqual(first.status, 200);
    assertForwardedIsValid(state, 'before restart');
  });

  // second run = a fresh process: no session state at all
  await withProxy({}, async ({ port, state }) => {
    const messages = agentSession(12, 900);
    const res = await post(port, { model: 'm', max_tokens: 50, messages });
    assert.strictEqual(res.status, 200);
    assertForwardedIsValid(state, 'after restart');
  });
});

test('an expired session is rebuilt from scratch', async () => {
  let clock = 1000;
  const store = new SessionStore({ ttlMinutes: 1, max: 10, now: () => clock });
  const { server: engine, state } = makeEngine({});
  const enginePort = await listen(engine);
  const config = makeConfig({
    listen: { port: 0 },
    upstream: { url: `http://127.0.0.1:${enginePort}` },
    compaction: { ctx: 20000, compactAt: 8000, tail: 2000, reserve: 1000 }
  });
  const app = createServer({ config, log: silent, calibrationFile: null, store });
  const port = await listen(app.server);
  try {
    const messages = agentSession(12, 900);
    assert.strictEqual((await post(port, { model: 'm', max_tokens: 50, messages })).status, 200);
    clock += 5 * 60000;                       // session expired
    const again = await post(port, { model: 'm', max_tokens: 50, messages: messages.concat([{ role: 'user', content: 'next' }]) });
    assert.strictEqual(again.status, 200);
    assertForwardedIsValid(state, 'expired session');
  } finally {
    await app.close();
    await close(engine);
  }
});

test('screenshots are sent once and then replaced, across many turns', async () => {
  await withProxy({}, async ({ port, state }) => {
    const png = { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } };
    const messages = [{ role: 'user', content: [{ type: 'text', text: 'screenshot' }, png] }];
    for (let i = 1; i <= 6; i++) {
      const res = await post(port, { model: 'm', max_tokens: 20, messages });
      assert.strictEqual(res.status, 200);
      messages.push({ role: 'assistant', content: `step ${i}` });
      messages.push({ role: 'user', content: [{ type: 'text', text: `screenshot ${i}` }, png] });
    }
    assertForwardedIsValid(state, 'screenshots');
    const last = state.forwarded[state.forwarded.length - 1].messages;
    const images = last.filter((m) => Array.isArray(m.content) && m.content.some((p) => p.type === 'image_url'));
    assert.ok(images.length <= 1, `only the newest screenshot is kept, got ${images.length}`);
  });
});

test('thinking blocks survive a compaction round trip', async () => {
  await withProxy({}, async ({ port, state }) => {
    const messages = agentSession(12, 900);
    const res = await post(port, { model: 'm', max_tokens: 50, messages });
    assert.strictEqual(res.status, 200);
    assertForwardedIsValid(state, 'thinking');
    const last = state.forwarded[state.forwarded.length - 1].messages;
    assert.ok(last.some((m) => typeof m.reasoning_content === 'string' && m.reasoning_content.length > 0),
      'the tail still carries reasoning_content');
  });
});

test('a client that rolls its history back is handled', async () => {
  await withProxy({}, async ({ port, state }) => {
    const messages = agentSession(12, 900);
    assert.strictEqual((await post(port, { model: 'm', max_tokens: 50, messages })).status, 200);
    // the agent drops the last exchange and asks something else
    const rolled = messages.slice(0, messages.length - 4).concat([{ role: 'user', content: 'a different direction' }]);
    const res = await post(port, { model: 'm', max_tokens: 50, messages: rolled });
    assert.strictEqual(res.status, 200);
    assertForwardedIsValid(state, 'rollback');
  });
});

test('a long agent run: many turns, no invalid history, bounded size', async () => {
  await withProxy({ compaction: { ctx: 30000, compactAt: 12000, tail: 3000, reserve: 1000 } }, async ({ port, state, app }) => {
    const messages = [{ role: 'system', content: 'You are an agent.' }];
    for (let i = 1; i <= 30; i++) {
      messages.push(...agentTurn(i, 700));
      messages.push({ role: 'user', content: `Continue with step ${i}` });
      const res = await post(port, { model: 'm', max_tokens: 20, messages });
      assert.strictEqual(res.status, 200, `turn ${i} failed`);
      messages.push({ role: 'assistant', content: `ok ${i}` });
    }
    assertForwardedIsValid(state, 'long run');
    assert.ok(app.counters.compactions >= 2, `compacted ${app.counters.compactions}x`);
    assert.ok(app.counters.errors === 0, 'no internal errors');
    for (const body of state.forwarded) {
      assert.ok(Buffer.byteLength(JSON.stringify(body.messages)) < 30000 * 4, 'every forwarded body stays bounded');
    }
  }, { delayMs: 5 });
});
