'use strict';
const test = require('node:test');
const assert = require('node:assert');

const { makeCompactor, ctx, user, assistant, pad, history, validityErrors } = require('./helpers');

const SMALL = {
  compaction: { ctx: 20000, compactAt: 8000, hardAt: null, tail: 2000, reserve: 1000, minGainRatio: 0.2, imageTokens: 100 },
  summary: { maxTokens: 500 }
};

test('below compactAt nothing happens', async () => {
  const { compactor } = makeCompactor(SMALL);
  const body = { model: 'm', messages: history(2, 200) };
  const res = await compactor.apply(body, ctx);
  assert.strictEqual(res.changed, false);
  assert.strictEqual(res.action, 'pass');
  assert.strictEqual(res.body.messages.length, 4);
});

test('above compactAt the older turns become one summary and the tail stays verbatim', async () => {
  const { compactor, calls } = makeCompactor(SMALL);
  const body = { model: 'm', messages: history(30, 500) };   // ~30k tokens
  const res = await compactor.apply(body, ctx);

  assert.strictEqual(res.action, 'compacted');
  assert.strictEqual(res.changed, true);
  assert.strictEqual(calls.summaries, 1);
  assert.ok(res.tokens > 8000);
  assert.ok(res.after < res.tokens);
  assert.ok(res.after <= 20000 - 1000, 'result fits ctx - reserve');

  const messages = res.body.messages;
  const summary = messages.find((m) => typeof m.content === 'string' && m.content.includes('SUMMARY OF EARLIER TURNS'));
  assert.ok(summary, 'summary message present');
  assert.strictEqual(summary.role, 'user');
  assert.ok(summary.content.includes('SUMMARY TEXT'));
  assert.ok(messages[messages.length - 1].content.startsWith('a29'), 'newest turn kept');
  assert.deepStrictEqual(validityErrors(messages), []);
});

test('leading system messages survive compaction', async () => {
  const { compactor } = makeCompactor(SMALL);
  const messages = [{ role: 'system', content: 'SYSTEM RULES' }].concat(history(30, 500));
  const res = await compactor.apply({ model: 'm', messages }, ctx);
  assert.strictEqual(res.body.messages[0].role, 'system');
  assert.strictEqual(res.body.messages[0].content, 'SYSTEM RULES');
});

test('a failed summary never loses history while below the hard limit', async () => {
  const { compactor } = makeCompactor(SMALL, async () => { throw new Error('engine down'); });
  const body = { model: 'm', messages: history(12, 500) };   // ~14k: above compactAt, below hardAt
  const res = await compactor.apply(body, ctx);
  assert.strictEqual(res.action, 'summary-failed');
  assert.strictEqual(res.changed, false);
  assert.strictEqual(res.body.messages.length, 24);
});

test('above the hard limit the history is trimmed even without a summary', async () => {
  const cfg = Object.assign({}, SMALL, { summary: { enabled: false, maxTokens: 500 } });
  const { compactor } = makeCompactor(cfg);
  const body = { model: 'm', messages: history(60, 500) };   // ~60k tokens, ctx is 20k
  const res = await compactor.apply(body, ctx);
  assert.strictEqual(res.action, 'trimmed');
  assert.ok(res.after <= 20000 - 1000);
  assert.ok(res.body.messages.length < 60);
});

test('a summary failure above the hard limit still fits the window', async () => {
  const { compactor } = makeCompactor(SMALL, async () => { throw new Error('engine down'); });
  const body = { model: 'm', messages: history(60, 500) };
  const res = await compactor.apply(body, ctx);
  assert.strictEqual(res.action, 'trimmed');
  assert.ok(res.after <= 19000);
});

test('tool calls and tool results are never orphaned', async () => {
  const { compactor } = makeCompactor(SMALL);
  const messages = [{ role: 'system', content: 'rules' }];
  for (let i = 0; i < 12; i++) {
    messages.push(user(`q${i} ` + pad(400)));
    messages.push({ role: 'assistant', content: null, tool_calls: [{ id: `c${i}`, type: 'function', function: { name: 'read', arguments: '{}' } }] });
    messages.push({ role: 'tool', tool_call_id: `c${i}`, content: pad(400) });
    messages.push(assistant(`a${i} ` + pad(400)));
  }
  const res = await compactor.apply({ model: 'm', messages }, ctx);
  assert.strictEqual(res.action, 'compacted');
  assert.deepStrictEqual(validityErrors(res.body.messages), []);
});

test('anthropic tool_use / tool_result blocks are never orphaned', async () => {
  const { compactor } = makeCompactor(SMALL);
  const messages = [];
  for (let i = 0; i < 12; i++) {
    messages.push({ role: 'user', content: [{ type: 'text', text: `q${i} ` + pad(400) }] });
    messages.push({ role: 'assistant', content: [{ type: 'tool_use', id: `t${i}`, name: 'read', input: {} }] });
    messages.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: `t${i}`, content: pad(400) }] });
  }
  const res = await compactor.apply({ model: 'm', messages }, ctx);
  assert.strictEqual(res.action, 'compacted');
  assert.deepStrictEqual(validityErrors(res.body.messages), []);
});

test('a second turn only appends the new messages', async () => {
  const { compactor, calls } = makeCompactor(SMALL);
  const first = history(30, 500);
  const r1 = await compactor.apply({ model: 'm', messages: first }, ctx);
  assert.strictEqual(r1.action, 'compacted');

  const second = first.concat([user('next question'), assistant('next answer')]);
  const r2 = await compactor.apply({ model: 'm', messages: second }, ctx);
  assert.strictEqual(calls.summaries, 1, 'no second summary for a small delta');
  assert.strictEqual(r2.body.messages[r2.body.messages.length - 1].content, 'next answer');
  assert.strictEqual(r2.body.messages[r2.body.messages.length - 2].content, 'next question');
});

test('compaction is not repeated when it would free almost nothing', async () => {
  const cfg = Object.assign({}, SMALL, {
    compaction: Object.assign({}, SMALL.compaction, { tail: 9000, minGainRatio: 0.5 })
  });
  const { compactor, calls } = makeCompactor(cfg);
  const res = await compactor.apply({ model: 'm', messages: history(12, 500) }, ctx);
  assert.strictEqual(res.action, 'no-gain');
  assert.strictEqual(calls.summaries, 0);
  assert.strictEqual(res.body.messages.length, 24);
});

test('cooldown holds the next compaction back', async () => {
  const cfg = Object.assign({}, SMALL, {
    compaction: Object.assign({}, SMALL.compaction, { compactAt: 5000, tail: 4000, cooldownTurns: 5 })
  });
  const { compactor, calls } = makeCompactor(cfg);
  const messages = history(12, 500);
  const r1 = await compactor.apply({ model: 'm', messages }, ctx);
  assert.strictEqual(r1.action, 'compacted');
  const r2 = await compactor.apply({ model: 'm', messages: messages.concat([user('more'), assistant('ok')]) }, ctx);
  assert.strictEqual(r2.action, 'cooldown');
  assert.strictEqual(calls.summaries, 1);
});

test('an engine that under-reports prompt tokens cannot disable compaction', async () => {
  // the fake engine always answers prompt_tokens: 500, far below the real size
  const { compactor, store } = makeCompactor(SMALL);
  const messages = history(8, 300);
  const r1 = await compactor.apply({ model: 'm', messages }, ctx);
  const conv = store.peek('m|' + require('../lib/messages').sessionKey({ messages }, {}));
  conv.realTokens = 500;                       // what a cache-excluding backend would report
  conv.realClientLen = conv.client.length;
  conv.pendingRef = r1.ref;

  let grew = messages.slice();
  for (let i = 0; i < 12; i++) {
    grew = grew.concat([user('another question ' + pad(300)), assistant('answer ' + pad(300))]);
    const res = await compactor.apply({ model: 'm', messages: grew }, ctx);
    if (res.action === 'compacted') return;    // the estimate took over in time
  }
  assert.fail('compaction never fired although the prompt kept growing');
});

test('the engine prompt size is used as the baseline of the next turn', async () => {
  const { compactor, store } = makeCompactor(SMALL);
  const messages = history(8, 300);             // ~7k estimated, below compactAt
  const r1 = await compactor.apply({ model: 'm', messages }, ctx);
  assert.strictEqual(r1.action, 'pass');

  // the engine reports a much bigger real prompt
  const conv = store.peek('m|' + require('../lib/messages').sessionKey({ messages }, {}));
  assert.ok(conv);
  conv.realTokens = 30000;
  conv.realClientLen = conv.client.length;
  conv.pendingRef = r1.ref;
  assert.strictEqual(conv.pendingRef, r1.ref);

  const r2 = await compactor.apply({ model: 'm', messages: messages.concat([user('x'), assistant('y')]) }, ctx);
  assert.ok(r2.tokens >= 30000, `expected the engine baseline, got ${r2.tokens}`);
  assert.strictEqual(r2.action, 'compacted');
});

test('max_tokens is clamped so prompt plus answer fits the window', async () => {
  const { compactor } = makeCompactor(SMALL);
  const res = await compactor.apply({ model: 'm', max_tokens: 99999, messages: history(30, 500) }, ctx);
  assert.ok(res.body.max_tokens <= 20000 - 1000 - res.after);
  assert.ok(res.body.max_tokens >= 1);
});

test('clampMaxTokens=false leaves max_tokens alone', async () => {
  const cfg = Object.assign({}, SMALL, { compaction: Object.assign({}, SMALL.compaction, { clampMaxTokens: false }) });
  const { compactor } = makeCompactor(cfg);
  const res = await compactor.apply({ model: 'm', max_tokens: 99999, messages: history(30, 500) }, ctx);
  assert.strictEqual(res.body.max_tokens, 99999);
});

test('a dry run changes nothing', async () => {
  const cfg = Object.assign({}, SMALL, { compaction: Object.assign({}, SMALL.compaction, { dryRun: true }) });
  const { compactor, calls, store } = makeCompactor(cfg);
  const body = { model: 'm', messages: history(30, 500) };
  const res = await compactor.apply(body, ctx);
  assert.strictEqual(res.action, 'dry-run');
  assert.strictEqual(res.changed, false);
  assert.strictEqual(res.body, body);
  assert.strictEqual(calls.summaries, 0);
  assert.strictEqual(store.size(), 1);
  const conv = [...store.map.values()][0];
  assert.strictEqual(conv.sent.length, 0, 'no state was written');
});

test('images of earlier turns are sent to the engine only once', async () => {
  const { compactor } = makeCompactor(SMALL);
  const img = { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } };
  const messages = [user('look'), { role: 'user', content: [{ type: 'text', text: 'here' }, img] }];
  const r1 = await compactor.apply({ model: 'm', messages }, ctx);
  assert.strictEqual(r1.body.messages[1].content.some((p) => p.type === 'image_url'), true);

  const r2 = await compactor.apply({ model: 'm', messages: messages.concat([assistant('ok')]) }, ctx);
  const second = r2.body.messages[1];
  assert.strictEqual(Array.isArray(second.content) && second.content.some((p) => p.type === 'image_url'), false);
  assert.ok(JSON.stringify(second.content).includes('[image already read]'));
});

test('a huge single message is truncated instead of overflowing', async () => {
  const cfg = Object.assign({}, SMALL, { summary: { enabled: false, maxTokens: 500 } });
  const { compactor } = makeCompactor(cfg);
  const res = await compactor.apply({ model: 'm', messages: [user(pad(200000))] }, ctx);
  assert.strictEqual(res.action, 'trimmed');
  assert.ok(res.after <= 19000);
});

test('compaction disabled forwards everything', async () => {
  const cfg = Object.assign({}, SMALL, { compaction: Object.assign({}, SMALL.compaction, { enabled: false }) });
  const { compactor } = makeCompactor(cfg);
  const body = { model: 'm', messages: history(60, 500) };
  const res = await compactor.apply(body, ctx);
  assert.strictEqual(res.action, 'disabled');
  assert.strictEqual(res.body, body);
});

test('the summary request itself always fits the window', async () => {
  const { compactor, calls } = makeCompactor(SMALL);
  await compactor.apply({ model: 'm', messages: history(60, 500) }, ctx);
  const probe = calls.lastProbe;
  assert.ok(probe.length > 0);
  const size = probe.reduce((sum, m) => sum + Buffer.byteLength(JSON.stringify(m), 'utf8'), 0);
  assert.ok(size < 19000, `summary probe is ${size} bytes`);
  assert.deepStrictEqual(validityErrors(probe), []);
});

test('a profile overrides the thresholds of one model only', async () => {
  const cfg = Object.assign({}, SMALL, {
    profiles: [{ name: 'tiny', match: '^tiny$', ctx: 12000, compactAt: 4000, tail: 1500, reserve: 500, hardAt: 9000 }]
  });
  const { compactor } = makeCompactor(cfg);
  const messages = history(8, 300);   // ~7k: above the profile's 4000, below the global 8000
  const tiny = await compactor.apply({ model: 'tiny', messages }, ctx);
  assert.strictEqual(tiny.action, 'compacted');
  assert.ok(tiny.after <= 11500);

  const other = await compactor.apply({ model: 'big', messages }, ctx);
  assert.strictEqual(other.action, 'pass', 'the profile does not leak into other models');
});

test('images can be kept in the summary request', async () => {
  const img = { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } };
  const cfg = Object.assign({}, SMALL, { summary: { maxTokens: 500, stripImages: false } });
  const { compactor, calls } = makeCompactor(cfg);
  const messages = [user('a ' + 'x'.repeat(3000))].concat(history(12, 500));
  messages[2] = { role: 'user', content: [{ type: 'text', text: 'look' }, img] };
  await compactor.apply({ model: 'm', messages }, ctx);
  assert.ok(JSON.stringify(calls.lastProbe).includes('image_url'));
});

test('the summary probe drops images by default', async () => {
  const img = { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } };
  const { compactor, calls } = makeCompactor(SMALL);
  const messages = [user('a ' + 'x'.repeat(3000))].concat(history(12, 500));
  messages[2] = { role: 'user', content: [{ type: 'text', text: 'look' }, img] };
  await compactor.apply({ model: 'm', messages }, ctx);
  assert.ok(!JSON.stringify(calls.lastProbe).includes('image_url'));
});

test('an edited history resets the session instead of mixing two conversations', async () => {
  const { compactor, store } = makeCompactor(SMALL);
  const messages = history(30, 500);
  await compactor.apply({ model: 'm', messages }, ctx);
  const edited = messages.slice();
  edited[1] = assistant('the client rewrote an early answer');
  const res = await compactor.apply({ model: 'm', messages: edited }, ctx);

  const conv = [...store.map.values()][0];
  assert.deepStrictEqual(conv.client, edited, 'session state follows the new history');
  const kept = res.body.messages.filter((m) => !String(m.content).includes('SUMMARY OF EARLIER TURNS'));
  for (const m of kept) {
    assert.ok(edited.some((e) => JSON.stringify(e) === JSON.stringify(m)), 'every kept message comes from the new history');
  }
  assert.ok(!JSON.stringify(res.body.messages).includes('a0 xxx'), 'nothing from the abandoned branch survives');
});

test('non-ASCII content survives a compaction round trip', async () => {
  // Diacritics, CJK and emoji are counted as UTF-8 bytes and must come back
  // byte-for-byte identical in the verbatim tail.
  const { compactor } = makeCompactor(SMALL);
  const messages = [{ role: 'system', content: 'Si agent.' }];
  for (let i = 1; i <= 12; i++) {
    messages.push(user(`Otázka ${i}: ľščťžýáíé ` + pad(400, '日本語テキスト')));
    messages.push(assistant(`Odpoveď ${i}: 👍 ` + pad(400, 'slovenský text s diakritikou ')));
  }
  messages.push(user('Posledná otázka: čo ďalej? 🤔'));
  const res = await compactor.apply({ model: 'm', messages }, ctx);
  assert.strictEqual(res.action, 'compacted');
  const last = res.body.messages[res.body.messages.length - 1];
  assert.strictEqual(last.content, 'Posledná otázka: čo ďalej? 🤔');
  const kept = res.body.messages.filter((m) => String(m.content).includes('Odpoveď 12'));
  assert.strictEqual(kept.length, 1, 'the newest turn is kept verbatim');
  assert.ok(kept[0].content.includes('👍'));
});

test('a changed first user message starts a new session', async () => {
  const { compactor, store } = makeCompactor(SMALL);
  await compactor.apply({ model: 'm', messages: history(2, 100) }, ctx);
  assert.strictEqual(store.size(), 1);
  await compactor.apply({ model: 'm', messages: [user('a brand new conversation')] }, ctx);
  assert.strictEqual(store.size(), 2);
});
