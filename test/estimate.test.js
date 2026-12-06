'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');

const { createEstimator } = require('../lib/estimate');
const {
  messageText, isToolResultCarrier, hasToolCalls, safeCut, trimFront,
  dropTrailingUnanswered, stripOldImages, truncateMessage, samePrefix, sessionKey
} = require('../lib/messages');
const { silent } = require('./helpers');

const cal = { enabled: true, initial: 1, min: 0.1, max: 2, ema: 0.5, minBytes: 0, file: 'x' };

test('token estimate: bytes times bpt, plus a flat cost per image', () => {
  const est = createEstimator(cal, { file: null, log: silent });
  const messages = [{ role: 'user', content: 'abcd' }];
  const tokens = est.tokens(messages, null, 100);
  // 2048 overhead + 4 bytes text + 8 per message = 2060 bytes, bpt 1
  assert.strictEqual(tokens, 2060);
  const withImage = est.tokens([{ role: 'user', content: [{ type: 'text', text: 'abcd' }, { type: 'image_url', image_url: { url: 'data:...' } }] }], null, 100);
  assert.strictEqual(withImage, 2048 + 5 + 8 + 100);
});

test('a single message does not carry the fixed overhead', () => {
  const est = createEstimator(cal, { file: null, log: silent });
  const one = est.tokensOfMessage({ role: 'user', content: 'abcd' }, 100);
  assert.strictEqual(one, 4 + 8);
});

test('text is measured in UTF-8 bytes, not characters', () => {
  const est = createEstimator(cal, { file: null, log: silent });
  // 5 ASCII characters = 5 bytes
  assert.strictEqual(est.tokensOfMessage({ role: 'user', content: 'abcde' }, 0), 5 + 8);
  // 5 Slovak characters with diacritics = 10 bytes
  assert.strictEqual(est.tokensOfMessage({ role: 'user', content: 'ľščťž' }, 0), 10 + 8);
  // 3 CJK characters = 9 bytes
  assert.strictEqual(est.tokensOfMessage({ role: 'user', content: '日本語' }, 0), 9 + 8);
  // an emoji is 4 bytes
  assert.strictEqual(est.tokensOfMessage({ role: 'user', content: '👍' }, 0), 4 + 8);
});

test('tools are counted', () => {
  const est = createEstimator(cal, { file: null, log: silent });
  const tools = [{ type: 'function', function: { name: 'a', description: 'b', parameters: {} } }];
  const without = est.tokens([], null, 0);
  const withTools = est.tokens([], tools, 0);
  assert.ok(withTools > without);
  assert.strictEqual(withTools - without, Buffer.byteLength(JSON.stringify(tools)) + 16);
});

test('calibration moves bpt towards the measured ratio and clamps it', () => {
  const est = createEstimator(cal, { file: null, log: silent });
  assert.strictEqual(est.calibrate(1000, 0, 500), true);
  assert.strictEqual(est.bpt, 0.5);            // first sample: ratio = 500 / 1000
  assert.strictEqual(est.samples, 1);
  est.calibrate(1000, 0, 100);
  assert.strictEqual(est.bpt, 0.3);            // (0.5 + 0.1) / 2
  for (let i = 0; i < 40; i++) est.calibrate(1000, 0, 100000);
  assert.ok(est.bpt <= cal.max && est.bpt > cal.max * 0.99, `clamped at max, got ${est.bpt}`);
});

test('calibration is skipped for images and tiny prompts', () => {
  const est = createEstimator(Object.assign({}, cal, { minBytes: 20000 }), { file: null, log: silent });
  assert.strictEqual(est.calibrate(100000, 1, 50000), false);
  assert.strictEqual(est.calibrate(1000, 0, 500), false);
  assert.strictEqual(est.bpt, 1);
});

test('calibration survives a restart through the file', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cc-'));
  const file = path.join(dir, 'nested', 'calib.json');
  const a = createEstimator(cal, { file, log: silent });
  a.calibrate(10000, 0, 5000);
  const b = createEstimator(cal, { file, log: silent });
  assert.strictEqual(b.bpt, a.bpt);
  assert.strictEqual(b.samples, 1);
  fs.rmSync(dir, { recursive: true, force: true });
});

test('messageText understands both API shapes', () => {
  assert.deepStrictEqual(messageText({ role: 'user', content: 'hi' }), { text: 'hi', images: 0 });
  const openai = messageText({
    role: 'assistant',
    content: null,
    tool_calls: [{ id: '1', function: { name: 'read', arguments: '{"p":1}' } }]
  });
  assert.ok(openai.text.includes('read'));
  assert.ok(openai.text.includes('{"p":1}'));

  const anthropic = messageText({
    role: 'user',
    content: [
      { type: 'text', text: 'look' },
      { type: 'image', source: { type: 'base64', data: 'AAAA' } },
      { type: 'tool_result', tool_use_id: 't1', content: 'done' }
    ]
  });
  assert.strictEqual(anthropic.images, 1);
  assert.ok(anthropic.text.includes('look'));
  assert.ok(anthropic.text.includes('done'));
});

test('tool pairs are recognised in both shapes', () => {
  assert.ok(isToolResultCarrier({ role: 'tool', tool_call_id: '1', content: 'x' }));
  assert.ok(isToolResultCarrier({ role: 'user', content: [{ type: 'tool_result', tool_use_id: '1' }] }));
  assert.ok(!isToolResultCarrier({ role: 'user', content: 'x' }));
  assert.ok(hasToolCalls({ role: 'assistant', tool_calls: [{ id: '1' }] }));
  assert.ok(hasToolCalls({ role: 'assistant', content: [{ type: 'tool_use', id: '1' }] }));
  assert.ok(!hasToolCalls({ role: 'assistant', content: 'x' }));
});

test('safeCut never leaves an orphaned tool result at the front', () => {
  const messages = [
    { role: 'user', content: 'a' },
    { role: 'assistant', tool_calls: [{ id: '1' }] },
    { role: 'tool', tool_call_id: '1', content: 'r' },
    { role: 'tool', tool_call_id: '1', content: 'r2' },
    { role: 'user', content: 'b' }
  ];
  assert.strictEqual(safeCut(messages, 2), 4);
  assert.strictEqual(safeCut(messages, 0), 0);
  assert.strictEqual(safeCut(messages, 5), 5);
  assert.deepStrictEqual(trimFront(messages, 2).map((m) => m.role), ['user']);
});

test('a trailing tool call without results is dropped', () => {
  const messages = [
    { role: 'user', content: 'a' },
    { role: 'assistant', tool_calls: [{ id: '1' }] }
  ];
  assert.strictEqual(dropTrailingUnanswered(messages).length, 1);
  const complete = messages.concat([{ role: 'tool', tool_call_id: '1', content: 'r' }]);
  assert.strictEqual(dropTrailingUnanswered(complete).length, 3);
});

test('old images are replaced by a marker, new ones are kept', () => {
  const img = { type: 'image_url', image_url: { url: 'data:image/png;base64,AAA' } };
  const messages = [
    { role: 'user', content: [{ type: 'text', text: 'old' }, img] },
    { role: 'user', content: [{ type: 'text', text: 'new' }, img] }
  ];
  const out = stripOldImages(messages, 1, '[gone]');
  assert.strictEqual(messageText(out[0]).images, 0);
  assert.ok(messageText(out[0]).text.includes('[gone]'));
  assert.strictEqual(messageText(out[1]).images, 1);
  assert.strictEqual(messageText(messages[0]).images, 1, 'input is not mutated');
});

test('truncateMessage keeps both ends', () => {
  const m = { role: 'user', content: 'A'.repeat(100) + 'B'.repeat(100) };
  const out = truncateMessage(m, 50);
  assert.ok(out.content.length < m.content.length);
  assert.ok(out.content.startsWith('AAAA'));
  assert.ok(out.content.endsWith('BBBB'));
  assert.ok(out.content.includes('truncated'));
  assert.strictEqual(truncateMessage({ role: 'user', content: 'short' }, 50).content, 'short');
});

test('samePrefix detects an edited or shortened history', () => {
  const a = [{ role: 'user', content: 'x' }];
  assert.ok(samePrefix(a, a.concat([{ role: 'assistant', content: 'y' }])));
  assert.ok(!samePrefix(a.concat([{ role: 'assistant', content: 'y' }]), a));
  assert.ok(!samePrefix(a, [{ role: 'user', content: 'changed' }]));
});

test('sessionKey prefers explicit ids, then the first user message', () => {
  assert.strictEqual(sessionKey({ conversation_id: 'abc' }, {}), 'abc');
  assert.strictEqual(sessionKey({}, { 'x-conversation-id': 'xyz' }), 'xyz');
  const k1 = sessionKey({ messages: [{ role: 'user', content: 'hello' }] }, {});
  const k2 = sessionKey({ messages: [{ role: 'user', content: 'hello' }, { role: 'assistant', content: 'x' }] }, {});
  const k3 = sessionKey({ messages: [{ role: 'user', content: 'other' }] }, {});
  assert.strictEqual(k1, k2);
  assert.notStrictEqual(k1, k3);
  assert.strictEqual(sessionKey({ messages: [] }, {}), 'default');
});
