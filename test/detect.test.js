'use strict';
const test = require('node:test');
const assert = require('node:assert');
const http = require('http');

const { detectContextWindow } = require('../lib/detect');
const { silent } = require('./helpers');

function serve(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    server.listen(0, '127.0.0.1', () => resolve(server));
  });
}

function urlOf(server) {
  return new URL(`http://127.0.0.1:${server.address().port}`);
}

test('llama.cpp /props is used', async () => {
  const server = await serve((req, res) => {
    if (req.url === '/props') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify({ default_generation_settings: { n_ctx: 131072 } }));
    }
    res.writeHead(404);
    res.end();
  });
  try {
    const found = await detectContextWindow(urlOf(server), { log: silent });
    assert.deepStrictEqual(found, { ctx: 131072, source: '/props' });
  } finally { server.close(); }
});

test('/v1/models is the fallback', async () => {
  const server = await serve((req, res) => {
    if (req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify({ data: [{ id: 'm', max_model_len: 32768 }] }));
    }
    res.writeHead(404);
    res.end();
  });
  try {
    const found = await detectContextWindow(urlOf(server), { log: silent });
    assert.deepStrictEqual(found, { ctx: 32768, source: '/v1/models' });
  } finally { server.close(); }
});

test('an implausible window is ignored', async () => {
  const server = await serve((req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ default_generation_settings: { n_ctx: 512 } }));
  });
  try {
    assert.strictEqual(await detectContextWindow(urlOf(server), { log: silent }), null);
  } finally { server.close(); }
});

test('garbage, 404 and a dead engine give null instead of throwing', async () => {
  const server = await serve((req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end('not json at all');
  });
  try {
    assert.strictEqual(await detectContextWindow(urlOf(server), { log: silent }), null);
  } finally { server.close(); }

  const dead = await serve(() => {});
  const deadUrl = urlOf(dead);
  await new Promise((r) => dead.close(r));
  assert.strictEqual(await detectContextWindow(deadUrl, { log: silent, timeoutMs: 500 }), null);
});

test('a hanging engine is cut off by the timeout', async () => {
  const server = await serve(() => { /* never answers */ });
  const started = Date.now();
  try {
    assert.strictEqual(await detectContextWindow(urlOf(server), { log: silent, timeoutMs: 300 }), null);
    assert.ok(Date.now() - started < 3000);
  } finally { server.close(); }
});
