'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');

const {
  DEFAULTS, parseJsonc, stripJsonComments, parseArgs, parseProfileSpec,
  validate, settingsFor, buildConfig, deepMerge, resolveCtx, FALLBACK_CTX
} = require('../lib/config');

test('defaults are valid', () => {
  const { errors, warnings } = validate(DEFAULTS);
  assert.deepStrictEqual(errors, []);
  assert.deepStrictEqual(warnings, []);
});

test('config.json in the repo is valid', () => {
  const file = path.join(__dirname, '..', 'config.json');
  const cfg = parseJsonc(fs.readFileSync(file, 'utf8'), file);
  const merged = deepMerge(DEFAULTS, cfg);
  const { errors } = validate(merged);
  assert.deepStrictEqual(errors, []);
});

test('comments and trailing commas are stripped, strings are kept intact', () => {
  const text = `{
    // a comment
    "url": "http://127.0.0.1:8080", /* inline */
    "a": [1, 2, 3,],
    "b": "keep // this and /* this */",
  }`;
  const parsed = parseJsonc(text, 'test');
  assert.strictEqual(parsed.url, 'http://127.0.0.1:8080');
  assert.deepStrictEqual(parsed.a, [1, 2, 3]);
  assert.strictEqual(parsed.b, 'keep // this and /* this */');
});

test('unterminated comment is an error, not a silent misparse', () => {
  assert.throws(() => stripJsonComments('{ "a": 1 } /* never closed'), /unterminated/);
});

test('--set parses JSON scalars and dotted paths', () => {
  const built = buildConfig({
    argv: ['--set', 'compaction.compactAt=1234', '--set', 'summary.enabled=false',
      '--set', 'compaction.hardAt=null', '--set', 'log.level=debug'],
    baseDir: path.join(__dirname, '..'),
    env: {}
  });
  assert.strictEqual(built.config.compaction.compactAt, 1234);
  assert.strictEqual(built.config.summary.enabled, false);
  assert.strictEqual(built.config.compaction.hardAt, null);
  assert.strictEqual(built.config.log.level, 'debug');
  assert.deepStrictEqual(built.errors, []);
});

test('--set reaches into arrays without destroying them', () => {
  const built = buildConfig({
    argv: ['--set', 'profiles.0.name=a', '--set', 'profiles.0.match=^abc$',
      '--set', 'profiles.1.name=b', '--set', 'profiles.1.match=^def$', '--set', 'profiles.1.compactAt=1234'],
    baseDir: path.join(__dirname, '..'),
    env: {}
  });
  assert.ok(Array.isArray(built.config.profiles), 'profiles is still an array');
  assert.strictEqual(built.config.profiles.length, 2);
  assert.strictEqual(built.config.profiles[0].match, '^abc$');
  assert.strictEqual(built.config.profiles[1].compactAt, 1234);
  assert.deepStrictEqual(built.errors, []);
});

test('numeric flags win over the file and env', () => {
  const built = buildConfig({
    argv: ['--port', '9999', '--ctx', '100000', '--tail', '1000', '--compact-at', '50000',
      '--hard-at', '90000', '--reserve', '500', '--summary-max', '512'],
    baseDir: path.join(__dirname, '..'),
    env: { COMPACT_PROXY_PORT: '7777' }
  });
  assert.strictEqual(built.config.listen.port, 9999);
  assert.strictEqual(built.config.compaction.ctx, 100000);
  assert.strictEqual(built.config.compaction.tail, 1000);
  assert.strictEqual(built.config.compaction.compactAt, 50000);
  assert.strictEqual(built.config.compaction.hardAt, 90000);
  assert.strictEqual(built.config.compaction.reserve, 500);
  assert.strictEqual(built.config.summary.maxTokens, 512);
});

test('toggle flags switch features off', () => {
  const built = buildConfig({
    argv: ['--no-compact', '--no-summary', '--no-calibrate', '--no-clamp', '--dry-run', '--no-watch-config'],
    baseDir: path.join(__dirname, '..'),
    env: {}
  });
  assert.strictEqual(built.config.compaction.enabled, false);
  assert.strictEqual(built.config.summary.enabled, false);
  assert.strictEqual(built.config.calibration.enabled, false);
  assert.strictEqual(built.config.compaction.clampMaxTokens, false);
  assert.strictEqual(built.config.compaction.dryRun, true);
  assert.strictEqual(built.config.watchConfig, false);
});

test('a missing number is rejected instead of becoming 0', () => {
  assert.throws(() => parseArgs(['--ctx']), /expects a number/);
  assert.throws(() => parseArgs(['--ctx', 'abc']), /expects a number/);
});

test('profile spec keeps = inside the regex', () => {
  const p = parseProfileSpec('qwen=^a=b$=8080');
  assert.strictEqual(p.name, 'qwen');
  assert.strictEqual(p.match, '^a=b$');
  assert.strictEqual(p.port, 8080);
  const q = parseProfileSpec('plain=^x$');
  assert.strictEqual(q.port, null);
  assert.throws(() => parseProfileSpec('broken'), /expected name=regex/);
});

test('validation catches impossible thresholds', () => {
  const bad = deepMerge(DEFAULTS, {
    compaction: { ctx: 100000, tail: 90000, compactAt: 200000, reserve: 16384 }
  });
  const { errors, warnings } = validate(bad);
  assert.ok(errors.some((e) => /tail/.test(e)), 'tail above ctx - reserve is an error');
  assert.ok(warnings.some((w) => /compactAt/.test(w)), 'compactAt above ctx - reserve is a warning');
});

test('validation catches a broken regex and a bad port', () => {
  const bad = deepMerge(DEFAULTS, { profiles: [{ name: 'x', match: '([', port: 99999 }] });
  const { errors } = validate(bad);
  assert.ok(errors.some((e) => /not a valid regex/.test(e)));
  assert.ok(errors.some((e) => /port/.test(e)));
});

test('hardAt defaults to ctx - reserve and never exceeds it', () => {
  const s = settingsFor(DEFAULTS, 'anything');
  assert.strictEqual(s.hardLimit, resolveCtx(DEFAULTS) - DEFAULTS.compaction.reserve);
  assert.strictEqual(s.hardAt, s.hardLimit);

  const over = settingsFor(deepMerge(DEFAULTS, { compaction: { hardAt: 999999 } }), 'x');
  assert.strictEqual(over.hardAt, over.hardLimit);
});

test('compaction.hardAt from the config is honoured (not silently ignored)', () => {
  const cfg = deepMerge(DEFAULTS, { compaction: { ctx: 100000, reserve: 10000, hardAt: 70000 } });
  const s = settingsFor(cfg, 'any');
  assert.strictEqual(s.hardAt, 70000);
  assert.strictEqual(s.hardLimit, 90000);

  const profile = deepMerge(cfg, { profiles: [{ name: 'p', match: '^m$', hardAt: 50000 }] });
  assert.strictEqual(settingsFor(profile, 'm').hardAt, 50000);
  assert.strictEqual(settingsFor(profile, 'other').hardAt, 70000);
});

test('ctx "auto" falls back to fallbackCtx until the engine answers', () => {
  assert.strictEqual(DEFAULTS.compaction.ctx, 'auto');
  assert.strictEqual(resolveCtx(DEFAULTS), DEFAULTS.compaction.fallbackCtx);
  assert.strictEqual(resolveCtx({ compaction: { ctx: 32768 } }), 32768);
  assert.strictEqual(resolveCtx({ compaction: { ctx: 'nonsense' } }), FALLBACK_CTX);
  assert.deepStrictEqual(validate(DEFAULTS).errors, []);
  assert.ok(validate(deepMerge(DEFAULTS, { compaction: { ctx: 'nonsense' } })).errors.some((e) => /compaction\.ctx/.test(e)));
});

test('a profile overrides thresholds and the port', () => {
  const cfg = deepMerge(DEFAULTS, {
    profiles: [{ name: 'small', match: '^tiny$', port: 8090, ctx: 32768, compactAt: 20000, tail: 4000, reserve: 2048 }]
  });
  const s = settingsFor(cfg, 'tiny');
  assert.strictEqual(s.name, 'small');
  assert.strictEqual(s.port, 8090);
  assert.strictEqual(s.ctx, 32768);
  assert.strictEqual(s.compactAt, 20000);
  assert.strictEqual(s.hardLimit, 32768 - 2048);
  const other = settingsFor(cfg, 'big');
  assert.strictEqual(other.ctx, resolveCtx(cfg));
  assert.strictEqual(other.port, null);
});

test('env overrides are applied', () => {
  const built = buildConfig({
    argv: [],
    baseDir: path.join(__dirname, '..'),
    env: { COMPACT_PROXY_PORT: '1234', COMPACT_PROXY_HOST: '0.0.0.0', COMPACT_PROXY_UPSTREAM: 'http://127.0.0.1:9090' }
  });
  assert.strictEqual(built.config.listen.port, 1234);
  assert.strictEqual(built.config.listen.host, '0.0.0.0');
  assert.strictEqual(built.config.upstream.url, 'http://127.0.0.1:9090');
});

test('a config file is read and merged over the defaults', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cc-'));
  const file = path.join(dir, 'config.json');
  fs.writeFileSync(file, '{ "compaction": { "compactAt": 111 }, "listen": { "port": 4242 } }');
  const built = buildConfig({ argv: ['--config', file], env: {} });
  assert.strictEqual(built.config.compaction.compactAt, 111);
  assert.strictEqual(built.config.listen.port, 4242);
  assert.strictEqual(built.config.compaction.tail, DEFAULTS.compaction.tail);
  fs.rmSync(dir, { recursive: true, force: true });
});

test('invalid JSON in the file is reported with the file name', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cc-'));
  const file = path.join(dir, 'config.json');
  fs.writeFileSync(file, '{ "a": }');
  assert.throws(() => buildConfig({ argv: ['--config', file], env: {} }), /invalid JSON/);
  fs.rmSync(dir, { recursive: true, force: true });
});
