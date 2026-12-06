'use strict';
// Configuration: defaults <- config.json (JSONC) <- env <- --set <- CLI flags.
// Everything that decides WHEN and HOW the context is compacted lives here, so
// the thresholds can be tuned without touching code.

const fs = require('fs');
const path = require('path');

const DEFAULTS = {
  listen: { host: '127.0.0.1', port: 8081 },
  upstream: {
    url: 'http://127.0.0.1:8080',
    path: '/v1/chat/completions',
    authorization: 'Bearer local',
    timeoutMs: 0,          // 0 = no timeout for forwarded requests
    maxBodyMb: 512
  },
  compaction: {
    enabled: true,
    dryRun: false,          // log the decision, forward the original body unchanged
    ctx: 'auto',            // real context window of the engine; 'auto' = ask the engine, fallback below
    fallbackCtx: 262144,    // used when detection fails
    detectTimeoutMs: 2000,
    compactAt: 160000,      // soft trigger: summarize older turns above this
    hardAt: null,           // forced trigger (no summary needed); null = ctx - reserve
    tail: 48000,            // tokens of recent history kept verbatim
    reserve: 16384,         // room kept for the answer
    minGainRatio: 0.2,      // skip a compaction that would free less than this share
    imageTokens: 8192,      // flat cost of one image part
    imagePlaceholder: '[image already read]',
    clampMaxTokens: true,   // shrink max_tokens so prompt + answer fits the window
    keepLeadingSystem: true,
    cooldownTurns: 0        // minimum turns between two compactions of one session
  },
  summary: {
    enabled: true,
    model: null,            // null = reuse the request's model
    maxTokens: 4096,
    temperature: 0.2,
    reasoningEffort: 'low', // null = do not send the field at all
    timeoutMs: 180000,
    retries: 1,
    stripImages: true,
    prompt:
      'You compact an agent session so work can continue after the older turns are deleted. ' +
      'This summary is the only memory of those turns. Keep paths, ids, commands, errors and ' +
      'decisions verbatim. Drop filler. Write in the language of the conversation. ' +
      'Sections: STATE / FACTS / PATHS AND IDS / TASKS.\n\nSummary:'
  },
  calibration: {
    enabled: true,
    initial: 0.42,          // tokens per byte, before any real measurement
    min: 0.15,
    max: 1.0,
    ema: 0.2,               // weight of a new sample in the running average
    minBytes: 20000,        // smaller requests are dominated by fixed overhead
    file: 'data/token-calib.json'
  },
  sessions: { ttlMinutes: 180, max: 200 },
  log: { level: 'info', timestamps: true },
  watchConfig: true,
  injectStreamUsage: true,
  profiles: []
};

// ---------------------------------------------------------------------------
// JSONC: tolerate // and /* */ comments and trailing commas in config.json.
// ---------------------------------------------------------------------------
function stripJsonComments(text) {
  let out = '';
  let inString = false;
  let escaped = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const next = text[i + 1];
    if (inString) {
      out += ch;
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') { inString = true; out += ch; continue; }
    if (ch === '/' && next === '/') {
      while (i < text.length && text[i] !== '\n') i++;
      out += '\n';
      continue;
    }
    if (ch === '/' && next === '*') {
      const end = text.indexOf('*/', i + 2);
      if (end === -1) throw new Error('unterminated /* */ comment');
      out += ' '.repeat(end - i + 2);
      i = end + 1;
      continue;
    }
    out += ch;
  }
  // trailing commas (outside strings)
  let cleaned = '';
  inString = false;
  escaped = false;
  for (let i = 0; i < out.length; i++) {
    const ch = out[i];
    if (inString) {
      cleaned += ch;
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') { inString = true; cleaned += ch; continue; }
    if (ch === ',') {
      let j = i + 1;
      while (j < out.length && /\s/.test(out[j])) j++;
      if (out[j] === '}' || out[j] === ']') continue; // drop the comma
    }
    cleaned += ch;
  }
  return cleaned;
}

function parseJsonc(text, label) {
  try {
    return JSON.parse(stripJsonComments(text));
  } catch (e) {
    throw new Error(`${label}: invalid JSON (${e.message})`);
  }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
function isPlainObject(v) {
  return !!v && typeof v === 'object' && !Array.isArray(v);
}

function deepMerge(base, patch) {
  const out = Array.isArray(base) ? base.slice() : Object.assign({}, base);
  for (const [k, v] of Object.entries(patch || {})) {
    if (v === undefined) continue;
    out[k] = isPlainObject(v) && isPlainObject(out[k]) ? deepMerge(out[k], v) : v;
  }
  return out;
}

function setPath(obj, dotted, value) {
  const keys = String(dotted).split('.').filter(Boolean);
  if (!keys.length) throw new Error('empty --set key');
  let cur = obj;
  for (let i = 0; i < keys.length - 1; i++) {
    const k = keys[i];
    // keep arrays and objects as they are; only replace scalars / missing keys
    if (cur[k] === undefined || cur[k] === null || typeof cur[k] !== 'object') cur[k] = {};
    cur = cur[k];
  }
  cur[keys[keys.length - 1]] = value;
}

function parseScalar(raw) {
  const s = String(raw).trim();
  if (s === 'null') return null;
  if (s === 'true') return true;
  if (s === 'false') return false;
  if (s !== '' && !Number.isNaN(Number(s))) return Number(s);
  if ((s.startsWith('{') && s.endsWith('}')) || (s.startsWith('[') && s.endsWith(']'))) {
    try { return JSON.parse(s); } catch { /* fall through to string */ }
  }
  return s;
}

function parseProfileSpec(spec) {
  // name=regex[=port]  (regex may contain '='; the port is the last field)
  const first = spec.indexOf('=');
  if (first < 1) throw new Error(`--profile "${spec}": expected name=regex[=port]`);
  const name = spec.slice(0, first);
  const rest = spec.slice(first + 1);
  const last = rest.lastIndexOf('=');
  let match = rest;
  let port = null;
  if (last > 0) {
    const tail = rest.slice(last + 1);
    if (/^\d+$/.test(tail)) { port = Number(tail); match = rest.slice(0, last); }
  }
  if (!match) throw new Error(`--profile "${spec}": empty regex`);
  return { name, match, port };
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
const NUMERIC_FLAGS = {
  '--port': 'listen.port',
  '--ctx': 'compaction.ctx',
  '--compact-at': 'compaction.compactAt',
  '--hard-at': 'compaction.hardAt',
  '--tail': 'compaction.tail',
  '--reserve': 'compaction.reserve',
  '--summary-max': 'summary.maxTokens',
  '--max-body-mb': 'upstream.maxBodyMb'
};
const STRING_FLAGS = {
  '--config': 'config',
  '--host': 'listen.host',
  '--upstream': 'upstream.url',
  '--log-level': 'log.level'
};
const TOGGLE_FLAGS = {
  '--no-compact': ['compaction.enabled', false],
  '--dry-run': ['compaction.dryRun', true],
  '--no-summary': ['summary.enabled', false],
  '--no-calibrate': ['calibration.enabled', false],
  '--no-clamp': ['compaction.clampMaxTokens', false],
  '--no-watch-config': ['watchConfig', false],
  '--no-inject-usage': ['injectStreamUsage', false]
};
const ACTIONS = new Set(['--help', '-h', '--version', '-v', '--check-config', '--print-config']);

function parseArgs(argv) {
  const out = { config: null, sets: [], profiles: [], actions: [], unknown: [] };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--') && arg !== '-h' && arg !== '-v') { out.unknown.push(arg); continue; }
    const eq = arg.indexOf('=');
    const flag = eq === -1 ? arg : arg.slice(0, eq);
    const inlineValue = eq === -1 ? null : arg.slice(eq + 1);
    const take = () => {
      if (inlineValue !== null) return inlineValue;
      const next = argv[i + 1];
      if (next === undefined || (next.startsWith('--') && next.length > 2)) return null;
      i++;
      return next;
    };
    if (ACTIONS.has(flag)) { out.actions.push(flag); continue; }
    if (flag === '--set') {
      const v = take();
      if (v === null || !v.includes('=')) throw new Error('--set expects key=value');
      out.sets.push(v);
      continue;
    }
    if (flag === '--profile') {
      const v = take();
      if (v === null) throw new Error('--profile expects name=regex[=port]');
      out.profiles.push(parseProfileSpec(v));
      continue;
    }
    if (NUMERIC_FLAGS[flag]) {
      const v = take();
      if (v === null || v === '' || !Number.isFinite(Number(v))) throw new Error(`${flag} expects a number`);
      out[NUMERIC_FLAGS[flag]] = Number(v);
      continue;
    }
    if (STRING_FLAGS[flag]) { out[STRING_FLAGS[flag]] = take(); continue; }
    if (TOGGLE_FLAGS[flag]) { out.toggles = out.toggles || []; out.toggles.push(TOGGLE_FLAGS[flag]); continue; }
    out.unknown.push(arg);
  }
  return out;
}

const USAGE = `context-compactor — keeps a long agent session inside the engine's real context window

Usage: node compact-proxy.js [options]

Config
  --config <file>            config file (default: ./config.json next to the script)
  --set <key.path=value>     override any config value, repeatable
                             (values are parsed as JSON: numbers, true/false, null, arrays)
  --check-config             validate the config and exit (0 = ok, 1 = invalid)
  --print-config             print the effective config as JSON and exit
  --no-watch-config          do not reload config.json when it changes on disk

Network
  --host <addr>              listen address                    (default 127.0.0.1)
  --port <n>                 listen port                       (default 8081)
  --upstream <url>           engine base URL                   (default http://127.0.0.1:8080)
  --max-body-mb <n>          reject larger request bodies      (default 512)
  --profile name=regex[=port]  route a model id to another backend port, repeatable

Thresholds (all of them also live in config.json)
  --ctx <n>                  real context window of the engine  (default: auto-detect,
                             fallback 262144) — passing it switches detection off
  --compact-at <n>           summarize older turns above this  (default 160000)
  --hard-at <n>              force-trim above this, no summary (default ctx - reserve)
  --tail <n>                 tokens of recent history kept verbatim (default 48000)
  --reserve <n>              room kept for the answer          (default 16384)
  --summary-max <n>          max tokens of one summary         (default 4096)

Switches
  --no-compact               pass every request through untouched
  --dry-run                  log what would be compacted, change nothing
  --no-summary               trim old turns without summarizing them
  --no-calibrate             do not learn tokens/byte from real usage
  --no-clamp                 do not shrink max_tokens to fit the window
  --no-inject-usage          do not add stream_options.include_usage
  --log-level <lvl>          silent|error|warn|info|debug        (default info)
  --help, --version

Environment
  COMPACT_PROXY_CONFIG, COMPACT_PROXY_HOST, COMPACT_PROXY_PORT, COMPACT_PROXY_UPSTREAM,
  COMPACT_PROXY_LOG_LEVEL, COMPACT_PROXY_SET ("a.b=1;c.d=2")

Endpoints
  GET /health   GET /stats   GET /config
`;

const FALLBACK_CTX = 262144;

// ctx may be a number or 'auto' (ask the engine). Everything downstream wants a
// number, so it is resolved here.
function resolveCtx(cfg) {
  const c = (cfg && cfg.compaction) || {};
  if (typeof c.ctx === 'number' && Number.isFinite(c.ctx)) return c.ctx;
  return typeof c.fallbackCtx === 'number' && Number.isFinite(c.fallbackCtx) ? c.fallbackCtx : FALLBACK_CTX;
}

// ---------------------------------------------------------------------------
// validation
// ---------------------------------------------------------------------------
function validate(cfg) {
  const errors = [];
  const warnings = [];
  const int = (path, v, min, max) => {
    if (typeof v !== 'number' || !Number.isFinite(v)) { errors.push(`${path} must be a number`); return false; }
    if (min !== undefined && v < min) { errors.push(`${path} must be >= ${min} (got ${v})`); return false; }
    if (max !== undefined && v > max) { errors.push(`${path} must be <= ${max} (got ${v})`); return false; }
    return true;
  };
  const oneOf = (path, v, list) => {
    if (!list.includes(v)) errors.push(`${path} must be one of ${list.join('|')} (got ${JSON.stringify(v)})`);
  };

  if (!isPlainObject(cfg.listen)) errors.push('listen must be an object');
  else {
    if (typeof cfg.listen.host !== 'string' || !cfg.listen.host) errors.push('listen.host must be a non-empty string');
    int('listen.port', cfg.listen.port, 0, 65535);
  }
  if (!isPlainObject(cfg.upstream)) errors.push('upstream must be an object');
  else {
    try { new URL(cfg.upstream.url); } catch { errors.push(`upstream.url is not a valid URL: ${cfg.upstream.url}`); }
    if (typeof cfg.upstream.path !== 'string' || !cfg.upstream.path.startsWith('/')) {
      errors.push('upstream.path must start with "/"');
    }
    int('upstream.timeoutMs', cfg.upstream.timeoutMs, 0);
    int('upstream.maxBodyMb', cfg.upstream.maxBodyMb, 1);
  }

  const c = cfg.compaction || {};
  const ctxOk = c.ctx === 'auto' ? true : int('compaction.ctx', c.ctx, 1024);
  const ctxNum = resolveCtx(cfg);
  int('compaction.fallbackCtx', c.fallbackCtx, 1024);
  int('compaction.detectTimeoutMs', c.detectTimeoutMs, 100);
  int('compaction.reserve', c.reserve, 0);
  int('compaction.tail', c.tail, 0);
  int('compaction.compactAt', c.compactAt, 1);
  int('compaction.imageTokens', c.imageTokens, 0);
  int('compaction.cooldownTurns', c.cooldownTurns, 0);
  if (typeof c.minGainRatio !== 'number' || c.minGainRatio < 0 || c.minGainRatio >= 1) {
    errors.push('compaction.minGainRatio must be a number in [0, 1)');
  }
  for (const k of ['enabled', 'dryRun', 'clampMaxTokens', 'keepLeadingSystem']) {
    if (typeof c[k] !== 'boolean') errors.push(`compaction.${k} must be true or false`);
  }
  if (c.hardAt !== null && c.hardAt !== undefined) int('compaction.hardAt', c.hardAt, 1);

  if (ctxOk && typeof c.reserve === 'number' && typeof c.tail === 'number' && typeof c.compactAt === 'number') {
    const hardLimit = ctxNum - c.reserve;
    if (hardLimit <= 0) errors.push('compaction.ctx must be larger than compaction.reserve');
    else {
      if (c.compactAt > hardLimit) {
        warnings.push(`compaction.compactAt (${c.compactAt}) is above ctx - reserve (${hardLimit}); the prompt can overflow before compaction fires`);
      }      if (c.tail >= hardLimit) {
        errors.push(`compaction.tail (${c.tail}) must be smaller than ctx - reserve (${hardLimit})`);
      }
      if (c.tail > c.compactAt) {
        warnings.push(`compaction.tail (${c.tail}) is larger than compaction.compactAt (${c.compactAt}); compaction can never free anything`);
      }
      if (typeof c.hardAt === 'number' && c.hardAt < c.compactAt) {
        warnings.push(`compaction.hardAt (${c.hardAt}) is below compaction.compactAt (${c.compactAt}); forced trimming will fire first`);
      }
    }
  }

  const s = cfg.summary || {};
  for (const k of ['enabled', 'stripImages']) if (typeof s[k] !== 'boolean') errors.push(`summary.${k} must be true or false`);
  int('summary.maxTokens', s.maxTokens, 16);
  int('summary.timeoutMs', s.timeoutMs, 1000);
  int('summary.retries', s.retries, 0, 5);
  if (typeof s.temperature !== 'number') errors.push('summary.temperature must be a number');
  if (typeof s.prompt !== 'string' || !s.prompt.trim()) errors.push('summary.prompt must be a non-empty string');
  if (s.model !== null && typeof s.model !== 'string') errors.push('summary.model must be a string or null');

  const cal = cfg.calibration || {};
  if (typeof cal.enabled !== 'boolean') errors.push('calibration.enabled must be true or false');
  int('calibration.min', cal.min, 0.01);
  int('calibration.max', cal.max, 0.01);
  int('calibration.initial', cal.initial, 0.01);
  int('calibration.minBytes', cal.minBytes, 0);
  if (typeof cal.ema !== 'number' || cal.ema <= 0 || cal.ema > 1) errors.push('calibration.ema must be in (0, 1]');
  if (cal.min >= cal.max) errors.push('calibration.min must be smaller than calibration.max');

  int('sessions.ttlMinutes', (cfg.sessions || {}).ttlMinutes, 1);
  int('sessions.max', (cfg.sessions || {}).max, 1);
  oneOf('log.level', (cfg.log || {}).level, ['silent', 'error', 'warn', 'info', 'debug']);
  if (typeof cfg.watchConfig !== 'boolean') errors.push('watchConfig must be true or false');
  if (typeof cfg.injectStreamUsage !== 'boolean') errors.push('injectStreamUsage must be true or false');

  if (!Array.isArray(cfg.profiles)) errors.push('profiles must be an array');
  else {
    const names = new Set();
    cfg.profiles.forEach((p, i) => {
      const at = `profiles[${i}]`;
      if (!isPlainObject(p)) { errors.push(`${at} must be an object`); return; }
      if (typeof p.name !== 'string' || !p.name) errors.push(`${at}.name is required`);
      else if (names.has(p.name)) errors.push(`${at}.name "${p.name}" is duplicated`);
      else names.add(p.name);
      if (typeof p.match !== 'string' || !p.match) errors.push(`${at}.match (regex) is required`);
      else {
        try { new RegExp(p.match, 'i'); } catch (e) { errors.push(`${at}.match is not a valid regex: ${e.message}`); }
      }
      if (p.port !== null && p.port !== undefined) int(`${at}.port`, p.port, 1, 65535);
      for (const key of ['ctx', 'compactAt', 'hardAt', 'tail', 'reserve', 'imageTokens', 'cooldownTurns']) {
        if (p[key] !== undefined && p[key] !== null) int(`${at}.${key}`, p[key], key === 'reserve' || key === 'tail' || key === 'imageTokens' || key === 'cooldownTurns' ? 0 : 1);
      }
      if (p.summaryMax !== undefined && p.summaryMax !== null) int(`${at}.summaryMax`, p.summaryMax, 16);
      if (p.minGainRatio !== undefined && (typeof p.minGainRatio !== 'number' || p.minGainRatio < 0 || p.minGainRatio >= 1)) {
        errors.push(`${at}.minGainRatio must be a number in [0, 1)`);
      }
      if (p.model !== undefined && p.model !== null && typeof p.model !== 'string') {
        errors.push(`${at}.model must be a string or null`);
      }
    });
  }

  return { errors, warnings };
}

// ---------------------------------------------------------------------------
// effective per-profile settings
// ---------------------------------------------------------------------------
const PROFILE_KEYS = {
  ctx: 'ctx', compactAt: 'compactAt', hardAt: 'hardAt', tail: 'tail', reserve: 'reserve',
  imageTokens: 'imageTokens', cooldownTurns: 'cooldownTurns', minGainRatio: 'minGainRatio',
  summaryMax: 'summaryMax'
};

function compileProfiles(cfg) {
  return (cfg.profiles || []).map((p) => ({
    name: p.name,
    match: new RegExp(p.match, 'i'),
    port: p.port === undefined ? null : p.port,
    model: p.model || null,
    overrides: p
  }));
}

// Returns the settings that apply to one request. A profile may override any
// threshold; everything else comes from compaction/summary.
function settingsFor(cfg, model) {
  const c = cfg.compaction;
  const base = {
    name: String(model || 'default'),
    port: null,
    model: cfg.summary.model || null,
    ctx: resolveCtx(cfg),
    compactAt: c.compactAt,
    tail: c.tail,
    reserve: c.reserve,
    imageTokens: c.imageTokens,
    cooldownTurns: c.cooldownTurns,
    minGainRatio: c.minGainRatio,
    summaryMax: cfg.summary.maxTokens,
    hardAt: c.hardAt === undefined ? null : c.hardAt,
    hardLimit: resolveCtx(cfg) - c.reserve
  };
  const id = String(model || '');
  for (const p of compileProfiles(cfg)) {
    if (!p.match.test(id)) continue;
    const o = p.overrides;
    for (const [from, to] of Object.entries(PROFILE_KEYS)) {
      if (o[from] !== undefined && o[from] !== null) base[to] = o[from];
    }
    base.name = p.name;
    base.port = p.port;
    if (p.model) base.model = p.model;
    break;
  }
  // hardAt: forced trimming. Default = the point where the prompt would overflow
  // the window (ctx - reserve); never above it, whatever the config says.
  base.hardLimit = base.ctx - base.reserve;
  const configured = base.hardAt === undefined ? null : base.hardAt;
  base.hardAt = configured === null ? base.hardLimit : Math.min(configured, base.hardLimit);
  return base;
}

// ---------------------------------------------------------------------------
// loading
// ---------------------------------------------------------------------------
function buildConfig(opts) {
  const options = opts || {};
  const env = options.env || process.env;
  const argv = options.argv || [];
  const cli = parseArgs(argv);

  const file = cli.config || env.COMPACT_PROXY_CONFIG || path.join(__dirname, '..', 'config.json');
  let fileConfig = {};
  let fileExists = false;
  if (fs.existsSync(file)) {
    fileExists = true;
    fileConfig = parseJsonc(fs.readFileSync(file, 'utf8'), file);
    if (!isPlainObject(fileConfig)) throw new Error(`${file}: top level must be an object`);
  }

  let cfg = deepMerge(DEFAULTS, fileConfig);

  // environment (lowest priority of the overrides)
  if (env.COMPACT_PROXY_HOST) cfg.listen.host = env.COMPACT_PROXY_HOST;
  if (env.COMPACT_PROXY_PORT && Number.isFinite(Number(env.COMPACT_PROXY_PORT))) cfg.listen.port = Number(env.COMPACT_PROXY_PORT);
  if (env.COMPACT_PROXY_UPSTREAM) cfg.upstream.url = env.COMPACT_PROXY_UPSTREAM;
  if (env.COMPACT_PROXY_LOG_LEVEL) cfg.log.level = env.COMPACT_PROXY_LOG_LEVEL;
  const envSets = [];
  if (env.COMPACT_PROXY_SET) {
    for (const pair of env.COMPACT_PROXY_SET.split(';')) {
      if (pair.trim()) envSets.push(pair.trim());
    }
  }
  for (const pair of envSets) {
    const eq = pair.indexOf('=');
    if (eq < 1) throw new Error(`COMPACT_PROXY_SET "${pair}": expected key=value`);
    setPath(cfg, pair.slice(0, eq).trim(), parseScalar(pair.slice(eq + 1)));
  }

  // --set (CLI wins over COMPACT_PROXY_SET)
  for (const pair of cli.sets) {
    const eq = pair.indexOf('=');
    if (eq < 1) throw new Error(`--set "${pair}": expected key=value`);
    setPath(cfg, pair.slice(0, eq).trim(), parseScalar(pair.slice(eq + 1)));
  }

  // explicit flags (highest priority)
  if (cli['listen.port'] !== undefined && Number.isFinite(cli['listen.port'])) cfg.listen.port = cli['listen.port'];
  if (cli['listen.host']) cfg.listen.host = cli['listen.host'];
  if (cli['upstream.url']) cfg.upstream.url = cli['upstream.url'];
  if (cli['log.level']) cfg.log.level = cli['log.level'];
  for (const key of ['compaction.ctx', 'compaction.compactAt', 'compaction.hardAt', 'compaction.tail',
    'compaction.reserve', 'summary.maxTokens', 'upstream.maxBodyMb']) {
    if (cli[key] !== undefined) {
      if (!Number.isFinite(cli[key])) throw new Error(`${key} must be a number`);
      setPath(cfg, key, cli[key]);
    }
  }
  if (cli.toggles) for (const [key, value] of cli.toggles) setPath(cfg, key, value);

  // CLI profiles are appended to the ones from the file
  if (cli.profiles.length) cfg.profiles = (cfg.profiles || []).concat(cli.profiles);

  const { errors, warnings } = validate(cfg);
  return { config: cfg, file, fileExists, errors, warnings, actions: cli.actions, unknown: cli.unknown };
}

module.exports = {
  DEFAULTS, FALLBACK_CTX, USAGE, parseArgs, parseJsonc, stripJsonComments, deepMerge, setPath, parseScalar,
  parseProfileSpec, validate, compileProfiles, settingsFor, resolveCtx, buildConfig
};
