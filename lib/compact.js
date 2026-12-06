'use strict';
// The compaction policy.
//
// Two thresholds, both configurable:
//   compactAt  soft  — summarize the older turns, keep the recent tail verbatim
//   hardAt     hard  — the prompt would overflow the window: trim even without
//                      a summary, so the engine is never asked for more than it has
//
// Guarantees, in this order:
//   1. A request is never broken: any failure falls back to the untouched body.
//   2. History is never dropped silently: without a summary, trimming only
//      happens when the hard threshold demands it.
//   3. A cut never orphans a tool call or a tool result (see messages.js).
//   4. What is sent never exceeds ctx - reserve.

const crypto = require('crypto');
const { settingsFor } = require('./config');
const {
  safeCut, trimFront, dropTrailingUnanswered,
  stripOldImages, stripAllImages, truncateMessage, samePrefix, sessionKey
} = require('./messages');

const SUMMARY_HEADER =
  'SUMMARY OF EARLIER TURNS (older messages were compacted; this is the only memory of them):\n\n';

// How far below the byte estimate the engine's own number may be before it is
// treated as unreliable. 0.35 leaves room for an uncalibrated bpt that is up
// to ~3x too high, while still catching "prompt_tokens excludes the cache".
const ENGINE_TRUST_FLOOR = 0.35;

function hashTools(tools) {
  if (!tools || !tools.length) return '';
  return crypto.createHash('sha1').update(JSON.stringify(tools)).digest('hex');
}

// Leading system messages are instructions, not history: they are never
// summarized away. `external` is an Anthropic-style top level `system` field,
// which stays where it is and is only counted.
function splitSystem(body, keepLeading) {
  const messages = Array.isArray(body.messages) ? body.messages : [];
  const sys = [];
  let i = 0;
  if (keepLeading) {
    while (i < messages.length && messages[i] && messages[i].role === 'system') {
      sys.push(messages[i]);
      i++;
    }
  }
  const external = body.system === undefined || body.system === null
    ? []
    : [{ role: 'system', content: body.system }];
  return { sys, rest: messages.slice(i), external };
}

function createCompactor(deps) {
  const estimator = deps.estimator;
  const summarizer = deps.summarizer;
  const store = deps.store;
  const log = deps.log;
  const getConfig = deps.getConfig || (() => deps.config);

  // Fit the turns-to-summarize into the window of the summary call itself.
  function fitForSummary(old, maxTokens, cfg, settings) {
    const source = cfg.summary.stripImages ? stripAllImages(old, cfg.compaction.imagePlaceholder) : old;
    let probe = dropTrailingUnanswered(source);
    let guard = 0;
    while (probe.length > 1 && estimator.tokens(probe, null, settings.imageTokens) > maxTokens && guard++ < 100000) {
      probe = dropTrailingUnanswered(trimFront(probe, 1));
    }
    if (probe.length && estimator.tokens(probe, null, settings.imageTokens) > maxTokens) {
      // a single message is bigger than the window: cut it in the middle
      const chars = Math.max(200, Math.floor(maxTokens / Math.max(0.05, estimator.bpt)));
      probe = [truncateMessage(probe[0], chars)].filter(Boolean);
    }
    return probe;
  }

// Last resort: shorten the biggest message, then drop from the front.
  function forceFit(messages, tools, external, settings) {
    let out = messages.slice();
    const total = () => estimator.tokens(external.concat(out), tools, settings.imageTokens);
    if (!out.length) return out;

    // Shrink one message until the whole request fits (the marker text that
    // truncateMessage adds is not free, hence the loop).
    const shrink = (index, budgetTokens) => {
      let chars = Math.max(200, Math.floor(budgetTokens / Math.max(0.05, estimator.bpt)));
      for (let i = 0; i < 24 && total() > settings.hardLimit; i++) {
        const truncated = truncateMessage(out[index], chars);
        if (!truncated) break;
        out[index] = truncated;
        chars = Math.max(200, Math.floor(chars * 0.8));
      }
    };

    if (total() > settings.hardLimit) {
      let bigIdx = 0;
      let bigTokens = -1;
      out.forEach((m, i) => {
        const t = estimator.tokensOfMessage(m, settings.imageTokens);
        if (t > bigTokens) { bigTokens = t; bigIdx = i; }
      });
      shrink(bigIdx, Math.max(0, settings.hardLimit - (total() - bigTokens)));
    }
    let guard = 0;
    while (out.length > 1 && total() > settings.hardLimit && guard++ < 100000) {
      out = trimFront(out, 1);
    }
    if (out.length === 1 && total() > settings.hardLimit) {
      const overhead = estimator.tokens(external, tools, settings.imageTokens);
      shrink(0, Math.max(0, settings.hardLimit - overhead));
    }
    return out;
  }

  async function work(body, ctx, cfg, conv, persist) {
    const settings = settingsFor(cfg, body.model);
    const tools = body.tools || null;
    const imageTokens = settings.imageTokens;
    const { external } = splitSystem(body, cfg.compaction.keepLeadingSystem);
    const count = (list) => estimator.tokens(external.concat(list), tools, imageTokens);

    // --- incremental state -------------------------------------------------
    if (!samePrefix(conv.client, body.messages)) store.reset(conv);
    const delta = body.messages.slice(conv.client.length);
    if (persist) {
      conv.client = body.messages.slice();
      conv.turns += 1;
    }
    const oldLen = conv.sent.length;
    let sent = stripOldImages(conv.sent.concat(delta), oldLen, cfg.compaction.imagePlaceholder);

    // --- how big is this prompt? ------------------------------------------
    const toolsKey = hashTools(tools);
    const toolsChanged = toolsKey !== (conv.toolsKey || '');
    const estimateAll = count(sent);
    let tokens;
    let basis;
    const engineFresh = conv.realTokens > 0 && !toolsChanged &&
      conv.realClientLen === conv.client.length - delta.length;
    if (engineFresh) {
      // The engine told us the real size of the previous prompt: trust it and
      // only estimate what was added since.
      const deltaTokens = delta.reduce((sum, m) => sum + estimator.tokensOfMessage(m, imageTokens), 0);
      const fromEngine = conv.realTokens + deltaTokens;
      // ...but never blindly: some backends report only the uncached part of
      // the prompt, and a number far below the estimate would disable
      // compaction forever and overflow the window.
      if (fromEngine < estimateAll * ENGINE_TRUST_FLOOR) {
        if (!conv.warnedEngine) {
          conv.warnedEngine = true;
          log.warn(`${settings.name}: engine reported ${conv.realTokens} tok for a prompt estimated at ` +
            `${estimateAll}; using the estimate (set calibration or compaction.ctx if the estimate is wrong)`);
        }
        tokens = estimateAll;
        basis = 'estimate';
      } else {
        tokens = fromEngine;
        basis = 'engine';
      }
    } else {
      tokens = estimateAll;
      basis = 'estimate';
    }
    if (persist) conv.toolsKey = toolsKey;

    const mustTrim = tokens > settings.hardAt;
    const wantCompact = tokens > settings.compactAt;

    const finish = (messages, action, extra) => {
      conv.lastDecision = { tokens, basis, action, at: Date.now() };
      if (persist) {
        conv.sent = messages;
        conv.pendingRef = messages;
      }
      return Object.assign({ messages, settings, tokens, changed: false, action }, extra || {});
    };

    if (!wantCompact && !mustTrim) return finish(sent, 'pass');

    // --- where would the cut be? ------------------------------------------
    let sysCount = 0;
    if (cfg.compaction.keepLeadingSystem) {
      while (sysCount < sent.length && sent[sysCount] && sent[sysCount].role === 'system') sysCount++;
    }
    const sys = sent.slice(0, sysCount);
    const rest = sent.slice(sysCount);

    let acc = 0;
    let cut = rest.length;
    for (let i = rest.length - 1; i >= 0; i--) {
      acc += estimator.tokensOfMessage(rest[i], imageTokens);
      cut = i;
      if (acc >= settings.tail) break;
    }
    cut = safeCut(rest, cut);
    const old = rest.slice(0, cut);
    let tail = rest.slice(cut);

    const describe = (action, extra) =>
      `${settings.name}: ${action} (${basis} ${tokens} tok, compactAt ${settings.compactAt}, ` +
      `hardAt ${settings.hardAt})${extra ? ' ' + extra : ''}`;

    if (cfg.compaction.dryRun) {
      log.info(describe('dry-run', `would summarize ${old.length} msgs, keep ${tail.length} verbatim`));
      return Object.assign({ messages: null, settings, tokens, changed: false, action: 'dry-run' });
    }

    const cooldown = settings.cooldownTurns || 0;
    if (!mustTrim && cooldown > 0 && conv.lastCompactionTurn >= 0 &&
        conv.turns - conv.lastCompactionTurn < cooldown) {
      log.debug(describe('skipped', `cooldown ${cooldown} turns`));
      return finish(sent, 'cooldown');
    }

    // Nothing to gain: the tail already covers almost everything.
    const projected = count(sys.concat(tail)) + settings.summaryMax;
    if (!mustTrim && old.length && (tokens - projected) / tokens < settings.minGainRatio) {
      log.debug(describe('skipped', `gain ${Math.round((1 - projected / tokens) * 100)}% < ${Math.round(settings.minGainRatio * 100)}%`));
      return finish(sent, 'no-gain');
    }

    // --- summarize ---------------------------------------------------------
    let summaryMsg = null;
    if (old.length && cfg.summary.enabled && summarizer) {
      const probe = fitForSummary(old, Math.max(1024, settings.hardLimit - settings.summaryMax), cfg, settings);
      try {
        const result = await summarizer(probe, {
          url: ctx.upstreamUrl,
          port: settings.port || ctx.upstreamPort,
          path: cfg.upstream.path,
          authorization: cfg.upstream.authorization,
          model: settings.model || body.model,
          maxTokens: settings.summaryMax,
          temperature: cfg.summary.temperature,
          reasoningEffort: cfg.summary.reasoningEffort,
          prompt: cfg.summary.prompt,
          timeoutMs: cfg.summary.timeoutMs,
          retries: cfg.summary.retries,
          signal: ctx.signal
        });
        if (result.text) {
          summaryMsg = { role: 'user', content: SUMMARY_HEADER + result.text };
          if (result.finishReason === 'length') {
            log.warn(`${settings.name}: summary hit max_tokens (${settings.summaryMax}) and is cut short`);
          }
        } else {
          log.warn(`${settings.name}: summary came back empty, history kept`);
        }
      } catch (e) {
        log.warn(`${settings.name}: summary failed (${e.message})`);
      }
    }

    if (!summaryMsg && !mustTrim) {
      // No summary and no emergency: lose nothing, try again next turn.
      return finish(sent, 'summary-failed');
    }

    // --- build what goes to the engine ------------------------------------
    const build = (t, sum) => sys.concat(sum ? [sum] : [], t);
    let final = build(tail, summaryMsg);
    let guard = 0;
    while (count(final) > settings.hardLimit && tail.length > 1 && guard++ < 100000) {
      tail = trimFront(tail, 1);
      final = build(tail, summaryMsg);
    }
    if (summaryMsg && count(final) > settings.hardLimit) {
      summaryMsg = null;
      final = build(tail, null);
    }
    if (count(final) > settings.hardLimit) {
      const fitted = forceFit(final, tools, external, settings);
      final = sys.concat(fitted.slice(sys.length));
    }

    const after = count(final);
    if (persist) {
      conv.compactions += 1;
      conv.lastCompactionTurn = conv.turns;
      conv.realTokens = 0;                 // re-measured by the next reply
      conv.realClientLen = conv.client.length;
    }
    conv.lastDecision = { tokens: after, basis: 'estimate', action: summaryMsg ? 'compacted' : 'trimmed', at: Date.now() };
    if (persist) {
      conv.sent = final;
      conv.pendingRef = final;
    }
    log.info(describe(summaryMsg ? 'compacted' : 'trimmed',
      `~${tokens} -> ~${after} tok, summarized ${old.length} msgs, kept ${tail.length} verbatim`));
    return { messages: final, settings, tokens, after, changed: true, action: summaryMsg ? 'compacted' : 'trimmed' };
  }

  // body: parsed request. ctx: { headers, upstreamUrl, upstreamPort, signal }
  // Returns { body, changed, action, settings, tokens, after, key, ref }.
  // `body` is always safe to forward.
  async function apply(body, ctx) {
    const cfg = getConfig();
    if (!cfg.compaction.enabled || !Array.isArray(body.messages) || body.messages.length === 0) {
      return { body, changed: false, action: 'disabled' };
    }
    const settings = settingsFor(cfg, body.model);
    const key = settings.name + '|' + sessionKey(body, ctx.headers);
    const conv = store.get(key);
    // A dry run must not change any state: work on a copy.
    const target = cfg.compaction.dryRun
      ? Object.assign({}, conv, { client: conv.client.slice(), sent: conv.sent.slice() })
      : conv;

    let result;
    try {
      result = await store.lock(conv, () => work(body, ctx, cfg, target, !cfg.compaction.dryRun));
    } catch (e) {
      log.warn(`compaction skipped (${e.message})`);
      return { body, changed: false, action: 'error', key };
    }

    if (!result.messages) return { body, changed: false, action: result.action, settings, tokens: result.tokens, key };

    const out = Object.assign({}, body, { messages: result.messages });
    if (result.changed) delete out.conversation_id;   // the engine's own cache key no longer matches

    if (cfg.compaction.clampMaxTokens) {
      const prompt = result.after === undefined ? result.tokens : result.after;
      const room = settings.hardLimit - prompt;
      for (const field of ['max_tokens', 'max_completion_tokens']) {
        if (typeof out[field] === 'number' && out[field] > room) {
          out[field] = Math.max(1, Math.floor(room));
          log.debug(`${settings.name}: ${field} clamped to ${out[field]}`);
        }
      }
    }
    return {
      body: out,
      changed: result.changed,
      action: result.action,
      settings,
      tokens: result.tokens,
      after: result.after,
      key,
      ref: result.messages
    };
  }

  return { apply };
}

module.exports = { createCompactor, splitSystem, SUMMARY_HEADER, ENGINE_TRUST_FLOOR };
