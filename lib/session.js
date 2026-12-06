'use strict';
// Session state.
//
// The proxy keeps, per conversation, what it last saw from the client and what
// it actually sent to the engine. That is what makes compaction incremental:
// only the new messages are appended, and the engine's reported prompt size is
// remembered as the baseline for the next turn.
//
// Two guards keep it from turning into a leak or a race:
//   * sessions expire after `ttlMinutes` and there are at most `max` of them
//   * requests of one session are serialized, so two parallel calls can never
//     compact the same history twice

class SessionStore {
  constructor(opts) {
    const options = opts || {};
    this.ttlMs = (options.ttlMinutes || 180) * 60000;
    this.max = options.max || 200;
    this.now = options.now || (() => Date.now());
    this.map = new Map();
  }

  get(key) {
    let conv = this.map.get(key);
    if (!conv) {
      conv = {
        client: [],        // last history received from the client
        sent: [],          // last history sent to the engine (after compaction)
        compactions: 0,
        turns: 0,
        lastCompactionTurn: -1,
        realTokens: 0,     // prompt_tokens reported by the engine for `sent`
        realClientLen: 0,  // client history length that realTokens refers to
        touched: this.now(),
        chain: Promise.resolve()
      };
      this.map.set(key, conv);
    } else {
      conv.touched = this.now();
      // Map keeps insertion order: re-insert to make it a real LRU.
      this.map.delete(key);
      this.map.set(key, conv);
    }
    this.evict();
    return conv;
  }

  // Read-only lookup (used when a reply comes back for a session).
  peek(key) {
    const conv = this.map.get(key);
    if (conv && this.now() - conv.touched > this.ttlMs) {
      this.map.delete(key);
      return undefined;
    }
    return conv;
  }

  reset(conv) {
    conv.client = [];
    conv.sent = [];
    conv.realTokens = 0;
    conv.realClientLen = 0;
    conv.lastCompactionTurn = -1;
  }

  // Run `task` with exclusive access to the session.
  lock(conv, task) {
    const next = conv.chain.then(task, task);
    conv.chain = next.then(() => {}, () => {});
    return next;
  }

  evict() {
    const now = this.now();
    for (const [key, conv] of this.map) {
      if (now - conv.touched > this.ttlMs) this.map.delete(key);
    }
    while (this.map.size > this.max) {
      const oldest = this.map.keys().next();
      if (oldest.done) break;
      this.map.delete(oldest.value);
    }
  }

  size() {
    return this.map.size;
  }

  snapshot() {
    const out = {};
    for (const [key, conv] of this.map) {
      out[key] = {
        compactions: conv.compactions,
        turns: conv.turns,
        realTokens: conv.realTokens,
        idleSeconds: Math.round((this.now() - conv.touched) / 1000)
      };
    }
    return out;
  }
}

module.exports = { SessionStore };
