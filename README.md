# context-compactor

An OpenAI-compatible proxy that keeps a long agent session inside the **real**
context window of a local LLM engine — by summarizing the older turns once,
instead of letting the session die with a 400.

![test](https://github.com/lextraff-sudo/context-compactor/actions/workflows/ci.yml/badge.svg)
&nbsp;**Node.js ≥ 18 · no dependencies · no install step · 92 tests**

What changed recently: see [CHANGELOG.md](CHANGELOG.md).

---

## The problem

Your engine has a real window (say 262 144 tokens). Your agent is told it has
1 000 000, so it never cuts the history itself — which is what you want, because
an agent that manages its own context forgets what it was doing.

Then the session grows past the real window and the engine answers
`400 context length exceeded`. The whole run is dead.

## The solution

```
agent ──► context-compactor :8081 ──► engine :8080 (262k window)
          │
          ├─ prompt fits            → forwarded untouched (prefix cache stays warm)
          ├─ above compactAt        → older turns summarized once, recent tail verbatim
          └─ above hardAt           → trimmed even without a summary
             the engine never sees more than ctx - reserve
```

The agent never learns anything happened: it keeps sending the full transcript,
the proxy keeps sending back normal answers.

### How it decides, per request

1. **Size the prompt.** Prefer the engine's own `prompt_tokens` from the previous
   turn plus an estimate of what was added since; otherwise estimate
   `bytes × bpt`. `bpt` (tokens per byte) is *learned* from real usage and stored
   in `data/token-calib.json`, because 1 byte ≠ 1 token — diacritics and tool
   JSON shift the ratio by up to 2.5×. The engine's number is only trusted when
   it is plausible (see *Notes*).
2. **Below `compactAt`** → forward as is. Images older than one turn are replaced
   by a text marker; screenshots are the biggest waste of context.
3. **Above `compactAt`** → everything older than `tail` tokens is summarized into
   a single message, the tail stays verbatim, leading `system` messages stay.
   Skipped when it would free less than `minGainRatio`, or during `cooldownTurns`.
4. **Above `hardAt`** (default `ctx - reserve`) → trim even without a summary and,
   if needed, shorten the biggest message.
5. **`max_tokens` is clamped** so prompt + answer fit the window.

### What it guarantees

| | |
|---|---|
| A request is never broken | any error → the original body is forwarded unchanged |
| No silent data loss | without a summary, trimming only happens at the hard limit |
| No invalid histories | a cut never orphans a `tool_call` / `tool_result` (OpenAI **and** Anthropic shape) |
| No overflow | what reaches the engine never exceeds `ctx - reserve` |
| No memory leak | sessions expire (`sessions.ttlMinutes`) and are capped (`sessions.max`) |
| No double compaction | requests of one session are serialized |
| Stop actually stops | a client disconnect is propagated to the engine |

---

## Quick start

Zero configuration: the proxy asks the engine for its real window and only needs
a port if 8081 is taken.

```bash
node compact-proxy.js                                   # engine :8080, proxy :8081
node compact-proxy.js --port 8082                       # only the port
node compact-proxy.js --upstream http://127.0.0.1:9000  # engine somewhere else
```

At startup:

```
INFO  context window detected from /props: 262144 tokens
INFO  ctx 262144, compact above 160000, force-trim above 245760, tail 48000, reserve 16384
```

If detection fails (an engine without `/props` or `/v1/models`) it says so and
uses `compaction.fallbackCtx` — set that to your real window and it is correct
from the first request.

Sanity checks:

```bash
node compact-proxy.js --check-config     # exit 0 = ok, 1 = invalid
node compact-proxy.js --print-config     # the effective config, JSON
curl -s http://127.0.0.1:8081/health
curl -s http://127.0.0.1:8081/stats
```

## Point your agent at it

Set the agent's base URL to the proxy and give it a context window **larger than
the engine's real one**:

```
http://127.0.0.1:8081/v1
```

Both shapes are compacted: `POST /v1/chat/completions` (OpenAI) and
`POST /v1/messages` (Anthropic). Everything else — `/props`, `/v1/models`, any
GET — is passed straight through.

---

## Configuration

`config.json` next to the script. Comments (`//`, `/* */`) and trailing commas
are allowed, and the file is **reloaded automatically** when it changes — tune
thresholds while the agent is running.

### `listen` / `upstream`

| key | default | meaning |
|---|---|---|
| `listen.host` | `127.0.0.1` | bind address. Keep it loopback: the proxy has no auth |
| `listen.port` | `8081` | port the agent talks to |
| `upstream.url` | `http://127.0.0.1:8080` | engine base URL |
| `upstream.path` | `/v1/chat/completions` | path of the **summary** call |
| `upstream.authorization` | `Bearer local` | used only when the client sends no token |
| `upstream.timeoutMs` | `0` | timeout for forwarded requests, `0` = never |
| `upstream.maxBodyMb` | `512` | larger request bodies are rejected with 413 |

### `compaction`

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | `false` = plain pass-through proxy |
| `dryRun` | `false` | log the decision, change nothing |
| `ctx` | `"auto"` | real window of the engine; `"auto"` asks it, a number switches detection off |
| `fallbackCtx` | `262144` | used when detection fails |
| `detectTimeoutMs` | `2000` | how long to wait for `/props` / `/v1/models` |
| `compactAt` | `160000` | **soft** trigger: summarize older turns above this |
| `hardAt` | `null` | **hard** trigger: trim above this; `null` = `ctx - reserve` |
| `tail` | `48000` | tokens of recent history kept verbatim |
| `reserve` | `16384` | room kept for the answer |
| `minGainRatio` | `0.2` | skip a compaction that frees less than this share |
| `cooldownTurns` | `0` | minimum turns between two compactions of one session |
| `imageTokens` | `8192` | flat cost of one image part |
| `imagePlaceholder` | `[image already read]` | what replaces an old image |
| `clampMaxTokens` | `true` | shrink `max_tokens` so prompt + answer fit |
| `keepLeadingSystem` | `true` | never summarize away leading `system` messages |

### `summary`

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | `false` = trim only, never summarize |
| `model` | `null` | `null` = reuse the model of the request |
| `maxTokens` | `4096` | size of one summary |
| `temperature` | `0.2` | |
| `reasoningEffort` | `"low"` | `null` = do not send the field |
| `timeoutMs` | `180000` | timeout of the summary call |
| `retries` | `1` | retries on 408 / 429 / 5xx |
| `stripImages` | `true` | drop images from the turns being summarized |
| `prompt` | *(English, 4 sections)* | instruction used to write the summary |

### `calibration`

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | learn tokens-per-byte from real usage |
| `initial` | `0.42` | ratio before anything is measured |
| `min` / `max` | `0.15` / `1.0` | clamp |
| `ema` | `0.2` | weight of a new sample |
| `minBytes` | `20000` | smaller requests are dominated by fixed overhead |
| `file` | `data/token-calib.json` | where the learned ratio is stored |

### `sessions` / `log` / top level

| key | default | meaning |
|---|---|---|
| `sessions.ttlMinutes` | `180` | idle time after which a session is forgotten |
| `sessions.max` | `200` | maximum number of sessions (LRU) |
| `log.level` | `info` | `silent`, `error`, `warn`, `info`, `debug` |
| `log.timestamps` | `true` | |
| `watchConfig` | `true` | hot-reload `config.json` |
| `injectStreamUsage` | `true` | add `stream_options.include_usage` to streaming requests |
| `profiles` | `[]` | per-model overrides, see below |

### Choosing the thresholds

* **`ctx`** — the engine's real window (its `--ctx-size`, not what the agent
  believes). Leave it on `"auto"` unless detection gets it wrong.
* **`compactAt`** — leave room for a few more turns:
  `ctx - reserve - 2 × typical turn`. Too low = you pay a summary call constantly;
  too high = one big turn pushes you over the window.
* **`tail`** — how much verbatim memory the agent needs. 20–25 % of `ctx` is a
  good start; lower it if the agent forgets too much, raise it if compaction
  fires too often.
* **`reserve`** — the largest answer you expect.
* **`hardAt`** — leave at `null` unless you want an earlier safety net.

### Per-model overrides

The first profile whose regex matches the request's model id wins; anything it
does not set comes from `compaction`.

```jsonc
"profiles": [
  { "name": "qwen4-256k", "match": "^qwen4-35b-a3b", "port": 8080,
    "model": "qwen4-35b-a3b-ud-q6_k_xl",
    "ctx": 262144, "compactAt": 160000, "tail": 48000, "reserve": 16384,
    "hardAt": null, "summaryMax": 4096, "minGainRatio": 0.2,
    "imageTokens": 8192, "cooldownTurns": 0 }
]
```

---

## Command line

```
--config <file>              config file (default ./config.json)
--set <key.path=value>       override anything, repeatable (JSON values)
--check-config               validate and exit (0 ok / 1 invalid)
--print-config               print the effective config and exit
--no-watch-config            do not hot-reload config.json

--host <addr>  --port <n>  --upstream <url>  --max-body-mb <n>
--profile name=regex[=port]  route a model id to another backend port, repeatable

--ctx <n>  --compact-at <n>  --hard-at <n>  --tail <n>  --reserve <n>  --summary-max <n>
                             (--ctx switches auto-detection off)

--no-compact                 pass everything through untouched
--dry-run                    log what would be compacted, change nothing
--no-summary                 trim old turns without summarizing them
--no-calibrate               do not learn tokens/byte from real usage
--no-clamp                   do not shrink max_tokens
--no-inject-usage            do not add stream_options.include_usage
--log-level silent|error|warn|info|debug
--help, --version
```

Priority: **built-in defaults → `config.json` → environment → `--set` → flags**.

Environment: `COMPACT_PROXY_CONFIG`, `COMPACT_PROXY_HOST`, `COMPACT_PROXY_PORT`,
`COMPACT_PROXY_UPSTREAM`, `COMPACT_PROXY_LOG_LEVEL`,
`COMPACT_PROXY_SET="a.b=1;c.d=2"`.

npm scripts: `npm start`, `npm run check`, `npm run config`, `npm test`.

---

## Endpoints

| | |
|---|---|
| `GET /health` | liveness + upstream |
| `GET /stats` | thresholds, counters, calibration, per-session state |
| `GET /config` | effective config (the upstream token is redacted) |
| everything else | passed through to the engine |

`/stats` during a run looks like:

```json
{
  "thresholds": { "ctx": 262144, "ctxSource": "detected (/props)",
                  "compactAt": 160000, "hardAt": 245760, "tail": 48000, "reserve": 16384 },
  "counters": { "requests": 65, "compactions": 2, "trims": 0, "errors": 0,
                "summaries": 2, "summaryFailures": 0, "sessions": 1 },
  "calibration": { "bpt": 0.4758, "samples": 82 }
}
```

---

## Embedding it (usage hook)

The proxy itself never counts or stores tokens. If you want your own accounting,
pass an `onUsage` callback to `createServer()`:

```js
const { createServer } = require('./compact-proxy');

const app = createServer({
  config,                      // from buildConfig()
  log,                         // from createLogger()
  onUsage({ model, usage, promptTokens, durMs, ttftMs, streaming, port, path }) {
    // usage = { input, output } — cached Anthropic tokens are already included
    myStore.add({ model, input: usage.input, output: usage.output, durMs, ttftMs });
  }
});
```

`durMs` / `ttftMs` are measured from the moment the request was sent, so a slow
first token shows up as a slow time-to-first-token. A throwing hook is logged and
ignored — it can never break a request. Without a hook nothing is logged at all.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `EADDRINUSE` on 8081 | another proxy already listens | `--port 8082` |
| `could not detect the engine context window` | engine has no `/props` or `/v1/models` | set `compaction.fallbackCtx` to the real window |
| engine answers `400 context length exceeded` | `fallbackCtx` is wrong | set the real window, or `ctx` explicitly |
| agent keeps cutting its own history | it was not told a bigger window | raise the context window in the agent's config |
| compaction fires too often | estimate runs high on repetitive content | raise `compactAt`, or let calibration settle (a few turns) |
| summary fails, history kept | engine rejected the summary call | check `upstream.path` and the model; it retries next turn |
| Git Bash on Windows mangles `/v1/...` | MSYS path conversion | `MSYS_NO_PATHCONV=1 node compact-proxy.js --set upstream.path=/v1/chat/completions` |

---

## Tests

```bash
npm test          # 92 tests, no dependencies, ~2 s, no GPU
```

All suites run against a fake engine over real HTTP:

* **config** — JSONC parsing, override priority, validation, profiles, thresholds.
* **estimate / messages** — token estimation (UTF-8 bytes, diacritics, CJK, emoji),
  calibration, safe cuts for tool pairs in both API shapes, image stripping,
  truncation.
* **detect** — context-window detection from `/props` and `/v1/models`.
* **compact** — every decision: pass, compact, trim, cooldown, no-gain, dry run,
  summary failure, hard limit, `max_tokens` clamp, engine under-reporting.
* **agentic** — what an agent really does: interrupted turns and retries,
  disconnecting during the summary, re-reading the same file, parallel requests,
  huge tool results, screenshots, rollbacks, expired sessions, a restarted proxy
  and a 30-turn run. **Every request that reaches the engine is validated**, so a
  proxy that would send a broken history fails the suite.
* **proxy** — end to end: streaming, 413, 502, `/v1/messages`, `/health`, `/stats`.

It has also been run for real against a llama.cpp-compatible engine
(Strata, Qwen3.8-Flash-Next, 262144 window): a 30-turn agent session with
interruptions, screenshots, re-reads and a 150 kB tool result — 99 requests
forwarded, **0 invalid histories, 0 errors, 2 compactions, never above the
window**.

---

## Project layout

```
compact-proxy.js     CLI, HTTP server, forwarding, hot reload
lib/config.js        defaults, JSONC, validation, profiles, override priority
lib/compact.js       the compaction policy (compactAt / hardAt / tail / reserve)
lib/estimate.js      token estimation + tokens-per-byte calibration
lib/messages.js      text extraction, safe cuts, image stripping, truncation
lib/summarize.js     the summary call (timeout, retry, fallback)
lib/session.js       session state: TTL, LRU, per-session lock
lib/detect.js        context-window detection
lib/log.js           leveled logger
config.json          every threshold, commented
test/                92 tests
```

## Notes and limits

* Streaming is not buffered. A client disconnect (ESC / stop) is propagated to
  the engine, so it stops generating.
* The proxy needs the engine to report usage to calibrate. For OpenAI-style
  streaming it adds `stream_options.include_usage` (disable with
  `--no-inject-usage`); llama.cpp and most engines honour it.
* The engine's `prompt_tokens` is trusted only when it is plausible: if it is far
  below the byte estimate (a backend that reports only the uncached part of the
  prompt), the estimate wins. Otherwise such a backend would silently disable
  compaction and overflow the window.
* The single tokens-per-byte ratio is an average: highly repetitive content can
  make the estimate up to ~2× high, which makes compaction fire a little early.
  That is the safe direction; the opposite is caught by the check above.
* `POST /v1/completions` (a plain `prompt`, no `messages`) is forwarded untouched —
  there is no history to compact.
* Sessions are keyed by `conversation_id`, `x-conversation-id` / `x-session-id`,
  or the first user message. If the client edits its history, the session state
  resets instead of mixing two conversations.
* The proxy binds to loopback and has no authentication of its own. Do not
  expose it to a network you do not control.

## License

MIT — see [LICENSE](LICENSE).
