# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
versions follow [Semantic Versioning](https://semver.org/).

## [1.1.0]

### Added

- **Optional usage hook.** `createServer()` now accepts
  `onUsage({ model, usage, promptTokens, durMs, ttftMs, streaming, port, path })`,
  so an embedding application can do its own token accounting. Nothing is
  logged or stored without the hook, and a throwing hook can never break a
  request. `usage` is `{ input, output }`; Anthropic cache tokens are already
  included in `input`.
- **Time to first token / duration** are measured from the moment the request
  is sent (not from the response headers), so a slow first token is visible.

### Fixed

- `--set profiles.1.compactAt=8000` replaced the whole `profiles` array with an
  object, which then failed validation with *"profiles must be an array"*.
  Dotted `--set` paths now walk into arrays instead of destroying them.

## [1.0.0]

First public release.

### Added

- Soft (`compactAt`) and hard (`hardAt`) compaction thresholds, every value in
  a commented `config.json` (JSONC) that hot-reloads while the proxy is running.
- Automatic detection of the engine's real context window (`/props`, then
  `/v1/models`), with `fallbackCtx` when the engine cannot be asked.
- Token estimation that learns tokens-per-byte from real usage
  (`data/token-calib.json`) and only trusts the engine's `prompt_tokens` when
  it is plausible.
- Cuts that never orphan a `tool_call` / `tool_result` pair, for both the
  OpenAI and the Anthropic message shapes.
- Per-model `profiles` (thresholds, backend port, summary model).
- `max_tokens` clamping, image stripping after the first turn, session TTL and
  LRU cap, per-session request locking, summary timeout / retry / fallback.
- `GET /health`, `GET /stats`, `GET /config`; everything else is passed through.
- 89 tests: config, estimation, detection, every compaction decision, an
  end-to-end proxy suite and agentic scenarios (interruptions, retries, parallel
  requests, screenshots, rollbacks, expired sessions, restarted proxy).
