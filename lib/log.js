'use strict';
// Minimal leveled logger. No dependencies, no colors (keeps logs pipe-friendly).

const LEVELS = { silent: 0, error: 1, warn: 2, info: 3, debug: 4 };

function createLogger(level, opts) {
  const options = opts || {};
  let current = LEVELS[level] === undefined ? LEVELS.info : LEVELS[level];

  function emit(lvl, stream, msg) {
    if (LEVELS[lvl] > current) return;
    const stamp = options.timestamps === false ? '' : new Date().toISOString().slice(11, 19) + ' ';
    stream.write(`${stamp}${lvl.toUpperCase().padEnd(5)} ${msg}\n`);
  }

  return {
    get level() { return Object.keys(LEVELS).find((k) => LEVELS[k] === current); },
    setLevel(next) {
      if (LEVELS[next] === undefined) return false;
      current = LEVELS[next];
      return true;
    },
    error: (m) => emit('error', process.stderr, m),
    warn: (m) => emit('warn', process.stderr, m),
    info: (m) => emit('info', process.stdout, m),
    debug: (m) => emit('debug', process.stdout, m)
  };
}

module.exports = { createLogger, LEVELS };
