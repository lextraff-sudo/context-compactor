'use strict';
// Message helpers: text extraction, image stripping and — most important —
// cutting a history at a boundary the API still accepts.
//
// A chat history is not a flat list. An assistant message with tool_calls must
// be followed by the tool results, and a tool result must never appear without
// the assistant message that asked for it. Cutting anywhere else makes the
// engine answer 400 and the whole session dies, so every cut goes through
// safeCut()/trimFront().

const crypto = require('crypto');

const IMAGE_PART_TYPES = new Set(['image_url', 'image', 'input_image']);
const TEXT_PART_TYPES = new Set(['text', 'input_text', 'output_text']);
const TOOL_CALL_PART_TYPES = new Set(['tool_use', 'tool_call', 'function_call']);
const TOOL_RESULT_PART_TYPES = new Set(['tool_result']);

function parts(message) {
  return Array.isArray(message && message.content) ? message.content : null;
}

// Text + image count of one message, for both the OpenAI and the Anthropic
// shape. Unknown parts are counted by their JSON size so nothing is missed.
function messageText(message) {
  let text = '';
  let images = 0;
  const content = message && message.content;
  if (typeof content === 'string') {
    text = content;
  } else if (Array.isArray(content)) {
    for (const part of content) {
      if (!part) continue;
      if (typeof part === 'string') { text += '\n' + part; continue; }
      if (typeof part !== 'object') continue;
      const type = part.type;
      if (IMAGE_PART_TYPES.has(type)) images += 1;
      else if (TEXT_PART_TYPES.has(type)) text += '\n' + (part.text || '');
      else if (TOOL_CALL_PART_TYPES.has(type)) {
        text += '\n' + (part.name || '') + '\n' + JSON.stringify(part.input || part.arguments || {});
      } else if (TOOL_RESULT_PART_TYPES.has(type)) {
        text += '\n' + (typeof part.content === 'string' ? part.content : JSON.stringify(part.content || ''));
      } else if (type === 'thinking' || type === 'redacted_thinking') {
        text += '\n' + (part.thinking || part.data || '');
      } else {
        text += '\n' + JSON.stringify(part);
      }
    }
  } else if (content != null) {
    text = String(content);
  }
  for (const call of (message && message.tool_calls) || []) {
    const fn = call.function || {};
    text += '\n' + (fn.name || '') + '\n' + (fn.arguments || '');
  }
  if (message && message.reasoning_content) text += '\n' + message.reasoning_content;
  if (message && message.name) text += '\n' + message.name;
  if (message && message.tool_call_id) text += '\n' + message.tool_call_id;
  return { text, images };
}

function hasToolCalls(message) {
  if (message && Array.isArray(message.tool_calls) && message.tool_calls.length) return true;
  const list = parts(message);
  return !!(list && list.some((p) => p && TOOL_CALL_PART_TYPES.has(p.type)));
}

// A message that only exists to answer a tool call: dropping the assistant
// message before it leaves it orphaned.
function isToolResultCarrier(message) {
  if (!message) return false;
  if (message.role === 'tool' || message.role === 'function') return true;
  const list = parts(message);
  return !!(list && list.some((p) => p && TOOL_RESULT_PART_TYPES.has(p.type)));
}

function hasImages(messages) {
  return (messages || []).some((m) => messageText(m).images > 0);
}

// Index of the first message that may start a new history: no orphaned tool
// results at the front. Returns messages.length when there is no such message.
function safeCut(messages, from) {
  let i = Math.max(0, from || 0);
  while (i < messages.length && isToolResultCarrier(messages[i])) i++;
  return i;
}

// Drop `count` messages from the front, then move forward to a safe boundary.
function trimFront(messages, count) {
  return messages.slice(safeCut(messages, count));
}

// An assistant message whose tool results were cut away must not stay at the
// end of a summarized block either (the summary call would be rejected).
function dropTrailingUnanswered(messages) {
  const out = messages.slice();
  // A trailing tool call without its results is invalid on its own, so the
  // whole run of them goes.
  while (out.length && hasToolCalls(out[out.length - 1]) && !isToolResultCarrier(out[out.length - 1])) {
    out.pop();
  }
  return out;
}

// Replace image parts of the first `keepFrom` messages with a text marker.
// Old screenshots are the biggest single waste of context and the agent has
// already acted on them.
function stripOldImages(messages, keepFrom, placeholder) {
  const marker = placeholder || '[image already read]';
  return messages.map((message, i) => {
    if (i >= keepFrom) return message;
    const list = parts(message);
    if (!list || !list.some((p) => p && IMAGE_PART_TYPES.has(p.type))) return message;
    const kept = list.filter((p) => !(p && IMAGE_PART_TYPES.has(p.type)));
    kept.push({ type: 'text', text: marker });
    return Object.assign({}, message, { content: kept });
  });
}

function stripAllImages(messages, placeholder) {
  return stripOldImages(messages, messages.length, placeholder);
}

// Last resort when a single message is bigger than the whole window: cut its
// text in the middle and keep both ends (the head carries the instructions,
// the tail the latest state).
function truncateMessage(message, maxChars) {
  if (maxChars <= 0) return null;
  const list = parts(message);
  if (list) {
    let changed = false;
    const out = list.map((part) => {
      if (!part || !TEXT_PART_TYPES.has(part.type) || typeof part.text !== 'string') return part;
      if (part.text.length <= maxChars) return part;
      changed = true;
      const head = Math.floor(maxChars * 0.7);
      const tail = maxChars - head;
      return Object.assign({}, part, {
        text: part.text.slice(0, head) + '\n… [truncated] …\n' + part.text.slice(part.text.length - tail)
      });
    });
    return changed ? Object.assign({}, message, { content: out }) : message;
  }
  if (typeof message.content === 'string' && message.content.length > maxChars) {
    const head = Math.floor(maxChars * 0.7);
    const tail = maxChars - head;
    return Object.assign({}, message, {
      content: message.content.slice(0, head) + '\n… [truncated] …\n' + message.content.slice(message.content.length - tail)
    });
  }
  return message;
}

function samePrefix(old, next) {
  if (old.length > next.length) return false;
  for (let i = 0; i < old.length; i++) {
    if (old[i] === next[i]) continue;
    if (JSON.stringify(old[i]) !== JSON.stringify(next[i])) return false;
  }
  return true;
}

// The client resends the whole history every turn, so a session is identified
// by an explicit id when there is one, otherwise by the first user message.
function sessionKey(body, headers) {
  const clean = (v) => String(v).slice(0, 80);
  if (body && body.conversation_id) return clean(body.conversation_id);
  const hdr = headers && (headers['x-conversation-id'] || headers['x-session-id']);
  if (hdr) return clean(Array.isArray(hdr) ? hdr[0] : hdr);
  for (const message of (body && body.messages) || []) {
    if (message && message.role === 'user') {
      const { text } = messageText(message);
      if (text.trim()) {
        return crypto.createHash('sha256').update(text.slice(0, 2000)).digest('hex').slice(0, 24);
      }
    }
  }
  return 'default';
}

module.exports = {
  messageText, hasToolCalls, isToolResultCarrier, hasImages,
  safeCut, trimFront, dropTrailingUnanswered,
  stripOldImages, stripAllImages, truncateMessage,
  samePrefix, sessionKey
};
