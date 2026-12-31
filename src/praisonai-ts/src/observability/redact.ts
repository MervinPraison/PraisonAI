/**
 * Takes credentials out of recorded content, best effort.
 * Python parity: `praisonaiagents/trace/redact.py` (`redact_dict`, `redact_string`).
 */

const REDACT_KEYS = [
  'api_key', 'apikey', 'api-key', 'secret', 'secret_key', 'secretkey', 'private_key', 'privatekey',
  'password', 'passwd', 'pwd', 'token', 'bearer', 'authorization', 'auth', 'auth_token', 'access_token', 'refresh_token',
  'cookie', 'session', 'session_id', 'sessionid', 'credential', 'credentials',
  'connection_string', 'connectionstring', 'database_url', 'db_url', 'dburl', 'db_password', 'db_pass',
  'aws_secret', 'aws_secret_access_key', 'azure_key', 'gcp_key', 'openai_api_key', 'anthropic_api_key',
].sort((a, b) => b.length - a.length);
const KEYS = REDACT_KEYS.join('|');
const SENSITIVE_KEY = new RegExp(KEYS);
const SCHEME = '(?:Bearer|Basic|Token|Digest)\\s+';
// An auth scheme is taken together with its value, so that the secret goes and not the word `Bearer`.
const KEY_VALUE = new RegExp(`(["']?)(${KEYS})(["']?\\s*[:=]\\s*["']?)(?!(?:${SCHEME})?\\[REDACTED)(?:${SCHEME})?([^"'\\s,}\\]]+)`, 'gi');
const URL_USER = /([a-z0-9+.-]:\/\/)[^/?#\s]+@/gi;
/** `?key=`, as Google writes it, and signed links. */
const URL_KEY = /([?&](?:[\w-]*key|sig|signature)=)[^&\s"'#]+/gi;
const URL_BOT_TOKEN = /\/bot\d+:[A-Za-z0-9_-]+/g;
/** Node's words for a header it cannot send, such as a key that was read from a file with its line end. */
const HEADER_VALUE = /(Headers\.\w+: ")[\s\S]{0,8000}(" is an invalid header value)/g;
/** `Incorrect API key provided: ...`, and an auth scheme without the name of its header. */
const NAMED_KEY = /\b(api key(?: provided| supplied| given)?\s*[:=]\s*["']?|(?:Bearer|Basic)\s+(?=[^\s"',]*[\d=]))(?!\[REDACTED)[^\s"',}\]]{8,}/gi;
/** A key on its own, as provider errors quote them: OpenAI, Anthropic, Groq, xAI, Google, GitHub, Slack, AWS. */
const BARE_KEY = /\b(?:sk-|gsk_|xai-|AIza|gh[oprsu]_|github_pat_|xox[abeoprs]-|AKIA)[A-Za-z0-9_-]{12,}/g;

/**
 * The data of a picture or a file, as a value of its own or in a data URI. It fills a trace and
 * tells nobody anything. Other text is left to the patterns above, which the note would cut in two.
 */
const BASE64 = /^[A-Za-z0-9+/]+={0,2}$/;
const DATA_URI = /(;base64,)([A-Za-z0-9+/]+={0,2})/g;
const BASE64_LENGTH = 2000;
const noteOf = (data: string) => `[${data.length} characters of base64]`;

const REDACTED = '[REDACTED]';
/** Longest text kept, as in Python (`DEFAULT_TOOL_RESULT_LIMIT`). */
const TEXT_LIMIT = 50_000;
const MAX_DEPTH = 12;
/** Objects copied from one value. A tool can return something that links to half the program. */
const MAX_OBJECTS = 10_000;

export function redactText(text: string): string {
  const short = text.length >= BASE64_LENGTH && BASE64.test(text) ? noteOf(text)
    : text.replace(DATA_URI, (all, start: string, data: string) => (data.length < BASE64_LENGTH ? all : start + noteOf(data)));
  const kept = short.length > TEXT_LIMIT ? `${short.slice(0, TEXT_LIMIT)}...[${text.length} chars]` : short;
  return kept
    .replace(HEADER_VALUE, `$1${REDACTED}$2`)
    .replace(URL_USER, `$1${REDACTED}@`)
    .replace(URL_BOT_TOKEN, `/bot${REDACTED}`)
    .replace(URL_KEY, `$1${REDACTED}`)
    .replace(KEY_VALUE, `$1$2$3${REDACTED}`)
    .replace(NAMED_KEY, `$1${REDACTED}`)
    .replace(BARE_KEY, REDACTED);
}

/** A copy of `value` that is safe to turn into JSON, without the credentials in it. */
export function redact(value: unknown): unknown {
  return copyOf(value, [], { left: MAX_OBJECTS });
}

/** What to log in place of `error`: the same, with its text, stack, fields and causes put through {@link redactText}. */
export function redactError(error: unknown, depth = 0): unknown {
  if (!(error instanceof Error)) return redact(error);
  const { name, message, stack, cause, errors } = error as Error & { cause?: unknown; errors?: unknown };
  const shown = Object.assign(new Error(redactText(String(message))), redact({ ...error }));
  Object.defineProperty(shown, 'name', { value: name, configurable: true, writable: true });
  shown.stack = typeof stack === 'string' ? redactText(stack) : undefined;
  if (depth > MAX_DEPTH) return shown;
  // Neither is among the fields that a copy takes along.
  if (cause !== undefined) Object.assign(shown, { cause: redactError(cause, depth + 1) });
  if (Array.isArray(errors)) Object.assign(shown, { errors: errors.slice(0, 10).map((one) => redactError(one, depth + 1)) });
  return shown;
}

function copyOf(value: unknown, inside: object[], objects: { left: number }): unknown {
  if (typeof value === 'string') return redactText(value);
  if (typeof value === 'bigint' || typeof value === 'function' || typeof value === 'symbol') return String(value);
  if (value === null || typeof value !== 'object') return value;
  if (value instanceof Date) return value.toISOString();
  if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return `[${value.byteLength} bytes]`;
  if (inside.includes(value)) return '[circular]';
  if (inside.length > MAX_DEPTH || --objects.left < 0) return '[...]';
  const path = [...inside, value];
  if (Array.isArray(value)) return value.map((item) => copyOf(item, path, objects));
  const copy: Record<string, unknown> = {};
  for (const [key, item] of Object.entries(value)) {
    copy[key] = SENSITIVE_KEY.test(key.toLowerCase().replace(/[- ]/g, '_')) ? REDACTED : copyOf(item, path, objects);
  }
  return copy;
}
