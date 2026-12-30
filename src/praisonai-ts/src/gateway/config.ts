/**
 * A gateway from a `gateway.yaml`, the file of the Python gateway.
 *
 * ```ts
 * import { gatewayFromConfig } from 'praisonai/gateway/config';
 *
 * const gateway = await gatewayFromConfig('gateway.yaml');
 * await gateway.start();
 * ```
 *
 * Python parity: `load_gateway_config` and `start_with_config` of
 * praisonai_bot/gateway/server.py. The same file works here. A field without
 * effect in JavaScript is named; one that would leave something unprotected
 * when it is ignored is an error.
 */
import { existsSync, readFileSync, realpathSync } from 'fs';
import { homedir } from 'os';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'path';
import { Agent, type SimpleAgentConfig } from '../agent/simple';
import { loadTools } from '../agent/features/toolsets';
import { Bot, listBotPlatforms } from '../bots';
import { approversOf } from '../bots/approvals';
import type { BotAgent } from '../bots/chat-bot';
import type { UnknownUserPolicy } from '../bots/config';
import { suggest_similar } from '../config';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import type { GatewayHook } from './hooks';
import { WebSocketGateway, type OperatorGrant, type WebSocketGatewayOptions } from './server';

export interface GatewayConfigOptions {
  /** Your own tools, by the names the file uses. */
  tools?: Record<string, unknown>;
  /** Finds a tool that is not in `tools`. Default: the built-in tools and those of `registerTool()`. */
  findTool?: (name: string) => Promise<unknown>;
  /** Used in place of what the file says. */
  host?: string;
  port?: number;
  /** Told of each file that is needed, before it is read: also of one that cannot be read, or is not there. */
  onFile?: (path: string) => void;
}

export interface GatewayConfig {
  options: WebSocketGatewayOptions;
  /** The bots by the name of their channel. */
  channels: Record<string, Bot>;
  /** What the file asks for and does not get, one sentence each. */
  notes: string[];
  /** Those of the notes that keep a bot from running. */
  problems: string[];
  /** What each part was made from, so that `gateway.reload()` sees which one changed. Hidden, because it holds the tokens. */
  sources: GatewaySources;
  /** The files that were read, the one with the `$include` first. For `watchGatewayConfig()`. */
  files: string[];
}

/**
 * The settings that have an effect, by the name of their part. Variables, secrets
 * and access groups are filled in, so a new token in a secret file counts as a change.
 */
export interface GatewaySources {
  agents: Record<string, Record<string, unknown>>;
  channels: Record<string, Record<string, unknown>>;
  hooks: Record<string, Record<string, unknown>>;
  gateway: Record<string, unknown>;
  /** Every secret that was read. None of them may stand in a message. */
  secrets: string[];
}

type Fields = Record<string, any>;

const MAX_INCLUDE_DEPTH = 8;
/** Platforms of the Python gateway that have no bot in JavaScript. */
const PYTHON_ONLY = ['agentmail', 'email', 'linear', 'local', 'signal', 'webhook'];

const isMap = (value: unknown): value is Fields => value !== null && typeof value === 'object' && !Array.isArray(value);
const isUnset = (value: unknown): boolean => value == null || value === '' || value === false
  || (typeof value === 'object' && Object.keys(value as object).length === 0);
const pick = (from: Fields, fields: string[]): Fields => Object.fromEntries(fields.filter((field) => field in from).map((field) => [field, from[field]]));
const camel = (name: string): string => name.replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase());

// ---- The file ---------------------------------------------------------------

/** Mappings are merged key by key. Anything else is replaced. */
function merge(base: Fields, over: Fields): Fields {
  const merged: Fields = Object.assign(Object.create(null), base);
  for (const [key, value] of Object.entries(over)) merged[key] = isMap(merged[key]) && isMap(value) ? merge(merged[key], value) : value;
  return merged;
}

/** Python parity: `_config_compose.py`. Files under `$include` come first; the including file wins. */
async function readFileWithIncludes(file: string, root: string, onFile: (path: string) => void, above: string[] = []): Promise<Fields> {
  const { parseYamlDocument } = await import('../workflows/yaml-parser');
  let content: unknown;
  try {
    content = parseYamlDocument(readFileSync(file, 'utf8')) ?? {};
  } catch (error) {
    // The parser quotes the line it cannot read, and a token may stand there.
    const reason = (error as Error).message.replace(/, got '[^]*'$/, '').replace(/(unexpected content) '[^]*'$/, '$1').replace(/ \('[^]*'\) are/, ' are');
    throw new Error(`${file} cannot be read: ${reason}`);
  }
  if (!isMap(content)) throw new Error(`${file} must hold settings by name, such as 'agents:' and 'channels:'.`);
  const { $include: includes, ...own } = content;
  if (includes === undefined) return own;
  const files = [includes].flat();
  if (!files.every((one) => typeof one === 'string')) throw new Error(`$include in ${file} must be a path or a list of paths.`);
  if (above.length >= MAX_INCLUDE_DEPTH) throw new Error(`$include goes deeper than ${MAX_INCLUDE_DEPTH} files, in ${file}.`);
  let merged: Fields = {};
  for (const name of files as string[]) {
    const path = resolve(dirname(file), name);
    const there = existsSync(path);
    const folder = dirname(path);
    const real = there ? realpathSync(path) : existsSync(folder) ? join(realpathSync(folder), basename(path)) : path;
    const inside = relative(root, real);
    const outside = inside === '..' || inside.startsWith(`..${sep}`) || isAbsolute(inside);
    // Also of one that is missing: it may come. One that may not be read is not watched either.
    if (!outside) onFile(path);
    if (!there) throw new Error(`$include '${name}' in ${file} was not found.`);
    if (outside) throw new Error(`$include '${name}' in ${file} is outside of ${root}.`);
    if ([...above, file].includes(real)) throw new Error(`$include goes in a circle: ${[...above, file, real].join(' -> ')}`);
    merged = merge(merged, await readFileWithIncludes(real, root, onFile, [...above, file]));
  }
  return merge(merged, own);
}

async function readConfigFile(source: string, onFile: (path: string) => void = () => {}): Promise<{ raw: Fields; directory: string }> {
  onFile(resolve(source));
  if (!existsSync(source)) throw new Error(`There is no file ${source}.`);
  const file = realpathSync(source);
  const directory = dirname(file);
  const raw = await readFileWithIncludes(file, directory, onFile);
  return { raw, directory };
}

/** The file that `gateway start` takes without `--config`, in the order of the Python CLI. */
export function findGatewayConfig(): string | undefined {
  const expand = (path: string) => path.replace(/^~(?=$|[\\/])/, homedir());
  const own = process.env.PRAISONAI_BOT_CONFIG || join(process.env.PRAISONAI_HOME || join(homedir(), '.praisonai'), 'bot.yaml');
  return ['bot.yaml', expand(own), 'gateway.yaml'].find((path) => existsSync(path));
}

// ---- Reading fields -----------------------------------------------------------

/** Collects the notes, and reads values the way the Python loader does. */
class Reader {
  readonly notes: string[] = [];
  readonly problems: string[] = [];
  readonly secrets: string[] = [];

  note(text: string): void {
    if (!this.notes.includes(text)) this.notes.push(text);
  }

  /** `${NAME}` is the environment variable, also inside a longer text. */
  fill(value: unknown): any {
    if (Array.isArray(value)) return value.map((one) => this.fill(one));
    if (isMap(value)) return Object.fromEntries(Object.entries(value).map(([key, one]) => [key, this.fill(one)]));
    if (typeof value !== 'string') return value;
    return value.replace(/\$\{([^}]+)\}/g, (_, name: string) => {
      if (process.env[name] === undefined) this.note(`The environment variable ${name} is not set, so it is empty.`);
      return process.env[name] ?? '';
    });
  }

  map(value: unknown, place: string): Fields {
    if (value == null) return {};
    if (!isMap(value)) throw new Error(`${place} must hold settings by name.`);
    return value;
  }

  /** Name the fields of `from` that are not in `known`. */
  unknown(from: Fields, place: string, known: string[]): void {
    for (const [key, value] of Object.entries(from)) {
      if (known.includes(key) || isUnset(value)) continue;
      const near = suggest_similar(key, known, key.length < 7 ? 1 : 2).find((one) => one[0] === key[0] && Math.abs(one.length - key.length) <= 2);
      this.note(`${place ? `${place}.` : ''}${key} has no effect in JavaScript.${near ? ` Did you mean ${near}?` : ''}`);
    }
  }

  number(value: unknown, place: string): number | undefined {
    if (value == null || value === '') return undefined;
    const number = typeof value === 'boolean' ? NaN : Number(value);
    if (!Number.isFinite(number) || number < 0) throw new Error(`${place} must be a number, not '${value}'.`);
    return number;
  }

  flag(value: unknown): boolean {
    return typeof value === 'string' ? ['1', 'true', 'yes', 'on'].includes(value.trim().toLowerCase()) : Boolean(value);
  }

  /** A text, or `{ source: env | file, id }`. */
  secret(value: unknown, place: string): string {
    const found = this.findSecret(value, place);
    if (found) this.secrets.push(found);
    return found;
  }

  private findSecret(value: unknown, place: string): string {
    if (!isMap(value)) return value == null ? '' : String(value).trim();
    const { source, id } = value;
    if (source === 'env') return process.env[String(id)]?.trim() ?? '';
    if (source === 'file') {
      try {
        return readFileSync(String(id).replace(/^~(?=$|[\\/])/, homedir()), 'utf8').trim();
      } catch {
        this.note(`${place}: the file ${id} cannot be read, so it is empty.`);
        return '';
      }
    }
    throw new Error(`${place}: a secret can come from source 'env' or 'file' in JavaScript, not '${source}'.`);
  }

  /** Ids from a list, a text with commas, or one number. `group:<name>` stands for the ids of an access group. */
  ids(value: unknown, place: string, groups: Fields, above: string[] = []): string[] {
    const items = (value == null ? [] : [value].flat()).flatMap((one) => String(one ?? '').split(',')).map((one) => one.trim()).filter(Boolean);
    return [...new Set(items.flatMap((one) => {
      if (!one.startsWith('group:')) return [one];
      const name = one.slice('group:'.length).trim();
      if (!Object.prototype.hasOwnProperty.call(groups, name)) throw new Error(`${place}: there is no access group '${name}'.`);
      if (above.includes(name)) throw new Error(`${place}: the access groups go in a circle: ${[...above, name].join(' -> ')}`);
      return this.ids(groups[name], place, groups, [...above, name]);
    }))];
  }
}

/** Written, but nothing came of it: an unset variable. An empty list counts as not written. */
const namesNobody = (value: unknown, ids: string[]): boolean => ids.length === 0 && (value === '' || (value != null && !isUnset(value)));

// ---- Agents -------------------------------------------------------------------

const AGENT_FIELDS = [
  'name', 'instructions', 'system_prompt', 'model', 'llm', 'temperature', 'base_url', 'api_key', 'role', 'goal', 'backstory',
  'memory', 'reflection', 'tools', 'max_budget', 'max_execution_time', 'max_steps',
];

async function readAgent(id: string, from: Fields, defaults: Fields, reader: Reader, options: GatewayConfigOptions): Promise<{ agent: Agent; source: Fields }> {
  const place = `agents.${id}`;
  reader.unknown(from, place, AGENT_FIELDS);
  const limit = (name: string) => {
    const value = reader.number(from[name], `${place}.${name}`);
    if (value === 0) throw new Error(`${place}.${name} must be more than 0.`);
    return value;
  };
  const named = [from.model, from.llm, defaults.model].find((one) => one && String(one).trim().toLowerCase() !== 'auto');
  const temperature = reader.number(from.temperature, `${place}.temperature`);
  const settings: SimpleAgentConfig = {
    name: from.name || id,
    instructions: from.instructions || from.system_prompt || undefined,
    // Without a model, `llm` holds the settings for the default one.
    llm: temperature === undefined ? named : { ...(isMap(named) ? named : named && { model: named }), temperature } as SimpleAgentConfig['llm'],
    baseURL: from.base_url || undefined,
    apiKey: reader.secret(from.api_key, `${place}.api_key`) || undefined,
    role: from.role || undefined,
    goal: from.goal || undefined,
    backstory: from.backstory || undefined,
    memory: isMap(from.memory) || reader.flag(from.memory) || undefined,
    reflection: reader.flag(from.reflection) || undefined,
    maxBudget: limit('max_budget'),
    maxExecutionTime: limit('max_execution_time'),
    maxIterations: limit('max_steps'),
    guardrails: defaults.guardrails.find((rule: Fields) => !rule.agent_name || rule.agent_name === id)?.description || undefined,
    // People on a chat platform talk to it, so the files of the folder it runs in are not for its prompt.
    rules: false,
    verbose: false,
  };
  if (isMap(from.memory)) reader.note(`${place}.memory: its settings have no effect in JavaScript. Memory is on.`);

  const tools: unknown[] = [];
  for (const name of [from.tools ?? []].flat().map((one) => String(one).trim()).filter(Boolean)) {
    let reason = '';
    const tool = options.tools?.[name] ?? await (options.findTool ?? (async (one) => (await loadTools([one]))[one]))(name)
      .catch((error: Error) => { reason = `: ${error.message}`; });
    if (tool) tools.push(tool);
    else reader.note(`${place}.tools: '${name}' was not found and is left out${reason || '.'}`);
  }
  if (tools.length) settings.tools = tools as SimpleAgentConfig['tools'];
  return {
    agent: new Agent(Object.fromEntries(Object.entries(settings).filter(([, value]) => value !== undefined))),
    source: {
      ...pick(from, AGENT_FIELDS), api_key: settings.apiKey, guardrails: settings.guardrails,
      ...(named !== from.model && named !== from.llm && { model: named }),
    },
  };
}

// ---- Channels -----------------------------------------------------------------

const CHANNEL_FIELDS = [
  'platform', 'enabled', 'token', 'app_token', 'signing_secret', 'verify_token', 'app_secret', 'phone_number_id', 'webhook_url', 'mode', 'whatsapp_mode',
  'group_policy', 'allowed_users', 'allowlist', 'blocklist', 'allowed_channels', 'unknown_user_policy', 'owner_user_id', 'api_url',
  'allow_silence', 'silence_token', 'session', 'routing', 'routes', 'bindings', 'auto_approve_tools',
  'approval_users', 'approval_channel',
];

interface Around { agents: Record<string, Agent>; groups: Fields; anyTools: boolean }

function readChannel(name: string, from: Fields, { agents, groups, anyTools }: Around, reader: Reader): { bot: Bot; source: Fields } | undefined {
  const place = `channels.${name}`;
  if (from.enabled !== undefined && !reader.flag(from.enabled)) return undefined;
  const skip = (why: string) => void reader.note(`${place} is left out: ${why}`);
  const platform = String(from.platform || name).toLowerCase();
  if (!listBotPlatforms().includes(platform)) {
    if (PYTHON_ONLY.includes(platform)) return skip(`there is no ${platform} bot in JavaScript.`);
    throw new Error(`${place}: unknown platform '${platform}'. Available: ${listBotPlatforms().join(', ')}.`);
  }
  if (platform === 'whatsapp' && [from.mode, from.whatsapp_mode].some((mode) => String(mode).trim().toLowerCase() === 'web')) {
    return skip('WhatsApp in web mode is not there in JavaScript. Use the Cloud API.');
  }
  if (!('token' in from)) throw new Error(`${place} has no token. Write token: \${NAME} to take it from the environment.`);
  const secret = (field: string) => reader.secret(from[field], `${place}.${field}`) || undefined;
  const token = secret('token');
  if (!token) {
    skip('its token is empty.');
    reader.problems.push(reader.notes[reader.notes.length - 1]);
    return undefined;
  }

  // These say who may do what. Without them the bot would allow more than the file does.
  if (!isUnset(from.bindings)) throw new Error(`${place}.bindings is not supported in JavaScript. Use routes with dm, group and default.`);
  const askFirst = from.auto_approve_tools != null && !reader.flag(from.auto_approve_tools);

  reader.unknown(from, place, CHANNEL_FIELDS);
  const session = reader.map(from.session, `${place}.session`);
  reader.unknown(session, `${place}.session`, ['session_scope']);
  const scope = String(session.session_scope || 'per_user').trim().toLowerCase();
  if (!['per_user', 'per_chat'].includes(scope)) reader.note(`${place}.session.session_scope '${scope}' is not known here, so it is per_user.`);

  const ids = (field: string) => reader.ids(from[field], `${place}.${field}`, groups);
  const allowedUsers = [...new Set([...ids('allowed_users'), ...ids('allowlist')])];
  let policy = String(from.unknown_user_policy || '').trim().toLowerCase() || undefined;
  if (!policy && !allowedUsers.length && ['allowed_users', 'allowlist'].some((field) => namesNobody(from[field], []))) {
    policy = 'deny';
    reader.note(`${place}: allowed_users names nobody, so unknown users get no answer.`);
  }
  for (const field of ['blocklist', 'allowed_channels', 'approval_users', 'approval_channel']) {
    // An empty list would mean "no limit", which is not what was written.
    if (namesNobody(from[field], ids(field))) throw new Error(`${place}.${field} is there but names nothing. Is an environment variable not set?`);
  }

  const ownerUserId = from.owner_user_id ? String(from.owner_user_id).trim() : undefined;
  const approvals = from.approval_users == null && from.approval_channel == null ? undefined : {
    chatId: from.approval_channel == null ? undefined : String(from.approval_channel).trim(),
    allowedApprovers: from.approval_users == null ? undefined : ids('approval_users'),
  };
  if ((approvals || (askFirst && anyTools)) && !approversOf(platform, { autoApproveTools: !askFirst, approvals, ownerUserId }).length) {
    throw new Error(`${place}.${approvals ? 'approval_users and approval_channel' : 'auto_approve_tools: false'}: the ${platform} bot asks in the chat before it runs a tool, `
      + 'and that takes Telegram, Slack or Discord and somebody who may approve (approval_users or owner_user_id). Set them, take the tools from the agents, or remove the field.');
  }

  const routes = reader.map(isUnset(from.routing) ? from.routes : from.routing, `${place}.routes`);
  const known = Object.keys(agents);
  const has = (id: unknown): id is string => known.includes(String(id));
  const wanted = routes.default ?? (has('default') ? 'default' : known[0]);
  if (!has(wanted)) return skip(`its default agent '${wanted}' does not exist.`);
  if (routes.default === undefined && !has('default') && known.length > 1) reader.note(`${place} has no default route, so the agent '${wanted}' answers.`);
  const route = (kind: 'dm' | 'group'): Agent | undefined => {
    if (isUnset(routes[kind]) || has(routes[kind])) return agents[routes[kind]];
    reader.note(`${place}.routes.${kind}: there is no agent '${routes[kind]}', so '${wanted}' answers.`);
    return undefined;
  };
  for (const kind of Object.keys(routes)) {
    if (!['dm', 'group', 'default'].includes(kind)) reader.note(`${place}.routes.${kind} has no effect in JavaScript. A bot knows dm, group and default.`);
  }

  const secrets = { app_token: secret('app_token'), signing_secret: secret('signing_secret'), verify_token: secret('verify_token'), app_secret: secret('app_secret') };
  const [dm, group] = [route('dm'), route('group')];
  const source = {
    ...pick(from, CHANNEL_FIELDS.filter((field) => !['enabled', 'routing', 'bindings'].includes(field))),
    ...Object.fromEntries(['allowed_users', 'allowlist', 'blocklist', 'allowed_channels', 'approval_users'].map((field) => [field, ids(field)])),
    token, ...secrets, unknown_user_policy: policy, session: scope, auto_approve_tools: askFirst ? false : undefined,
    routes: { default: String(wanted), dm: dm && String(routes.dm), group: group && String(routes.group) },
  };
  const bot = new Bot<string>(platform, {
    token,
    agent: agents[wanted] as BotAgent,
    routes: { dm, group },
    appToken: secrets.app_token, signingSecret: secrets.signing_secret, verifyToken: secrets.verify_token, appSecret: secrets.app_secret,
    phoneNumberId: from.phone_number_id ? String(from.phone_number_id) : undefined,
    mode: from.mode || undefined,
    webhookUrl: from.webhook_url || undefined,
    apiUrl: from.api_url || undefined,
    groupPolicy: from.group_policy || 'mention_only',
    allowedUsers, blocklist: ids('blocklist'), allowedChannels: ids('allowed_channels'),
    ...(policy && { unknownUserPolicy: policy as UnknownUserPolicy }),
    ownerUserId, autoApproveTools: askFirst ? false : undefined, approvals,
    allowSilence: reader.flag(from.allow_silence) || undefined,
    silenceToken: from.silence_token || undefined,
    sessionScope: scope === 'per_chat' ? 'per_chat' : 'per_user',
  });
  return { bot, source };
}

// ---- Gateway ------------------------------------------------------------------

const GATEWAY_FIELDS = [
  'host', 'port', 'auth_token', 'allowed_origins', 'max_connections', 'heartbeat_interval', 'session', 'session_config', 'hooks',
  'auth', 'auth_scopes', 'ssl_cert', 'ssl_key', 'approval_store',
];
type GatewayAddressOptions = Pick<GatewayConfigOptions, 'host' | 'port'>;

function readAddress(gateway: Fields, overrides: GatewayAddressOptions, reader: Reader): GatewayAddressOptions {
  const port = overrides.port ?? reader.number(gateway.port, 'gateway.port') ?? reader.number(process.env.GATEWAY_PORT, 'GATEWAY_PORT');
  if (port !== undefined && !(Number.isInteger(port) && port <= 65535)) throw new Error(`The port must be a whole number from 0 to 65535, not ${port}.`);
  return { host: overrides.host ?? (gateway.host || undefined), port };
}

/** Read the address of an existing gateway from a file, including its includes and variables. */
export async function readGatewayAddress(source: string, overrides: GatewayAddressOptions = {}): Promise<GatewayAddressOptions> {
  const { raw } = await readConfigFile(source);
  const reader = new Reader();
  const gateway = reader.map(raw.gateway, 'gateway');
  return readAddress(reader.fill(pick(gateway, ['host', 'port'])), overrides, reader);
}

const HOOK_FIELDS = [
  'path', 'agent', 'action', 'auth', 'message', 'session_key', 'idempotency_key', 'deliver_to', 'deliver_only', 'enabled', 'secret',
  'signature_header', 'signature_algo', 'signature_prefix', 'signature_scheme', 'timestamp_header', 'signature_tolerance_seconds',
  'signature_only', 'events', 'event_header',
];

/** Python parity: `_parse_auth_scopes`. The names below `auth_scopes` are tokens, so `${NAME}` counts there too. */
function readScopes(gateway: Fields, reader: Reader): Record<string, OperatorGrant> | undefined {
  const { tokens, ...rest } = reader.map(gateway.auth, 'gateway.auth');
  reader.unknown(rest, 'gateway.auth', ['tokens']);
  if (tokens != null && !Array.isArray(tokens)) throw new Error('gateway.auth.tokens must be a list.');
  const grants: Array<[string, unknown]> = tokens
    ? tokens.map((one: unknown, i: number) => {
      const { token, ...grant } = reader.map(one, `gateway.auth.tokens[${i}]`);
      return [reader.secret(token, `gateway.auth.tokens[${i}].token`), grant];
    })
    : Object.entries(reader.map(gateway.auth_scopes, 'gateway.auth_scopes')).map(([token, grant]) => [reader.fill(token), grant]);
  if (!grants.length) return undefined;
  // A token that is empty matches nobody. When all are, the gateway must not be open instead.
  const valid = grants.filter(([token]) => token);
  if (!valid.length) throw new Error('gateway: every token with scopes is empty. Is an environment variable not set?');
  return Object.fromEntries(valid) as Record<string, OperatorGrant>;
}

function readHooks(config: Fields, reader: Reader, sources: Fields): GatewayHook[] {
  const list = (value: unknown, place: string): Fields[] => {
    if (value == null) return [];
    if (Array.isArray(value)) return value.map((one, i) => reader.map(one, `${place}[${i}]`));
    // The longer form has settings next to the list.
    const { hooks, ...settings } = reader.map(value, place);
    reader.unknown(settings, place, []);
    return list(hooks, `${place}.hooks`);
  };
  const paths = new Set<string>();
  return [...list(config.hooks, 'hooks'), ...list(config.gateway?.hooks, 'gateway.hooks')].map((from) => {
    const place = `hooks.${from.path}`;
    const path = String(from.path ?? '').trim().replace(/^\/+|\/+$/g, '');
    if (paths.has(path)) reader.note(`${place} is there more than once. Only the last one counts.`);
    paths.add(path);
    reader.unknown(from, place, HOOK_FIELDS);
    const hook = Object.fromEntries(Object.entries(from).filter(([key]) => HOOK_FIELDS.includes(key)).map(([key, value]) => {
      if (key === 'path') return [key, path];
      if (value !== null && (key === 'auth' || key === 'secret')) return [key, reader.secret(value, `${place}.${key}`)];
      if (['deliver_only', 'enabled', 'signature_only'].includes(key) && typeof value === 'string') return [camel(key), reader.flag(value)];
      if (key === 'signature_tolerance_seconds') return [camel(key), reader.number(value, `${place}.${key}`)];
      // An agent or a key may be written as a number.
      return [camel(key), typeof value === 'number' ? String(value) : value];
    })) as unknown as GatewayHook;
    sources[path] = { ...pick(from, HOOK_FIELDS), auth: hook.auth, secret: hook.secret };
    // Hidden, so that printing the settings does not show them.
    return setHidden(hook, Object.fromEntries((['auth', 'secret'] as const).filter((key) => key in hook).map((key) => [key, hook[key]])));
  });
}

/**
 * Read a `gateway.yaml`, or the same settings as an object, without starting
 * anything. Throws when the file cannot be used.
 */
export async function readGatewayConfig(source: string | Record<string, unknown>, options: GatewayConfigOptions = {}): Promise<GatewayConfig> {
  const reader = new Reader();
  const files = new Set<string>();
  const { raw, directory } = typeof source === 'string'
    ? await readConfigFile(source, (path) => {
      files.add(path);
      options.onFile?.(path);
    })
    : { raw: source, directory: undefined };
  const config: Fields = reader.fill(raw);

  for (const field of ['platforms', 'platform']) {
    if (!isUnset(config[field])) throw new Error(`'${field}' at the top of the file is the form of an older bot.yaml. Write the bots below 'channels:'.`);
  }
  // `agent` and `routing` are what older programs read, next to `agents` and `routes`.
  reader.unknown(config, '', ['config_version', 'gateway', 'agent', 'agents', 'channels', 'routing', 'access_groups', 'hooks', 'guardrails', 'provider']);
  const agentsFrom = reader.map(isUnset(config.agents) && isMap(config.agent) ? { default: config.agent } : config.agents, 'agents');
  if (!Object.keys(agentsFrom).length) throw new Error("The file has no agents. Add one below 'agents:'.");

  const gateway = reader.map(config.gateway, 'gateway');
  reader.unknown(gateway, 'gateway', GATEWAY_FIELDS);
  for (const [field, instead] of [
    ['ssl_cert', 'Put a proxy with a certificate in front of it'], ['ssl_key', 'Put a proxy with a certificate in front of it'],
  ]) {
    if (!isUnset(gateway[field])) throw new Error(`gateway.${field} is not supported in JavaScript, and the gateway does not start without what it protects. ${instead}.`);
  }
  const authScopes = readScopes(gateway, reader);
  if (gateway.auth_token != null && !reader.secret(gateway.auth_token, 'gateway.auth_token')) {
    throw new Error('gateway.auth_token is there but empty. Is an environment variable not set?');
  }
  const session = { ...reader.map(gateway.session_config, 'gateway.session_config'), ...reader.map(gateway.session, 'gateway.session') };
  reader.unknown(session, 'gateway.session', ['timeout']);

  const provider = reader.map(config.provider, 'provider');
  reader.unknown(provider, 'provider', ['model']);
  const guardrails = reader.map(config.guardrails, 'guardrails');
  reader.unknown(guardrails, 'guardrails', ['registry']);
  const defaults = { model: provider.model, guardrails: Object.values(reader.map(guardrails.registry, 'guardrails.registry')).filter(isMap) };

  const sources: Pick<GatewaySources, 'agents' | 'channels' | 'hooks'> = { agents: Object.create(null), channels: Object.create(null), hooks: Object.create(null) };
  const agents: Record<string, Agent> = Object.create(null);
  for (const [id, from] of Object.entries(agentsFrom)) {
    ({ agent: agents[id], source: sources.agents[id] } = await readAgent(id, reader.map(from, `agents.${id}`), defaults, reader, options));
  }

  const channels: Record<string, Bot> = Object.create(null);
  const groups = reader.map(config.access_groups, 'access_groups');
  const anyTools = Object.values(agentsFrom).some((from) => !isUnset(from?.tools));
  for (const [name, from] of Object.entries(reader.map(config.channels, 'channels'))) {
    const read = readChannel(name, reader.map(from, `channels.${name}`), { agents, groups, anyTools }, reader);
    if (read) ({ bot: channels[name], source: sources.channels[name] } = read);
  }

  const hooks = readHooks(config, reader, sources.hooks);
  for (const { path, agent, deliverTo } of hooks) {
    if (agent && !agents[agent]) reader.note(`hooks.${path}: there is no agent '${agent}', so it answers with an error.`);
    const channel = deliverTo?.split(':')[0].trim();
    if (channel && !channels[channel]) reader.note(`hooks.${path}: there is no channel '${channel}' to deliver to.`);
  }

  const read = (field: string) => reader.number(gateway[field], `gateway.${field}`);
  const address = readAddress(gateway, options, reader);
  const { port } = address;
  const timeout = reader.number(session.timeout, 'gateway.session.timeout');
  const store = gateway.approval_store;
  if (!isUnset(store) && typeof store !== 'string') throw new Error('gateway.approval_store must be the path of a file.');
  // Beside the gateway.yaml, so that a start from another directory finds the same file.
  const storeFile = store && directory && !/^~(?=$|[\\/])/.test(store) ? resolve(directory, store) : store;
  const settings: WebSocketGatewayOptions = {
    ...address, agents, hooks,
    allowedOrigins: gateway.allowed_origins == null ? undefined : reader.ids(gateway.allowed_origins, 'gateway.allowed_origins', {}),
    maxConnections: read('max_connections'),
    heartbeatInterval: read('heartbeat_interval') || undefined,
    // 0 is "never" in Python.
    sessionTimeout: timeout === 0 ? Infinity : timeout,
    approvalStore: storeFile ? new (await import('../approval/sqlite-store')).ApprovalStore(storeFile) : undefined,
  };
  const authToken = gateway.auth_token == null ? undefined : reader.secret(gateway.auth_token, 'gateway.auth_token');
  setHidden(settings, { authScopes, authToken });
  const gatewaySource = {
    ...pick(gateway, GATEWAY_FIELDS.filter((field) => !['hooks', 'session_config', 'auth_scopes', 'ssl_cert', 'ssl_key'].includes(field))),
    // What counts is the address in use, whatever the file says next to `--port`.
    host: settings.host === '127.0.0.1' ? undefined : settings.host, port: port === 8765 ? undefined : port,
    auth_token: authToken, session: timeout === undefined ? undefined : { timeout },
    // As one text: the names in it are tokens, which must not become part of a path.
    auth: undefined, [gateway.auth?.tokens ? 'auth' : 'auth_scopes']: authScopes && JSON.stringify(authScopes),
  };
  const secrets = [...new Set([...reader.secrets, ...Object.keys(authScopes ?? {})])];
  return setHidden({ options: settings, channels, notes: reader.notes, problems: reader.problems, files: [...files] } as GatewayConfig, {
    sources: { ...sources, gateway: gatewaySource, secrets },
  });
}

/**
 * The gateway that a `gateway.yaml` describes. Call `start()` on it. What has no effect is logged.
 * After a change: `gateway.reload(() => readGatewayConfig('gateway.yaml'))`. `watchGatewayConfig` in
 * `praisonai/gateway/watch` says when there is one.
 */
export async function gatewayFromConfig(source: string | Record<string, unknown>, options: GatewayConfigOptions = {}): Promise<WebSocketGateway> {
  const config = await readGatewayConfig(source, options);
  const { notes } = config;
  if (notes.length) void Logger.warnAlways(`Gateway configuration:\n${notes.map((note) => `  - ${note}`).join('\n')}`);
  return makeGateway(config);
}

export function makeGateway(config: Pick<GatewayConfig, 'options' | 'channels'> & Partial<GatewayConfig>): WebSocketGateway {
  const gateway = new WebSocketGateway(config.options);
  for (const [name, bot] of Object.entries(config.channels)) gateway.addChannel(bot, undefined, name);
  gateway['loaded'] = config.sources && (config as GatewayConfig);
  return gateway;
}
