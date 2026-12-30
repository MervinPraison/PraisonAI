/**
 * Give a running gateway the parts of a changed `gateway.yaml`, without a restart.
 *
 * ```ts
 * const status = await gateway.reload(() => readGatewayConfig('gateway.yaml'));
 * if (status.error) console.error(status.error);
 * ```
 *
 * Python parity: `reload_config` in praisonai_bot/gateway/server.py, and
 * `classify_reload` and `ReloadStatus` of praisonaiagents/gateway. Two things are
 * kinder here: an agent that did not change keeps its conversations, and the bot
 * from before keeps running until the platform accepted the new one. Whom the file
 * does not let in any more gets no answer from the one from before either. This
 * file is loaded by the first reload.
 */
import type { Bot } from '../bots/bot';
import type { BotAgent } from '../bots/chat-bot';
import { redactError, redactText } from '../observability/redact';
import { Logger } from '../utils/logger';
import type { GatewayConfig, GatewaySources } from './config';
import { checkHook, type GatewayHook } from './hooks';

/** What a change needs: nothing, one bot anew, the agents anew, or a restart. */
export type ReloadScope = 'hot' | 'channel' | 'agents' | 'full';

export interface ReloadStatus {
  /** Whether the file is watched for changes. */
  watcher: 'active' | 'disabled';
  /** `'failed'` when not all of the last configuration is in use. */
  last_result: 'ok' | 'failed' | 'no_changes' | 'never';
  /** Seconds since 1970, as in Python. */
  last_at: number | null;
  /** What the last reload put to use, such as `agents.support.instructions`. Also when another part failed. */
  changed_paths: string[];
  /** Why the rest is not in use. It never holds a token. */
  error: string | null;
}

/** What a changed setting needs. `path` as in `channels.telegram.token`. What is not known needs a restart. */
export function classifyReload(path: string): ReloadScope {
  const [part, name] = path.split('.');
  if (['agents', 'provider', 'guardrails'].includes(part)) return 'agents';
  return ['channels', 'hooks', 'access_groups'].includes(part) && name ? 'channel' : 'full';
}

const isMap = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === 'object' && !Array.isArray(value);

/** The settings that differ, as `a.b.c`. What was added or taken out is one path. A list counts as one value. */
export function changedPaths(before: unknown, after: unknown): string[] {
  return differences(before, after, '').sort();
}

function differences(before: unknown, after: unknown, place: string): string[] {
  if (isMap(before) && isMap(after)) {
    return [...new Set([...Object.keys(before), ...Object.keys(after)])]
      .flatMap((key) => differences(before[key], after[key], place ? `${place}.${key}` : key));
  }
  const same = Array.isArray(before) && Array.isArray(after)
    ? before.length === after.length && before.every((one, i) => !differences(one, after[i], '').length)
    : Object.is(before, after);
  return same ? [] : [place];
}

/** What a reload reads and changes of its gateway. */
export interface ReloadHost {
  agents: Map<string, BotAgent>;
  channels: Map<string, Bot>;
  addChannel(bot: Bot, name: string): void;
  registerHook(hook: GatewayHook): void;
  unregisterHook(path: string): void;
  status: ReloadStatus;
  isRunning(): boolean;
  /** Settles when a start that goes on is over. */
  started(): Promise<unknown> | undefined;
}

type Source = Record<string, any>;
interface Channel { bot: Bot; source: Source }
interface Swap extends Channel {
  name: string;
  before?: Bot;
  known?: Channel;
  /** Whether other people may write now. */
  access: boolean;
  why?: string;
}

/** The longest wait for a platform. A bot goes on connecting after it. */
const PLATFORM_MS = 30_000;
/** For the answers that a bot was writing when another one took its place. */
const LAST_ANSWERS_MS = 30_000;
/** Settings that say who may write, or approve a tool. After a change of these nobody gets an answer under the old ones. */
const ACCESS = ['allowed_users', 'allowlist', 'blocklist', 'allowed_channels', 'unknown_user_policy', 'owner_user_id', 'group_policy', 'approval_users', 'approval_channel'];
const LATE: unique symbol = Symbol('late');

/** What `work` gives, or LATE when it takes too long or the gateway stops. */
function within<T>(work: Promise<T>, signal: AbortSignal, ms?: number): Promise<T | typeof LATE> {
  return new Promise((resolve, reject) => {
    const late = () => end(() => resolve(LATE));
    const timer = ms === undefined ? undefined : setTimeout(late, ms);
    const end = (settle: () => void) => {
      clearTimeout(timer);
      signal.removeEventListener('abort', late);
      settle();
    };
    signal.addEventListener('abort', late, { once: true });
    work.then((value) => end(() => resolve(value)), (error) => end(() => reject(error)));
    if (signal.aborted) late();
  });
}

const reasonOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

export class GatewayReloads {
  /** What runs now, with what it was made from. */
  private agents = new Map<string, { agent: BotAgent; source: Source }>();
  private channels = new Map<string, Channel>();
  private hooks: Source = {};
  /** Of the start: a reload does not change these. */
  private readonly gateway: Source;
  private problems: string[] = [];
  private secrets: string[] = [];

  private tail: Promise<unknown> = Promise.resolve();
  private halt = new AbortController();
  /** Bots that are offline and write their last answers. */
  private readonly leaving = new Set<Bot>();

  constructor(private readonly host: ReloadHost, loaded?: GatewayConfig) {
    this.gateway = loaded?.sources.gateway ?? {};
    if (!loaded) return;
    const { sources, options, channels } = loaded;
    for (const [id, source] of Object.entries(sources.agents)) this.agents.set(id, { agent: agentsOf(options)[id], source });
    for (const [name, source] of Object.entries(sources.channels)) this.channels.set(name, { bot: channels[name], source });
    this.hooks = sources.hooks;
    this.problems = loaded.problems;
    this.secrets = sources.secrets;
  }

  /** One after another. Never rejects: what went wrong is in the status. */
  reload(next: GatewayConfig | (() => Promise<GatewayConfig>)): Promise<ReloadStatus> {
    const run = this.tail.then(() => this.run(next));
    this.tail = run;
    return run;
  }

  /** The gateway stops: wait for nothing any more, and leave no bot online. */
  async stop(): Promise<void> {
    this.halt.abort();
    this.halt = new AbortController();
    await Promise.all([...this.leaving].map((bot) => bot.stop()));
    await this.tail;
  }

  private async run(next: GatewayConfig | (() => Promise<GatewayConfig>)): Promise<ReloadStatus> {
    const { signal } = this.halt;
    const applied: string[] = [];
    const errors: string[] = [];
    let secrets = this.secrets;
    try {
      const config = typeof next === 'function' ? await within(next(), signal) : next;
      if (config === LATE) throw new Error('The gateway was stopped.');
      if (!config?.sources) throw new Error('reload() takes what readGatewayConfig() returns.');
      secrets = [...new Set([...secrets, ...config.sources.secrets])];
      config.options.hooks?.forEach(checkHook);
      const problems = config.problems.filter((one) => !this.problems.includes(one));
      if (problems.length) throw new Error(problems.join(' '));

      const starting = this.host.started();
      if (starting) await within(starting.catch(() => undefined), signal, PLATFORM_MS);
      await this.apply(config, signal, applied, errors);
      this.problems = config.problems;
      this.secrets = secrets;
    } catch (error) {
      errors.push(reasonOf(error));
    }
    const { status } = this.host;
    status.last_result = errors.length ? 'failed' : applied.length ? 'ok' : 'no_changes';
    status.last_at = Date.now() / 1000;
    status.changed_paths = [...new Set(applied)].sort();
    status.error = errors.length ? withoutSecrets(errors.join(' '), secrets) : null;
    return { ...status };
  }

  private async apply({ options, channels, sources }: GatewayConfig, signal: AbortSignal, applied: string[], errors: string[]): Promise<void> {
    const { host } = this;
    const swaps: Swap[] = [];
    const kept = new Map<string, Channel>();
    for (const [name, source] of Object.entries(sources.channels)) {
      const known = this.channels.get(name);
      const bot = channels[name];
      if (known && !changedPaths({ ...known.source, routes: 0 }, { ...source, routes: 0 }).length) {
        known.bot.limitTo();
        kept.set(name, { bot: known.bot, source });
        continue;
      }
      const access = !known || ACCESS.some((field) => changedPaths(known.source[field], source[field]).length);
      swaps.push({ name, source, bot, known, access, before: host.channels.get(name) });
      bot.limitTo();
      // Whom the file does not let in any more gets no answer from now on, also when the new bot cannot take over.
      known?.bot.limitTo(access ? bot : undefined);
    }
    // A channel that the file does not have any more waits for no platform either.
    const removing = [...this.channels].filter(([name]) => !(name in sources.channels)).map(async ([name, { bot }]) => {
      applied.push(`channels.${name}`);
      if (host.channels.get(name) !== bot) return; // The program took it out, or put another one there.
      host.channels.delete(name);
      if (await within(this.takeOffline(bot), signal) === LATE) {
        // Shutdown cancels the removed bot even if its transport is still disconnecting.
        void bot.stop().catch(() => undefined);
      } else this.letGo(bot, true);
    });
    for (const path of Object.keys(this.hooks)) if (!(path in sources.hooks)) {
      host.unregisterHook(path);
      applied.push(`hooks.${path}`);
    }
    // The bots from before stay online until the platform knows the new ones.
    if (host.isRunning()) await Promise.all(swaps.map(async (swap) => { swap.why = await this.refusal(swap.bot, signal); }));

    // From here to the first `await` nothing else runs, so nobody sees half of the change.
    const agentsBefore = this.agents;
    const agents = this.swapAgents(options, sources, applied);
    for (const hook of options.hooks ?? []) {
      const paths = changedPaths({ [hook.path]: this.hooks[hook.path] }, { [hook.path]: sources.hooks[hook.path] });
      if (paths.length) host.registerHook(hook);
      applied.push(...paths.map((path) => `hooks.${path}`));
    }
    this.hooks = sources.hooks;

    const next = new Map<string, Channel>();
    for (const [name, channel] of kept) {
      const known = this.channels.get(name)!;
      const { routes } = known.source;
      const same = ['default', 'dm', 'group'].every((kind) => agentsBefore.get(routes[kind])?.agent === agents.get(channel.source.routes[kind]));
      const why = same ? undefined : route(channel, agents);
      if (why === undefined) applied.push(...routePaths(name, known, channel));
      else errors.push(`channels.${name}: ${why}`);
      next.set(name, why === undefined ? channel : known);
    }
    for (const swap of swaps) {
      const unfit = route(swap, agents);
      swap.why ??= unfit;
      if (swap.why === undefined) continue;
      errors.push(`channels.${swap.name}: the new bot was refused${swap.before?.isRunning ? `, so the one from before runs on${forWhom(swap)}` : ''}: ${swap.why}`);
      if (swap.known) next.set(swap.name, this.keep(swap, agents, applied));
    }
    const accepted = swaps.filter((swap) => swap.why === undefined);
    this.channels = next;

    // All go offline before one goes online: two of Telegram's bots cannot read one token, and a channel may only have a new name.
    await Promise.all([...removing, ...accepted.map(({ before }) => before && this.takeOffline(before))]);
    await Promise.all(accepted.map(async (swap) => {
      const { name, source, bot, before, known } = swap;
      this.leaving.delete(bot); // A program can give a configuration again whose bot still writes.
      host.addChannel(bot, name);
      const failure = host.isRunning() ? await this.bringOnline(bot, name, signal) : undefined;
      if (failure === LATE) errors.push(`channels.${name}: the new bot has not connected yet. It goes on trying.`);
      if (failure === undefined || failure === LATE) {
        next.set(name, { bot, source });
        applied.push(...changedPaths({ [name]: known?.source }, { [name]: source }).map((path) => `channels.${path}`));
        // `limitTo` has cancelled the answers for those who may not write any more.
        if (before) this.letGo(before, !known);
        return;
      }
      host.channels.delete(name);
      let then = '';
      if (before) {
        host.channels.set(name, before);
        const again = host.isRunning() ? await this.bringOnline(before, name, signal) : undefined;
        then = again === undefined || again === LATE ? `, so the one from before runs again${forWhom(swap)}` : `, and the one from before did not start again (${again})`;
      }
      if (known) next.set(name, this.keep(swap, agents, applied));
      errors.push(`channels.${name}: the new bot did not start${then}: ${failure}`);
    }));

    const restart = changedPaths({ gateway: this.gateway }, { gateway: sources.gateway }).filter((path) => classifyReload(path) === 'full');
    if (restart.length) errors.push(`Restart the gateway to use the new ${restart.join(', ')}.`);
  }

  /** An unchanged agent stays the object it is, because the conversations belong to it. A turn that runs ends with the agent it began with. */
  private swapAgents(options: GatewayConfig['options'], sources: GatewaySources, applied: string[]): Map<string, BotAgent> {
    const { host, agents: before } = this;
    const after: typeof before = new Map();
    const served = new Map<string, BotAgent>();
    for (const [id, source] of Object.entries(sources.agents)) {
      const known = before.get(id);
      const paths = changedPaths({ [id]: known?.source }, { [id]: source });
      applied.push(...paths.map((path) => `agents.${path}`));
      const agent = known && !paths.length ? known.agent : agentsOf(options)[id];
      after.set(id, { agent, source });
      // What the program itself did with an agent stays until its settings change.
      const now = paths.length ? agent : host.agents.get(id);
      if (now) served.set(id, now);
    }
    for (const [id, agent] of host.agents) if (!after.has(id) && before.get(id)?.agent !== agent) served.set(id, agent);
    applied.push(...[...before.keys()].filter((id) => !after.has(id)).map((id) => `agents.${id}`));
    // In the order of the file: the first one answers where none is named.
    host.agents.clear();
    served.forEach((agent, id) => host.agents.set(id, agent));
    this.agents = after;
    return new Map([...after].map(([id, { agent }]) => [id, agent]));
  }

  /** The bot from before, with the agents and routes of now. It keeps its own when it may not have these: `auto_approve_tools: false`. */
  private keep({ name, known, source }: Swap, agents: Map<string, BotAgent>, applied: string[]): Channel {
    const channel = { bot: known!.bot, source: { ...known!.source, routes: source.routes } };
    if (route(channel, agents) !== undefined) return known!;
    applied.push(...routePaths(name, known!, channel));
    return channel;
  }

  /** Why the platform does not take this bot, or undefined when it does. */
  private async refusal(bot: Bot, signal: AbortSignal): Promise<string | undefined> {
    const ask = async () => {
      const adapter = await bot.adapter();
      await adapter['ready']?.();
    };
    try {
      const answer = await within(ask(), signal, PLATFORM_MS);
      return answer === LATE && !signal.aborted ? `${bot.platform} did not answer.` : undefined;
    } catch (error) {
      return reasonOf(error);
    }
  }

  /** Why it did not start, LATE when that is not known yet, or undefined. */
  private async bringOnline(bot: Bot, name: string, signal: AbortSignal): Promise<string | typeof LATE | undefined> {
    const start = bot.start({ server: false }).then(() => (this.host.isRunning() ? undefined : bot.stop()));
    try {
      if (await within(start, signal, PLATFORM_MS) === LATE) {
        start.catch((error) => void Logger.error(`Gateway: the ${name} bot did not start:`, redactError(error)));
        if (!signal.aborted) return LATE;
      }
      return undefined;
    } catch (error) {
      return reasonOf(error);
    }
  }

  private async takeOffline(bot: Bot): Promise<void> {
    await bot.stop({ answers: 'finish' }).catch((error) => void Logger.error(`Gateway: a ${bot.platform} bot did not stop cleanly:`, redactError(error)));
  }

  /** Let an offline bot finish its last answers, or cancel them. Nothing waits for it: a tool may not stop when it is told to. */
  private letGo(bot: Bot, cancel: boolean): void {
    this.leaving.add(bot);
    const timer = setTimeout(() => this.leaving.has(bot) && void bot.stop().catch(() => undefined), cancel || !this.host.isRunning() ? 0 : LAST_ANSWERS_MS);
    timer.unref?.();
    void bot.adapter().then((adapter) => adapter.idle?.()).catch(() => undefined).then(() => {
      clearTimeout(timer);
      this.leaving.delete(bot);
    });
  }
}

const agentsOf = (options: GatewayConfig['options']): Record<string, BotAgent> => options.agents as Record<string, BotAgent>;

/** Point a bot at the agents that are used now, or say why it may not have them. */
function route({ bot, source: { routes } }: Channel, agents: Map<string, BotAgent>): string | undefined {
  try {
    bot.setAgent(agents.get(routes.default)!, { dm: agents.get(routes.dm), group: agents.get(routes.group) });
    return undefined;
  } catch (error) {
    return reasonOf(error);
  }
}

const routePaths = (name: string, before: Channel, after: Channel): string[] =>
  changedPaths(before.source.routes, after.source.routes).map((path) => `channels.${name}.routes.${path}`);

const forWhom = ({ access, known }: Swap): string => (access && known ? ', for those whom both let in' : '');

function withoutSecrets(text: string, secrets: string[]): string {
  // The longest first: one can be the beginning of another. Below three characters it would take words apart.
  const known = secrets.filter((secret) => secret.length > 2).sort((a, b) => b.length - a.length);
  return redactText(known.reduce((shown, secret) => shown.split(secret).join('[REDACTED]'), text));
}
