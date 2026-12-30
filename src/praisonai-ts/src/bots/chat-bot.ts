/**
 * The part that is the same on every chat platform: who may write, when a group
 * message is for the bot, commands, one conversation per chat, and the answer.
 *
 * Adapters (telegram.ts, discord.ts, slack.ts, whatsapp.ts) turn a platform
 * event into an {@link IncomingChatMessage} and hand it to {@link ChatBot.receive};
 * sending, chunking and retries come from {@link BasePlatformAdapter}.
 */
import { AgentSessions, type ChatAgent } from '../os/agent-sessions';
import { isSdkAgent, isSdkTeam } from '../agent/fork';
import type { Agent } from '../agent/simple';
import { redactError } from '../observability/redact';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import { timerDelay } from '../utils/timers';
import { BasePlatformAdapter, classifySendError, type SendResult } from './base';
import { APPROVAL_DATA, approversOf, handlersFor, isApprover, NOT_AUTHORIZED, NOT_OPEN } from './approvals';
import type { ApprovalPlatform } from './chat-approval';
import { BotConfig, type BotConfigOptions } from './config';
import { startWebhookServer, type WebhookContext, type WebhookHandler, type WebhookServer } from './http';
import { PairingStore } from './pairing';
import { ChatCommandInfo, type ChatCommandProtocol } from './protocols';
import { requireToolApproval } from './tool-approval';
import type { BotApprovals } from './turn-approvals';

/** One message a person sent, in the same shape for every platform. */
export interface IncomingChatMessage {
  /** The platform's id of the message. A message that is delivered twice is answered once. */
  id: string;
  /** Where the answer goes. */
  chatId: string;
  /** Thread or topic inside the chat. It is a conversation of its own. */
  threadId?: string;
  userId: string;
  /** Other ids of the same user on this platform. A list that has any of the ids has the user. */
  otherIds?: string[];
  userName?: string;
  /** The text without the mention of the bot. Empty for a picture, voice note or file. */
  text: string;
  /** More people than this user and the bot can read the chat. */
  isGroup: boolean;
  /** The bot was named, or one of its messages was answered. */
  mentioned: boolean;
  /** The platform's own event. */
  raw?: unknown;
}

/**
 * Answer a message yourself. Return text to send it, `null` when nothing should
 * be sent, or nothing at all to leave the message to the agent.
 */
export type ChatMessageHandler = (message: IncomingChatMessage) => unknown;

/** A command such as `/status`. Text it returns is sent as the answer. */
export type ChatCommandHandler = (message: IncomingChatMessage, args: string) => unknown;

/** A button that a person pressed below a message of the bot. */
export interface ChatAction {
  /** The platform's id of the press. */
  id: string;
  userId: string;
  userName?: string;
  /** Empty when the platform does not say it. No approval is given with such a button. */
  chatId: string;
  /** The message with the button. Empty when the platform does not say it. */
  messageId: string;
  /** What the button stands for. */
  data: string;
}

/**
 * Take a pressed button. Text is shown to the person who pressed it, and to
 * nobody else; '' shows nothing; `undefined` leaves the button to other handlers.
 *
 * Everybody who sees a message can press its buttons, also people the bot does not answer:
 * only the `blocklist` is checked before. Look at `action.userId` when a button is not for all.
 * Answer quickly, as Discord waits three seconds.
 */
export type ChatActionHandler = (action: ChatAction) => string | undefined | Promise<string | undefined>;

/** Where a bot asks before a tool runs, and who may answer. */
export interface BotApprovalOptions {
  /**
   * One chat for all questions. Default: the chat the message came from. In a private chat with
   * somebody who may not approve, the first of those who may is asked in a private chat instead.
   */
  chatId?: string;
  /**
   * User ids that may approve. Default: the variable `TELEGRAM_APPROVERS` (or the name of the other
   * platform), else `ownerUserId`, else the person whose private chat `chatId` is. Those in
   * `allowedUsers` may write to the bot, which does not mean that they may approve.
   */
  allowedApprovers?: string[];
  /** Seconds until a question without an answer counts as no. Default: 300. */
  timeout?: number;
}

/** Anything with `chat()`: an Agent, an AgentTeam, or your own object. */
export interface BotAgent {
  name?: string;
  chat(message: string, ...rest: any[]): Promise<unknown>;
}

export interface ChatBotOptions extends BotConfigOptions {
  /** Answers the messages. Each chat talks to its own copy of an `Agent`. */
  agent?: BotAgent;
  /** Another agent for direct messages or for groups. */
  routes?: { dm?: BotAgent; group?: BotAgent };
  /** Settings made elsewhere; options written next to it win. */
  config?: BotConfig | BotConfigOptions;
  /** User ids that never get an answer, whatever else allows them. */
  blocklist?: string[];
  /** One conversation per chat (default), or one for each user in a chat. */
  sessionScope?: 'per_chat' | 'per_user';
  /** Conversations kept in memory. Default: 1000. Give the agent a `db` to keep them for good. */
  maxSessions?: number;
  /**
   * Ask in the chat, with buttons, before a tool runs that needs an approval. With
   * `autoApproveTools: false` that is every tool. An agent with an `ApprovalManager` keeps it.
   * Without this setting, `autoApproveTools: false` asks the owner of the bot, unless the program
   * has a backend or handler for approvals.
   */
  approvals?: BotApprovalOptions;
  /** Where approved users are kept. Default: the file the Python gateway uses. */
  pairingStore?: PairingStore;
  /** Address the webhook server listens on. Default: 127.0.0.1. */
  webhookHost?: string;
}

export interface BotStartOptions {
  /** False when another server, such as the gateway, passes requests to `webhook`. Default: true. */
  server?: boolean;
}

export interface BotStopOptions {
  /**
   * What happens to answers being written. `'finish'` takes the bot offline and lets them go out
   * after `stop()` returned; `idle()` waits for them, and a second `stop()` cancels them. Default: `'cancel'`.
   */
  answers?: 'cancel' | 'finish';
}

/** The settings that say who may write, and when a group message is for the bot. */
export type BotAccess = Pick<ChatBotOptions, 'allowedUsers' | 'blocklist' | 'allowedChannels' | 'ownerUserId' | 'unknownUserPolicy' | 'groupPolicy'>;

/** Settings of BotConfig that the JavaScript bots do not act on. Asking for one is said out loud. */
const NOT_SUPPORTED: Array<keyof BotConfigOptions> = [
  'pollingInterval', 'defaultTools', 'debounceMs', 'ackEmoji', 'doneEmoji', 'ackScope', 'busyAck', 'threadThreshold',
  'workspaceDir', 'workspaceAccess', 'workspaceScope', 'streaming', 'streamEditIntervalMs',
];

const GROUP_POLICIES = ['respond_all', 'mention_only', 'command_only', 'observe'];
const SILENCE = new Set(['NO_REPLY', '[SILENT]', 'SILENT']);
const REMEMBERED_IDS = 2000;

/** The settings, from `config` and from the options written next to it. */
export function readBotConfig(options: ChatBotOptions): BotConfig {
  const { agent: _a, routes: _r, config, blocklist: _b, sessionScope: _s, maxSessions: _m, pairingStore: _p, webhookHost: _w, approvals: _q, ...own } = options;
  const written = Object.fromEntries(Object.entries(own).filter(([, value]) => value !== undefined));
  return new BotConfig({ ...(config as BotConfigOptions | undefined), ...written });
}

export abstract class ChatBot extends BasePlatformAdapter implements ChatCommandProtocol {
  /** 'telegram', 'discord', 'slack' or 'whatsapp'. Pairings are kept per platform. */
  abstract readonly platform: string;
  /** The bot's own id on the platform, known once it started. */
  botUserId = '';
  /** The bot's own name on the platform, known once it started. */
  botName = '';
  declare readonly config: BotConfig;
  declare protected options: ChatBotOptions;

  /** The webhook of the platform, where it has one. */
  readonly webhook?: WebhookHandler;
  /** How often "typing" is shown again while the agent works. */
  protected readonly typingEveryMs: number = 4000;
  /** Users who may write without an entry when no list or policy was written (WhatsApp, as in Python). */
  protected readonly openByDefault: boolean = false;

  private declare agent: BotAgent | undefined;
  /** Whether `unknownUserPolicy` was written, and is not just the default. */
  private declare readonly policyWritten: boolean;
  /** Who may write has to be let in by these as well. */
  private declare limit: BotAccess | undefined;
  private declare readonly sessions: AgentSessions;
  private declare readonly commands: Map<string, { info: ChatCommandInfo; run: ChatCommandHandler }>;
  private declare readonly handlers: ChatMessageHandler[];
  private declare readonly actionHandlers: ChatActionHandler[];
  private declare turnApprovals: Promise<BotApprovals> | undefined;
  private declare readonly seen: Set<string>;
  private declare readonly warned: Set<string>;
  /** The turns of each conversation, with the message they answer. */
  private declare readonly active: Map<string, Map<AbortController, IncomingChatMessage>>;
  private declare readonly lastUsed: Map<string, number>;
  private declare readonly work: Set<Promise<unknown>>;
  private declare store: PairingStore | undefined;
  /** Fires when the bot stops, so that a failed answer is not sent again. */
  private declare stopping: AbortController;
  /** Ends each wait of {@link sleep}. One listener per wait on the signal makes Node 18 and 20 warn of a leak. */
  private declare readonly waits: Set<() => void>;
  private declare finish: ((error?: unknown) => void) | undefined;
  private declare finished: Promise<void> | undefined;
  /** Settles when the last `start()` is over, also one that was stopped. */
  private declare connecting: Promise<unknown> | undefined;
  private declare identified: Promise<void> | undefined;
  private declare server: WebhookServer | undefined;
  private declare ownServer: boolean;
  /** Offline, and still writing its last answers. */
  private declare leaving: boolean;

  constructor(options: ChatBotOptions = {}) {
    super();
    const config = readBotConfig(options);
    // A BotConfig object has a value for every setting, so only the options next to it count as written.
    const written: BotConfigOptions = options.config instanceof BotConfig ? options : { ...options.config, ...options };
    setHidden(this, {
      options, config, policyWritten: written.unknownUserPolicy !== undefined, limit: undefined, agent: options.agent, store: options.pairingStore,
      sessions: new AgentSessions(options.maxSessions ?? 1000, 'Bot'), commands: new Map(), handlers: [], actionHandlers: [], turnApprovals: undefined, seen: new Set(),
      warned: new Set(), active: new Map(), lastUsed: new Map(), work: new Set(), stopping: new AbortController(), waits: new Set(),
      finish: undefined, finished: undefined, connecting: undefined, identified: undefined, server: undefined, ownServer: true, leaving: false,
    });
    if (options.agent && typeof options.agent.chat !== 'function') {
      throw new Error('A bot needs an agent with a chat() method, such as an Agent or an AgentTeam.');
    }
    if (!GROUP_POLICIES.includes(config.groupPolicy)) {
      throw new Error(`groupPolicy must be one of: ${GROUP_POLICIES.join(', ')}. Got: ${config.groupPolicy}`);
    }
    if (!['queue', 'interrupt'].includes(config.busyMode)) {
      throw new Error(`busyMode must be 'queue' or 'interrupt'. '${config.busyMode}' is not available in JavaScript yet.`);
    }
    requireToolApproval(config, this.asksInChat, options.agent, options.routes?.dm, options.routes?.group);
    this.maxRetries = config.retryAttempts;
    // Of a BotConfig object, what differs from the default was written.
    const plain = options.config instanceof BotConfig ? new BotConfig() : config;
    const ignored = NOT_SUPPORTED.filter((name) => config[name] !== false && config[name] !== 0
      && (written[name] !== undefined || String(config[name]) !== String(plain[name])));
    if (ignored.length) void Logger.warnAlways(`Bot: these settings have no effect in JavaScript yet: ${ignored.join(', ')}.`);
    this.addBuiltInCommands();
  }

  // ---- Running ------------------------------------------------------------

  /** Whether the bot is started. */
  get isRunning(): boolean {
    return this.finished !== undefined;
  }

  /** Go online. Resolves once the bot receives messages; rejects when the platform refuses the token. */
  async start(options: BotStartOptions = {}): Promise<void> {
    if (this.finished) return;
    this.ownServer = options.server ?? true;
    this.leaving = false;
    const online = this.finished = new Promise<void>((resolve, reject) => {
      this.finish = (error) => (error === undefined ? resolve() : reject(error as Error));
    });
    // run() reports a later failure; without run() it was already logged.
    online.catch(() => undefined);
    await (this.connecting = this.goOnline(online, this.connecting));
    if (this.finished !== online) return;
    const c = this.config;
    if (this.agent && !this.openToNewUsers && !c.allowedUsers.length && !c.ownerUserId && c.unknownUserPolicy === 'deny'
      && !this.pairing().listPaired().some((p) => p.channelType === this.platform)) {
      void Logger.warnAlways(
        `${this.platform} bot: nobody may write to it yet. Set allowedUsers or ownerUserId, `
        + "unknownUserPolicy: 'pair' to approve people one by one, or unknownUserPolicy: 'allow' for everyone.",
      );
    }
  }

  /** Connect, unless `online` is not wanted any more. An earlier start that was stopped is over first: they share one connection. */
  private async goOnline(online: Promise<void>, before?: Promise<unknown>): Promise<void> {
    await before?.catch(() => undefined);
    if (this.finished !== online) return;
    try {
      await this.approvals();
      await this.connect();
      if (this.finished !== online) await this.disconnect();
    } catch (error) {
      if (this.finished === online) this.finished = undefined;
      await this.disconnect().catch(() => undefined);
      throw error;
    }
  }

  /** Start, and wait until the bot is stopped or Ctrl+C is pressed. Rejects when the connection is lost for good. */
  async run(): Promise<void> {
    await this.start();
    const stop = () => void this.stop();
    process.once('SIGINT', stop);
    process.once('SIGTERM', stop);
    try {
      await this.finished;
    } finally {
      process.removeListener('SIGINT', stop);
      process.removeListener('SIGTERM', stop);
    }
  }

  /** Go offline. Answers being written are cancelled, unless `answers` is `'finish'`. */
  async stop({ answers = 'cancel' }: BotStopOptions = {}): Promise<void> {
    if (!this.finished && !this.leaving) return;
    const finish = this.finished && this.finish;
    this.finished = undefined;
    this.leaving = answers === 'finish';
    if (this.leaving) {
      if (finish) await this.disconnect();
      return finish?.();
    }
    this.stopping.abort();
    for (const end of [...this.waits]) end();
    try {
      if (finish) await this.disconnect();
      for (const key of [...this.active.keys()]) this.cancelTurns(key);
      await this.idle();
    } finally {
      this.stopping = new AbortController();
    }
    finish?.();
  }

  /** Ask the platform who the bot is, which also proves that the token works. */
  protected abstract identify(): Promise<void>;

  /** {@link identify}, once. A failed attempt is made again. */
  protected ready(): Promise<void> {
    if (!this.identified) {
      this.identified = this.identify();
      this.identified.catch(() => (this.identified = undefined));
    }
    return this.identified;
  }

  /** A setting from the options or the environment, or an error that names both. */
  protected requireSetting(what: string, value: string | undefined, env: string): string {
    const found = value || process.env[env];
    if (!found) throw new Error(`The ${this.platform} bot needs ${what}. Pass it as an option or set ${env}.`);
    return found;
  }

  /** The port the webhook server listens on, once started. */
  get port(): number | undefined {
    return this.server?.port;
  }

  protected async serveWebhook(secret: string): Promise<void> {
    if (!this.ownServer) return;
    this.server = await startWebhookServer(this.webhook!, {
      host: this.options.webhookHost ?? '127.0.0.1', port: this.config.webhookPort, path: this.config.webhookPath,
      secret, name: `${this.platform} bot`,
    });
  }

  protected async closeWebhook(): Promise<void> {
    const { server } = this;
    this.server = undefined;
    await server?.close();
  }

  /** The connection is lost and trying again cannot help, for example because the token was revoked. */
  protected fail(error: unknown): void {
    if (!this.finished) return;
    void Logger.error(`${this.platform} bot stopped:`, redactError(error));
    this.finished = undefined;
    void this.disconnect().catch(() => undefined);
    this.finish?.(error);
  }

  /** Resolves when every message received so far was answered. */
  async idle(): Promise<void> {
    while (this.work.size) await Promise.allSettled([...this.work]);
  }

  // ---- Buttons and approvals ------------------------------------------------

  /** Be told when somebody presses a button that `send()` put below a message. */
  onAction(handler: ChatActionHandler): this {
    this.actionHandlers.push(handler);
    return this;
  }

  /** Hand a pressed button to its handler. It is no message: the agent does not see it. `tell` confirms it to the platform. */
  protected press(action: ChatAction, tell: (text: string) => Promise<unknown>, context: WebhookContext = {}): void {
    if (this.isRepeated(`press:${action.id}`)) return;
    const task = this.track(this.takeAction(action).then(tell));
    context.waitUntil?.(task);
  }

  private async takeAction(action: ChatAction): Promise<string> {
    if (!action.userId || this.access.some(({ blocklist }) => this.isListed(action.userId, blocklist ?? []))) return NOT_AUTHORIZED;
    for (const handler of handlersFor(action.data, this.actionHandlers)) {
      try {
        const said = await handler(action);
        if (said !== undefined) return said;
      } catch (error) {
        void Logger.error(`${this.platform} bot: a handler for buttons failed:`, redactError(error));
      }
    }
    return APPROVAL_DATA.test(action.data) ? NOT_OPEN : '';
  }

  /** The platform by name, and how it shows a question with buttons. Without it, the bot cannot ask in its chat. */
  protected get approvalPlatform(): { name: string; connect(): Promise<ApprovalPlatform> } | undefined {
    return undefined;
  }

  /** Who may approve, when the bot can ask in the chat. */
  private get approvers(): string[] {
    return approversOf(this.approvalPlatform?.name, { approvals: this.options.approvals, config: this.config });
  }

  private get asksInChat(): boolean {
    return this.approvers.length > 0;
  }

  /** What answers for the tools of a turn, when the bot was told to ask and can. */
  private approvals(): Promise<BotApprovals> | undefined {
    const { approvals } = this.options;
    if (!approvals && !this.asksInChat) return undefined;
    if (!this.turnApprovals) {
      this.turnApprovals = (async () => {
        const { approvers, approvalPlatform: platform } = this;
        const who = `The ${this.platform} bot`;
        if (!platform) throw new Error(`${who} cannot ask for approvals in a chat. Use setApprovalBackend() instead.`);
        if (!approvers.length) throw new Error(`${who} needs somebody who may approve. Set approvals: { allowedApprovers: [...] } or ownerUserId.`);
        const { BotApprovals } = await import('./turn-approvals');
        return new BotApprovals(this, await platform.connect(), {
          approvals, approvers, directChat: (userId) => this.directChat(userId),
          mayStill: (userId) => !this.limit || isApprover(platform.name, userId, approversOf(platform.name, this.limit)),
        });
      })();
      this.turnApprovals.catch(() => (this.turnApprovals = undefined));
    }
    return this.turnApprovals;
  }

  /** The id of the chat with one user. On most platforms it is the id of the user. */
  protected async directChat(userId: string): Promise<string> {
    return userId;
  }

  // ---- Messages -----------------------------------------------------------

  /** Answer messages yourself, before the agent sees them. */
  onMessage(handler: ChatMessageHandler): this {
    this.handlers.push(handler);
    return this;
  }

  /** Add a command: `registerCommand('ping', () => 'pong')`. It replaces a built-in one of the same name. */
  registerCommand(name: string, handler: ChatCommandHandler, description = '', usage: string | null = null): void {
    this.commands.set(name.toLowerCase(), { info: new ChatCommandInfo({ name: name.toLowerCase(), description, usage }), run: handler });
  }

  listCommands(): ChatCommandInfo[] {
    return [...this.commands.values()].map((c) => c.info).filter((info) => !info.hidden);
  }

  private agentFor({ isGroup }: IncomingChatMessage): BotAgent | undefined {
    return this.options.routes?.[isGroup ? 'group' : 'dm'] ?? this.agent;
  }

  /** Give the bot another agent. Conversations start again. `routes`, when given, replaces the agents for direct messages and groups. */
  setAgent(agent: BotAgent, routes?: ChatBotOptions['routes']): void {
    requireToolApproval(this.config, this.asksInChat, agent, ...Object.values(routes ?? {}));
    this.agent = agent;
    if (routes) this.options = { ...this.options, routes };
  }

  /** Handle one message without holding up the connection it came from. */
  receive(message: IncomingChatMessage, context: WebhookContext = {}): void {
    if (this.isRepeated(`${message.chatId}:${message.id}`)) return;
    const task = this.track(this.process(message));
    context.waitUntil?.(task);
  }

  /** Whether something with this id came before. Platforms deliver again what they think got lost. */
  protected isRepeated(id: string): boolean {
    if (this.seen.has(id)) return true;
    this.seen.add(id);
    if (this.seen.size > REMEMBERED_IDS) this.seen.delete(this.seen.values().next().value as string);
    return false;
  }

  /** Let {@link idle} wait for this work, and log its failure. */
  protected track(work: Promise<unknown>): Promise<unknown> {
    const task: Promise<unknown> = work
      .catch((error) => Logger.error(`${this.platform} bot: a message could not be handled:`, redactError(error)))
      .finally(() => this.work.delete(task));
    this.work.add(task);
    return task;
  }

  private async process(message: IncomingChatMessage): Promise<void> {
    const command = this.parseCommand(message.text);
    const known = command && this.commands.get(command.name);
    if (message.isGroup && !this.isForBot(message, Boolean(known))) {
      if (this.config.groupPolicy === 'observe' && message.text && this.mayWrite(message)) await this.remember(message);
      return;
    }
    if (!this.mayWrite(message)) return this.askToPair(message);
    if (known) return this.answer(message, await known.run(message, command.args));

    for (const handler of this.handlers) {
      const reply = await handler(message);
      if (reply !== undefined) return this.answer(message, reply);
    }
    const agent = this.agentFor(message);
    if (!agent) return;
    if (!message.text.trim()) {
      return message.isGroup ? undefined : this.answer(message, 'I can only read text messages.');
    }
    await this.runAgent(agent, message);
  }

  /** Python parity: effective_group_policy and resolve_ingress_admission. */
  private isForBot(message: IncomingChatMessage, isCommand: boolean): boolean {
    return this.access.every(({ groupPolicy }) => groupPolicy === 'respond_all' || (groupPolicy === 'mention_only' && !this.config.mentionRequired)
      || isCommand || (message.mentioned && groupPolicy !== 'command_only'));
  }

  /** `/name args`, also as `/name@bot args`. A command for another bot is not a command. */
  private parseCommand(text: string): { name: string; args: string } | null {
    const prefix = this.config.commandPrefix;
    if (!prefix || !text.startsWith(prefix)) return null;
    const match = /^([\w-]+)(?:@(\S+))?(?:\s+([\s\S]*))?$/.exec(text.slice(prefix.length).trim());
    if (!match || (match[2] && match[2].toLowerCase() !== this.botName.toLowerCase())) return null;
    return { name: match[1].toLowerCase(), args: match[3]?.trim() ?? '' };
  }

  // ---- Who may write ------------------------------------------------------

  /** An id in the form it is compared in. WhatsApp overrides it: a number can be written in many ways. */
  protected userKey(id: string): string {
    return id.trim().replace(new RegExp(`^${this.platform}:`, 'i'), '').toLowerCase();
  }

  private isListed(id: string, list: Array<string | null | undefined>): boolean {
    const key = this.userKey(id);
    return key !== '' && list.some((entry) => entry && this.userKey(String(entry)) === key);
  }

  /** Whether the list has the sender, under any of the ids that came with the message. */
  protected isSenderListed({ userId, otherIds = [] }: IncomingChatMessage, list: Array<string | null | undefined>): boolean {
    return [userId, ...otherIds].some((id) => this.isListed(id, list));
  }

  /** The settings that all have to let a message in. */
  private get access(): BotAccess[] {
    const { allowedUsers, allowedChannels, ownerUserId, unknownUserPolicy, groupPolicy } = this.config;
    const own: BotAccess = {
      allowedUsers, allowedChannels, ownerUserId, groupPolicy, blocklist: this.options.blocklist,
      // 'deny' is also the default, which an open platform does not go by.
      unknownUserPolicy: this.policyWritten || unknownUserPolicy !== 'deny' ? unknownUserPolicy : undefined,
    };
    return this.limit ? [own, this.limit] : [own];
  }

  /**
   * Let in only whom `limit` lets in as well, until it is called without one. Answers for others are cancelled.
   * @internal For a bot whose successor, with other settings, cannot start.
   */
  limitTo(limit?: BotAccess): void {
    this.limit = limit;
    if (!limit) return;
    for (const turns of this.active.values()) turns.forEach((message, turn) => { if (!this.mayWrite(message)) turn.abort(); });
  }

  private isOwner(message: IncomingChatMessage): boolean {
    return this.access.every(({ ownerUserId }) => this.isSenderListed(message, [ownerUserId]));
  }

  private isOpen({ unknownUserPolicy, allowedUsers }: BotAccess): boolean {
    return unknownUserPolicy === 'allow' || (this.openByDefault && unknownUserPolicy === undefined && !allowedUsers?.length);
  }

  /** Why a sender that no list has gets no answer although the bot is open to new users. */
  protected notComparable(_message: IncomingChatMessage, _access: BotAccess): string | undefined {
    return undefined;
  }

  private get openToNewUsers(): boolean {
    return this.access.every((access) => this.isOpen(access));
  }

  /** Python parity: is_sender_allowed. The block list wins over all, and the owner over the rest. */
  private mayWrite(message: IncomingChatMessage): boolean {
    const { userId, otherIds = [] } = message;
    return Boolean(userId) && this.access.every((access) => {
      if (this.isSenderListed(message, access.blocklist ?? [])) return false;
      if (this.isSenderListed(message, [access.ownerUserId])) return true;
      if (!this.isChatAllowed(message, access)) return false;
      return (this.isOpen(access) && !this.notComparable(message, access)) || this.isSenderListed(message, access.allowedUsers ?? [])
        || [userId, ...otherIds].some((id) => this.pairing().isPaired(id, this.platform));
    });
  }

  protected isChatAllowed(message: IncomingChatMessage, { allowedChannels }: BotAccess = this.config): boolean {
    return !allowedChannels?.length || this.isListed(message.chatId, allowedChannels);
  }

  private pairing(): PairingStore {
    return (this.store ??= new PairingStore());
  }

  private async askToPair(message: IncomingChatMessage): Promise<void> {
    const { userId } = message;
    const { access } = this;
    const blocked = access.some(({ blocklist }) => this.isSenderListed(message, blocklist ?? []));
    const why = blocked ? undefined : access.map((each) => this.notComparable(message, each)).find(Boolean);
    if (blocked || why || !access.every((each) => each.unknownUserPolicy === 'pair' && this.isChatAllowed(message, each))) {
      if (this.warned.size < REMEMBERED_IDS && !this.warned.has(userId)) {
        this.warned.add(userId);
        void Logger.warnAlways(`${this.platform} bot: user ${userId} in chat ${message.chatId} ${why ?? 'is not allowed to write'}, so the message was ignored.`);
      }
      return;
    }
    const code = await this.pairing().generateCode(this.platform, userId);
    const owner = this.config.ownerUserId;
    if (owner) {
      const asked = `${userId}:${code}`;
      let sent = this.warned.has(asked);
      if (!sent) {
        const who = message.userName ? `${message.userName} (${userId})` : userId;
        const prefix = this.config.commandPrefix;
        const result = await this.messageUser(owner, `${who} wants to use this bot. Reply ${prefix}approve ${code} or ${prefix}deny ${code}.`);
        sent = result.ok;
        if (sent) this.warned.add(asked);
      }
      if (sent) return this.answer(message, 'Your request has been sent to the owner for approval.');
    }
    await this.answer(message, `Your pairing code: ${code}. Ask the owner to run: praisonai pairing approve ${this.platform} ${code}`);
  }

  /** Write to a user directly. On most platforms a user's id is also the id of the direct chat. */
  protected messageUser(userId: string, text: string): Promise<SendResult> {
    return this.deliver(userId, text, { typing: false });
  }

  // ---- Conversations ------------------------------------------------------

  private sessionKey(message: IncomingChatMessage): string {
    const parts = [this.platform, message.chatId, message.threadId ?? ''];
    if (this.options.sessionScope === 'per_user') parts.push(message.userId);
    return parts.join(':');
  }

  private async runAgent(agent: BotAgent, message: IncomingChatMessage): Promise<void> {
    const key = this.sessionKey(message);
    const { sessionTtl, busyMode } = this.config;
    const last = this.lastUsed.get(key);
    if (sessionTtl > 0 && last !== undefined && Date.now() - last > sessionTtl * 1000) await this.forget(message);
    if (sessionTtl > 0) this.lastUsed.set(key, Date.now());
    if (busyMode === 'interrupt') this.cancelTurns(key);

    const turn = new AbortController();
    const turns = this.active.get(key) ?? new Map();
    this.active.set(key, turns.set(turn, message));
    const typing = this.showTyping(message.chatId);
    let reply: unknown;
    try {
      const approvals = await this.approvals();
      reply = await this.sessions.run(agent as ChatAgent, key, (own) => {
        turn.signal.throwIfAborted();
        // Checked for each answer, because an agent can get tools at any time.
        requireToolApproval(this.config, Boolean(approvals), own);
        // Another kind of agent may take something else as its second argument.
        const chat = async () => (isSdkAgent(own) || isSdkTeam(own) ? own.chat(message.text, { signal: turn.signal }) : (own as BotAgent).chat(message.text));
        return approvals ? approvals.during(message, this.config.autoApproveTools !== true, chat, turn.signal) : chat();
      });
    } catch (error) {
      if (turn.signal.aborted) return;
      // The reason can hold internal detail, so it goes to the log and not into the chat.
      void Logger.error(`${this.platform} bot: the agent failed:`, redactError(error));
      return await this.answer(message, 'Sorry, something went wrong. Please try again.');
    } finally {
      clearInterval(typing);
      turns.delete(turn);
      if (!turns.size && this.active.get(key) === turns) this.active.delete(key);
    }
    if (turn.signal.aborted) return;
    // A team answers with one text per task; the last one is its result.
    const text = Array.isArray(reply) ? reply[reply.length - 1] : reply;
    const { allowSilence, silenceToken } = this.config;
    if (allowSilence && typeof text === 'string' && (silenceToken ? text.trim() === silenceToken : SILENCE.has(text.trim()))) return;
    await this.answer(message, text);
  }

  private showTyping(chatId: string): ReturnType<typeof setInterval> | undefined {
    if (!this.config.typingIndicator || !this.supportsTyping) return undefined;
    const show = () => void this.sendTyping(chatId).catch(() => undefined);
    show();
    const timer = setInterval(show, this.typingEveryMs);
    timer.unref?.();
    return timer;
  }

  private cancelTurns(key: string): boolean {
    const turns = this.active.get(key);
    turns?.forEach((_, turn) => turn.abort());
    return Boolean(turns?.size);
  }

  /** Group policy 'observe': the agent knows what was said when it is asked next. */
  private async remember(message: IncomingChatMessage): Promise<void> {
    const agent = this.agentFor(message);
    if (!isSdkAgent(agent)) return;
    await this.sessions.run(agent as ChatAgent, this.sessionKey(message), async (one) => {
      const own = one as Agent;
      await own['initDbSession']?.();
      own.setHistory([...own.getHistory(), { role: 'user', content: `${message.userName ?? message.userId}: ${message.text}` }]);
    });
  }

  private async forget(message: IncomingChatMessage): Promise<void> {
    const agent = this.agentFor(message);
    if (!isSdkAgent(agent)) return;
    await this.sessions.run(agent as ChatAgent, this.sessionKey(message), async (own) => (own as Agent).clearHistory());
  }

  // ---- Answers ------------------------------------------------------------

  /** Send an answer to where the message came from. Failures are logged. */
  protected async answer(message: IncomingChatMessage, reply: unknown): Promise<void> {
    if (reply === undefined || reply === null || reply === '') return;
    const text = typeof reply === 'string' ? reply : JSON.stringify(reply);
    const result = await this.deliver(message.chatId, text, {
      typing: false,
      replyTo: message.isGroup ? message.id : null,
      metadata: message.threadId ? { threadId: message.threadId } : null,
    });
    if (!result.ok) void Logger.error(`${this.platform} bot: an answer to chat ${message.chatId} could not be sent: ${result.error}`);
  }

  /** Python parity: `maxMessageLength` can lower the platform's own limit, not raise it. */
  get maxMessageLength(): number {
    const limit = super.maxMessageLength;
    const own = this.config?.maxMessageLength ?? limit;
    return limit > 0 ? Math.min(limit, own > 0 ? own : limit) : own;
  }

  /** A platform can ask for minutes, which {@link stop} must not wait for. */
  protected sleep(seconds: number): Promise<void> {
    return new Promise((resolve) => {
      const end = () => {
        clearTimeout(timer);
        this.waits.delete(end);
        resolve();
      };
      const timer = setTimeout(end, timerDelay(seconds * 1000));
      this.waits.add(end);
    });
  }

  protected get stopSignal(): AbortSignal {
    return this.stopping.signal;
  }

  classifyError(error: unknown): SendResult {
    const result = classifySendError(error);
    const wait = (error as { retryAfter?: unknown })?.retryAfter;
    if (typeof wait === 'number') result.retryAfter = wait;
    return result;
  }

  // ---- Commands -----------------------------------------------------------

  private addBuiltInCommands(): void {
    const add = (name: string, description: string, run: ChatCommandHandler, hidden = false) => {
      this.registerCommand(name, run, description);
      this.commands.get(name)!.info.hidden = hidden;
    };
    const prefix = this.config.commandPrefix;
    add('help', 'Show the commands', () =>
      this.listCommands().map((c) => `${prefix}${c.name}${c.usage ? ` ${c.usage}` : ''} - ${c.description}`).join('\n'));
    add('status', 'Show whether the bot is working', (message) =>
      `Online. ${this.active.has(this.sessionKey(message)) ? 'Working on an answer.' : 'Ready.'}`);
    add('new', 'Start a new conversation', async (message) => {
      const agent = this.agentFor(message);
      if (agent && !isSdkAgent(agent)) return 'This agent keeps no conversation that can be reset.';
      this.cancelTurns(this.sessionKey(message));
      await this.forget(message);
      return 'Started a new conversation.';
    });
    add('stop', 'Cancel the current answer', (message) =>
      (this.cancelTurns(this.sessionKey(message)) ? 'Current task cancelled.' : 'No active task to cancel.'));
    add('whoami', 'Show your user id', (message) =>
      `User ID: ${message.userId}${message.userName ? `\nName: ${message.userName}` : ''}`);
    add('approve', 'Let a user in', async (message, code) => {
      if (!this.isOwner(message)) return 'Only the owner of this bot can do that.';
      const paired = code ? await this.pairing().approve(this.platform, code) : null;
      if (!paired) return 'No request has this code. It may have expired.';
      await this.messageUser(paired.channelId, 'You have been approved. You can write to me now.');
      return `Approved ${paired.channelId}.`;
    }, true);
    add('deny', 'Refuse a user', async (message, code) => {
      if (!this.isOwner(message)) return 'Only the owner of this bot can do that.';
      return (await this.pairing().reject(code)) ? 'Refused.' : 'No request has this code. It may have expired.';
    }, true);
  }
}
