/**
 * Who may do what on the gateway.
 *
 * Without `authScopes` there is one operator: whoever may connect may do
 * everything. With it, only the tokens listed there are valid, and each may do
 * what its scopes say.
 *
 * Python parity: `OperatorScope`, `auth_scopes` and the method table in
 * praisonaiagents/gateway/{config,protocols}.py.
 */
import { createHash } from 'crypto';
import { tokenMatches } from '../utils/bind-guard';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';

const SCOPES = ['read', 'write', 'approvals', 'pairing', 'admin'] as const;

/**
 * - `read`: watch sessions, see status
 * - `write`: send messages to agents and cancel answers
 * - `approvals`: answer when a tool asks for approval
 * - `pairing`: let users of chat bots in
 * - `admin`: all of these
 */
export type OperatorScope = (typeof SCOPES)[number];

/** The scopes of a token, or these together with the only agents it may reach. */
export type OperatorGrant = OperatorScope[] | { scopes: OperatorScope[]; agents?: string[] };

/** What the holder of one token may do. */
export class Operator {
  constructor(
    readonly scopes: readonly OperatorScope[],
    /** Ids of the agents this operator may reach; undefined for all. */
    readonly agents?: readonly string[],
    /** Names the token without telling it. Undefined when there is only one operator. */
    readonly principal?: string,
  ) {}

  may(scope: OperatorScope): boolean {
    return this.scopes.includes(scope) || this.scopes.includes('admin');
  }

  /** An unknown agent is out of reach for an operator who has a list. */
  reaches(agentId: string | undefined): boolean {
    return !this.agents || (agentId !== undefined && this.agents.includes(agentId));
  }
}

/** The one operator of a gateway without `authScopes`. */
const EVERYTHING = new Operator(SCOPES);

/** The scope each message of a client needs. One that is not listed here needs `admin`. */
const NEEDED: ReadonlyMap<unknown, OperatorScope> = new Map([
  ['message', 'write'], ['abort', 'write'], ['message_abort', 'write'], ['server_reply', 'approvals'],
]);
export const scopeFor = (type: unknown): OperatorScope => NEEDED.get(type) ?? 'admin';

const WRONG_TOKENS = 10;
const WINDOW_MS = 60_000;
const LOCKED_MS = 300_000;
const KEPT_SOURCES = 10_000;

/**
 * Who keeps sending wrong tokens has to wait.
 *
 * Python parity: `AuthRateLimiter`, with the numbers of the operator token check.
 */
class WrongTokens {
  private readonly sources = new Map<string, { wrong: number; until: number }>();

  /** Seconds until this source may try again; 0 for now. */
  wait(source: string): number {
    const one = this.sources.get(source);
    return one && one.wrong > WRONG_TOKENS ? Math.max(0, Math.ceil((one.until - Date.now()) / 1000)) : 0;
  }

  add(source: string): void {
    let one = this.sources.get(source);
    if (!one || one.until <= Date.now()) {
      one = { wrong: 0, until: Date.now() + WINDOW_MS };
      this.sources.delete(source);
      if (this.sources.size >= KEPT_SOURCES) this.sources.delete(this.sources.keys().next().value as string);
      this.sources.set(source, one);
    }
    if (++one.wrong <= WRONG_TOKENS) return;
    one.until = Date.now() + LOCKED_MS;
    void Logger.warnAlways(`Gateway: too many wrong tokens from ${source}. Its tokens are refused for ${LOCKED_MS / 60_000} minutes.`);
  }
}

export class GatewayAccess {
  private readonly wrong = new WrongTokens();
  private declare readonly tokens: Array<[token: string, operator: Operator]>;

  constructor(authToken: string | undefined, authScopes?: Record<string, OperatorGrant>) {
    setHidden(this, {
      tokens: authScopes ? Object.entries(authScopes).map(([token, grant]) => [token, readGrant(token, grant)])
        : authToken ? [[authToken, EVERYTHING]] : [],
    });
    if (authScopes && !this.tokens.length) throw new Error('authScopes lists no token, so nobody could connect.');
  }

  /** Whether a token is needed. Without one the gateway serves this machine only. */
  get needsToken(): boolean {
    return this.tokens.length > 0;
  }

  /** The operator one of these tokens belongs to. */
  find(...supplied: Array<string | null | undefined>): Operator | undefined {
    return this.tokens.find(([token]) => supplied.some((one) => tokenMatches(one, token)))?.[1];
  }

  /**
   * The same for a request from `source`, whose wrong tokens are counted. While it
   * has to `wait` that many seconds, its tokens are not looked at.
   */
  check(source: string | undefined, ...supplied: Array<string | null | undefined>): { operator?: Operator; wait?: number } {
    if (source === undefined || !supplied.some(Boolean)) return { operator: this.find(...supplied) };
    const wait = this.wrong.wait(source);
    if (wait) return { wait };
    const operator = this.find(...supplied);
    if (!operator) this.wrong.add(source);
    return { operator };
  }

  /** For a request of this machine to a gateway that needs no token. */
  get local(): Operator | undefined {
    return this.needsToken ? undefined : EVERYTHING;
  }
}

function readGrant(token: string, grant: OperatorGrant): Operator {
  // `{ [process.env.OPS_TOKEN]: [...] }` makes a token of the word when the variable is not set.
  if (!token.trim() || token === 'undefined' || token === 'null') throw new Error('authScopes has an empty token. Is an environment variable not set?');
  const { scopes, agents, ...unknown } = Array.isArray(grant) ? { scopes: grant, agents: undefined } : grant ?? {};
  // A misspelled `agents` must not open every agent.
  const wrong = Object.keys(unknown);
  if (wrong.length) throw new Error(`authScopes: unknown field ${wrong.join(', ')}. A token has scopes and agents.`);
  if (!Array.isArray(scopes)) throw new Error('authScopes: the scopes of a token must be a list.');
  if (agents !== undefined && agents !== null && !Array.isArray(agents)) throw new Error('authScopes: agents must be a list of agent ids.');
  const misspelled = scopes.filter((scope) => !SCOPES.includes(scope));
  if (misspelled.length) void Logger.warnAlways(`Gateway: unknown scope ${misspelled.join(', ')} is ignored. Scopes are ${SCOPES.join(', ')}.`);
  return new Operator(
    scopes.filter((scope) => SCOPES.includes(scope)),
    agents?.map(String),
    `token:${createHash('sha256').update(token, 'utf8').digest('hex').slice(0, 16)}`,
  );
}
