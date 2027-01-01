/**
 * An agent, or a function that makes one, as `AgentOS({ agents })` takes it.
 *
 * A server gives each conversation an agent of its own. It copies the agent it
 * was given, but no copy can carry the `#private` members of a class: only its
 * constructor makes those. So a class that has some is given as a function.
 */
const makers = new WeakMap<object, () => object>();

/** The agent that `source` is or makes. What a function made is remembered, for {@link makerOf}. */
export function agentFrom(source: any): any {
  if (typeof source !== 'function' || 'chat' in source) return source;
  const agent = source();
  if (typeof agent?.chat !== 'function') {
    throw new TypeError('A function in `agents` must return an agent, such as () => new MyAgent(). It may not be async.');
  }
  makers.set(agent, source);
  return agent;
}

/** The function that made this agent, if one did. */
export const makerOf = (agent: object): (() => any) | undefined => makers.get(agent);

/** What V8 and JavaScriptCore say when a copy is asked for a `#private` member. */
const PRIVATE_MEMBER = /private (?:member|field|method)|must be (?:an )?instance of class/i;

/** A turn's error, or one that says what to do when the agent's class cannot be copied. */
export function explainCopyError(error: unknown, agent: object, server: string): unknown {
  if (!(error instanceof TypeError) || !PRIVATE_MEMBER.test(error.message) || makers.has(agent)) return error;
  const name = agent.constructor?.name || 'MyAgent';
  return Object.assign(new TypeError(
    `${server} gives each conversation a copy of the agent, and a copy cannot have the #private members of the class ${name}. ` +
    `Declare them with TypeScript's \`private\` instead, or give AgentOS a function: agents: [() => new ${name}()].`,
  ), { cause: error });
}
