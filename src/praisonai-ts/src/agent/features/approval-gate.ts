/**
 * What `new Agent({ approval })` and an autonomy level put in front of a tool.
 */
import {
  ApprovalManager,
  approvedArguments,
  createCLIApprovalPrompt,
  getApprovalManager,
  turnApproval,
  type ToolApprovalDetails,
} from '../../ai/tool-approval';

/**
 * The gate behind `approval: true`. A backend installed with
 * `setApprovalBackend()` answers; otherwise the terminal is asked. The backend
 * is looked up per call, so it may be installed before or after the agent.
 */
export function createDefaultApprovalManager(): ApprovalManager {
  const manager = new ApprovalManager();
  const prompt = createCLIApprovalPrompt();
  manager.onApprovalRequest((request, context) => {
    const shared = getApprovalManager();
    if (!shared.hasBackend && !turnApproval()?.ask) return prompt(request, context);
    const { toolInvocationId, toolName, input, reason, agentName, riskLevel } = request;
    return shared.requestApproval({ toolInvocationId, toolName, input, reason, agentName, riskLevel, ...context });
  });
  return manager;
}

/** Recognised by shape too: `instanceof` fails across two copies of the package. */
function isApprovalManager(value: unknown): value is ApprovalManager {
  if (value instanceof ApprovalManager) return true;
  const candidate = value as Partial<ApprovalManager> | null;
  return typeof candidate?.requestApproval === 'function' && typeof candidate.onApprovalRequest === 'function';
}

/**
 * Resolve the `approval` option. An unknown value throws, as in Python, so a
 * typo can never be mistaken for "no approval wanted".
 */
export function resolveApprovalOption(approval: unknown): ApprovalManager | undefined {
  if (approval === undefined || approval === null || approval === false) return undefined;
  if (approval === true) return createDefaultApprovalManager();
  if (isApprovalManager(approval)) return approval;
  const got = typeof approval === 'string' ? JSON.stringify(approval) : typeof approval;
  throw new TypeError(
    `Invalid approval value (${got}). Use true, false or an ApprovalManager. ` +
    'To use an approval backend, pass approval: true and call setApprovalBackend(backend).'
  );
}

/** The arguments of calls that an agent's own `approval` let through, so the tool does not ask again. */
const approvedCalls = new WeakSet<object>();
export const wasApproved = (args: object): boolean => approvedCalls.has(args);

/**
 * Ask about a call of a tool that has `needsApproval` as the AI SDK has it: a
 * value, or a function of the arguments. Tools of this SDK ask themselves.
 * Gives the arguments to run the call with; throws on a refusal.
 */
export async function askWhenNeeded<T>(name: string, tool: Record<string, any>, args: T, context?: Record<string, any>): Promise<T> {
  if (!tool.needsApproval || typeof tool.toOpenAITool === 'function' || context?.approved === true) return args;
  const needed = typeof tool.needsApproval !== 'function' || await tool.needsApproval(args, { messages: [], ...context });
  return needed ? approvedArguments({ toolName: name, input: args, reason: `Tool '${name}' requires approval` }, context) : args;
}

/**
 * A tool with `approval` asks in its own `execute()`, which a command of
 * `toolsRunOn` takes the place of: ask before the place is chosen. Gives the
 * arguments to run it with.
 */
export async function askBeforePlacing(name: string, tool: object | undefined, args: Record<string, unknown>, context: object): Promise<Record<string, unknown>> {
  const { needsApproval, askFirst } = (tool ?? {}) as { needsApproval?: unknown; askFirst?(args: object, context: object): Promise<Record<string, unknown>> };
  if (!needsApproval || wasApproved(args)) return args;
  const allowed = askFirst ? await askFirst.call(tool, args, context) : await askWhenNeeded(name, tool!, args, context);
  approvedCalls.add(allowed);
  return allowed;
}

/**
 * Ask `manager` about one tool call: the arguments to run it with, or the refusal the model is told.
 * `approved`: the autonomy level of this agent lets the call through. It is said with each call, because
 * the manager may be shared with agents that have another level.
 */
export async function askApproval(
  manager: ApprovalManager,
  agent: { name: string },
  call: { id: string; name: string; args: Record<string, unknown> },
  signal?: AbortSignal,
  { approved: autoApprove, owner = agent, onUndecided }: { approved?: boolean; owner?: object; onUndecided?: () => void } = {},
): Promise<{ args: Record<string, unknown> } | { refusal: string }> {
  let details: ToolApprovalDetails = {};
  const approved = await manager.requestApproval({
    toolInvocationId: call.id,
    toolName: call.name,
    input: call.args,
    agentName: agent.name,
    owner,
    autoApprove,
    onUndecided,
    onDetails: (told) => { details = told; },
    signal,
  });
  const { modifiedArgs, feedback } = details;
  if (approved) {
    const args = modifiedArgs && Object.keys(modifiedArgs).length > 0 ? modifiedArgs : call.args;
    approvedCalls.add(args);
    return { args };
  }
  return { refusal: refusalOf(call.name, feedback) };
}

/** What the model is told of a call that was denied. */
export function refusalOf(name: string, feedback?: string | null): string {
  const refusal = `Error: Tool call "${name}" was denied by the approval gate.`;
  return feedback ? `${refusal} Do not retry it as it is. Guidance: ${feedback}` : refusal;
}
