/**
 * What `new Agent({ approval })` and an autonomy level put in front of a tool.
 */
import {
  ApprovalManager,
  createCLIApprovalPrompt,
  getApprovalManager,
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
    if (!shared.hasBackend) return prompt(request, context);
    const { toolInvocationId, toolName, input, reason } = request;
    return shared.requestApproval({ toolInvocationId, toolName, input, reason, signal: context?.signal });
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
