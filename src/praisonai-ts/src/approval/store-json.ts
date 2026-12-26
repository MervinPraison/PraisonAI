/**
 * Requests and decisions as the JSON that Python's `ApprovalStore` writes
 * (praisonai_bot/bots/_approval_store.py), so that either language reads the other's.
 */
import type { ApprovalBackendDecision, ApprovalBackendRequest } from './backends';

const MAX_DEPTH = 100;

/**
 * `value` as JSON can hold it. What it has no form for becomes a text, as `default=str` does in Python.
 * `onLoss` is told when that text does not say all that was there.
 */
export function plain(value: unknown, above: readonly object[] = [], onLoss?: () => void): unknown {
  const short = (text: string): string => { onLoss?.(); return text; };
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number') return Number.isFinite(value) ? value : String(value);
  if (typeof value === 'function') return short(`[function ${value.name || 'without a name'}]`);
  if (typeof value === 'symbol') return short(String(value));
  if (typeof value !== 'object') return String(value);
  if (above.includes(value)) return short('[circular]');
  if (above.length >= MAX_DEPTH) return short('[too deep]');
  const inside = [...above, value];
  try {
    if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return short(`[${value.byteLength} bytes]`);
    const { toJSON } = value as { toJSON?: unknown };
    if (typeof toJSON === 'function') return plain(toJSON.call(value, ''), inside, onLoss);
    if (value instanceof Error) return short(String(value));
    if (Array.isArray(value) || value instanceof Set || value instanceof Map) return Array.from(value as Iterable<unknown>, (one) => plain(one, inside, onLoss));
    return Object.fromEntries(Object.entries(value).filter(([, one]) => one !== undefined).map(([key, one]) => [key, plain(one, inside, onLoss)]));
  } catch {
    return short('[unreadable]');
  }
}

/** Texts, so that nothing in them is taken for a number, and the numbers Python writes that JavaScript cannot read or keep. */
const TOKENS = /"(?:[^"\\]|\\.)*"|-?(?:NaN|Infinity|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)/g;

/** Python writes `NaN` and whole numbers of any length. They are read as texts, digit for digit. */
function parse(text: string): any {
  if (!/NaN|Infinity|\d{16}/.test(text)) return JSON.parse(text);
  return JSON.parse(text.replace(TOKENS, (token) =>
    (/^-?(NaN|Infinity)$/.test(token) || (/^-?\d+$/.test(token) && String(Number(token)) !== token) ? `"${token}"` : token)));
}

const isMap = (value: unknown): value is Record<string, any> => typeof value === 'object' && value !== null && !Array.isArray(value);
const textOrNull = (value: unknown): string | null => (typeof value === 'string' ? value : null);

export function requestToJson(request: ApprovalBackendRequest): string {
  return JSON.stringify(plain({
    tool_name: request.toolName,
    arguments: request.arguments ?? {},
    risk_level: request.riskLevel,
    agent_name: request.agentName ?? null,
    session_id: request.sessionId ?? null,
    context: request.context ?? {},
    approval_id: request.approvalId ?? null,
    authorized_reviewers: request.authorizedReviewers ?? null,
  }));
}

/** Throws when the row does not say what was asked, or who may answer. */
export function requestFromJson(text: string): ApprovalBackendRequest {
  const row = parse(text);
  if (!isMap(row) || typeof row.tool_name !== 'string') throw new Error('it names no tool');
  const { arguments: args = {}, authorized_reviewers: reviewers = null } = row;
  if (!isMap(args)) throw new Error('its arguments are not an object');
  if (reviewers !== null && !Array.isArray(reviewers)) throw new Error('its reviewers are not a list');
  return {
    toolName: row.tool_name,
    arguments: args,
    riskLevel: textOrNull(row.risk_level) ?? 'medium',
    agentName: textOrNull(row.agent_name),
    sessionId: textOrNull(row.session_id),
    context: isMap(row.context) ? row.context : {},
    approvalId: textOrNull(row.approval_id) ?? undefined,
    authorizedReviewers: reviewers?.map(String) ?? null,
    liveness: null,
  };
}

/** Python's fields, and three that only JavaScript has. */
export function decisionToJson(decision: ApprovalBackendDecision): string {
  return JSON.stringify(plain({
    approved: decision.approved === true,
    reason: decision.reason,
    modified_args: decision.modifiedArgs ?? {},
    removed_args: [],
    approver: decision.approver,
    metadata: decision.metadata ?? {},
    scope: decision.scope,
    scope_pattern: decision.scopePattern,
    feedback: decision.feedback,
  }));
}

/** Null when it cannot be read. Names of arguments that a Python approver removed are in `metadata.removed_args`. */
export function decisionFromJson(text: string): ApprovalBackendDecision | null {
  let row: any;
  try {
    row = parse(text);
  } catch {
    return null;
  }
  if (!isMap(row)) return null;
  const { removed_args: removed } = row;
  return {
    approved: row.approved === true,
    reason: textOrNull(row.reason) ?? '',
    modifiedArgs: isMap(row.modified_args) ? row.modified_args : {},
    approver: textOrNull(row.approver),
    metadata: { ...(isMap(row.metadata) ? row.metadata : {}), ...(Array.isArray(removed) && removed.length ? { removed_args: removed } : {}) },
    scope: row.scope === 'session' || row.scope === 'always' ? row.scope : 'once',
    scopePattern: textOrNull(row.scope_pattern),
    feedback: textOrNull(row.feedback),
  };
}
