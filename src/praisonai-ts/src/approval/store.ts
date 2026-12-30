/**
 * Where open approvals are kept, so that they outlive the process that asked.
 *
 * Python parity: `ApprovalStoreProtocol` in praisonaiagents/approval/protocols.py.
 * A ready one that writes a SQLite file is `ApprovalStore` in `praisonai/approval/sqlite-store`.
 */
import type { ApprovalBackendDecision, ApprovalBackendRequest } from './backends';

export interface ApprovalStoreProtocol {
  /** Keep an open question. A row that is there already is never replaced by another question. */
  persist(approvalId: string, request: ApprovalBackendRequest, options: { /** Seconds since 1970. */ expiresAt: number }): Promise<void>;
  /** The questions that are neither decided nor expired, oldest first. */
  listPending(): Promise<Array<[string, ApprovalBackendRequest]>>;
  /**
   * Record a decision. `decision.metadata.terminal` may say `'approved'`, `'denied'` or `'expired'`.
   * Resolves to whether the question was still open: when two decide, only the first gets `true`.
   */
  resolve(approvalId: string, decision: ApprovalBackendDecision): Promise<boolean>;
  /**
   * What is kept about one question, or null. Optional: with it, a gateway learns how another
   * gateway on the same store decided, and when a question from before a restart expires.
   */
  get?(approvalId: string): Promise<StoredApproval | null>;
}

/** One question with what became of it. Times are seconds since 1970. */
export interface StoredApproval {
  approvalId: string;
  ts: number;
  expiresAt: number;
  request: ApprovalBackendRequest;
  status: 'pending' | 'approved' | 'denied' | 'expired';
  decision: ApprovalBackendDecision | null;
  approver: string | null;
  resolvedAt: number | null;
}
