/** What the `selfImprove` option of an Agent means. The review (`./self-improve`) is loaded by the first run that has one. */

export type SelfImproveMode = 'inline' | 'background';

/** What a review turn knows about the task (Python's `trajectory` dict). */
export interface SkillReviewTrajectory {
  prompt: string;
  response: string;
  toolsUsed: string[];
}

/** A skill the review turn proposed via `skill_manage`. */
export interface SkillProposal {
  action: 'create' | 'patch';
  name: string;
  description: string;
  instructions: string;
}

/** Python `SkillReviewProtocol`. */
export interface SkillReviewPolicy {
  shouldReview(trajectory: SkillReviewTrajectory): boolean;
  reviewPrompt(trajectory: SkillReviewTrajectory): string;
  /** Called with each proposal the review turn makes (TypeScript-only hook). */
  onProposal?(proposal: SkillProposal): void | Promise<void>;
}

export interface SelfImproveConfig {
  mode: SelfImproveMode;
  /** Default: a run that used a tool is reviewed. */
  policy?: SkillReviewPolicy;
}

function isPolicy(value: unknown): value is SkillReviewPolicy {
  return (
    typeof value === 'object' && value !== null &&
    typeof (value as SkillReviewPolicy).shouldReview === 'function' &&
    typeof (value as SkillReviewPolicy).reviewPrompt === 'function'
  );
}

/**
 * Resolve the constructor option. `true`/`'inline'` review after the turn
 * before returning; `'background'` reviews without blocking the caller; a
 * policy object customises when/what to review. An unknown mode string
 * disables the feature (as Python does, with a warning).
 */
export function resolveSelfImprove(
  input: boolean | string | Record<string, unknown> | undefined | null,
  warn: (message: string) => void = () => {}
): SelfImproveConfig | undefined {
  if (input === undefined || input === null || input === false) return undefined;
  if (input === true) return { mode: 'inline' };
  if (typeof input === 'string') {
    const mode = input.trim().toLowerCase();
    if (mode === 'inline' || mode === 'background') return { mode };
    warn(`Unknown self_improve mode "${input}"; disabling self-improvement. Use 'inline', 'background', or a bool.`);
    return undefined;
  }
  if (isPolicy(input)) return { mode: 'inline', policy: input };
  throw new Error('selfImprove must be a boolean, "inline", "background", or an object with shouldReview()/reviewPrompt()');
}
