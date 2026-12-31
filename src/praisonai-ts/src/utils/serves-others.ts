/**
 * Whether this process runs agents for others, as a server does. The task board records what such a
 * process creates. Python: `mark_served_to_others()`. On `globalThis`, for the CommonJS and ES copies.
 */
const SERVES_OTHERS = Symbol.for('praisonai.servesOthers');
const shared = globalThis as { [SERVES_OTHERS]?: boolean };

export const markServesOthers = (): void => { shared[SERVES_OTHERS] = true; };
export const servesOthers = (): boolean => shared[SERVES_OTHERS] === true;
