/**
 * Contract cases that do not pass yet, by case name.
 *
 * When a case starts to pass, the suite fails until its line is deleted here.
 * Never add a line to make a case that used to pass go quiet.
 */
export const knownFailures: readonly string[] = [
  // tools
  'Tools asked for in one round run together',
  'Empty arguments call a tool that takes none',
  'Arguments that do not fit the schema are rejected',
  'Every call in a very large round gets an answer',
  'The step limit ends with an answer and the reason',
  // conversation
  'A tool result is still there in the next turn',
  'A failed turn leaves no question behind in the database',
  'The context limit bounds what is sent',
  // cancel
  'Cancelling while a tool runs rejects at once',
  // failures
  'No credit left fails at once with its code',
  'A lasting rate limit on another provider is tried at most three times',
  'A conversation that is too long is shortened and sent again',
  // output
  'A reply that does not fit the schema is not accepted',
  'JSON Schema output works on other providers',
  'A zod schema on the agent works',
  'A stream retried by a guardrail ends with the final text',
  'A stream improved by reflection ends with the final text',
  'A run reports the tokens it used',
  // delegation
  'One failure in a parallel team keeps the other results',
  'A team says so when its manager fails',
  'A team can stream',
  'A team run can be cancelled',
];
