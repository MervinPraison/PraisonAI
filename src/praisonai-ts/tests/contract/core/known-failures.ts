/**
 * Contract cases that do not pass yet, by case name.
 *
 * When a case starts to pass, the suite fails until its line is deleted here.
 * Never add a line to make a case that used to pass go quiet.
 */
export const knownFailures: readonly string[] = [
  // options
  'maxTokens reaches the model',
  'reasoningEffort reaches the model',
  'A seed given for one call reaches the model',
  'toolConfig.parallel reaches the model',
  // tools
  'Tools asked for in one round run together',
  'Empty arguments call a tool that takes none',
  'Arguments that do not fit the schema are rejected',
  'A tool built with zod 4 sends its parameters',
  'Every call in a very large round gets an answer',
  'The step limit ends with an answer and the reason',
  // conversation
  'start() remembers the turn before',
  'stream() remembers the turn before',
  'A tool result is still there in the next turn',
  'A failed turn leaves no question behind in the database',
  'The context limit bounds what is sent',
  // cancel
  'Leaving a stream early is not reported as completed',
  'Cancelling mid-answer rejects and is not remembered',
  'Cancelling mid-answer on another provider says cancelled',
  'Cancelling while a tool runs rejects at once',
  'A cancel signal can be reused without piling up listeners',
  // failures
  'No credit left fails at once with its code',
  'A wrong key on another provider fails at once with its status',
  'A lasting rate limit on another provider is tried at most three times',
  'A connection reset mid-answer keeps the text received so far',
  'A stream that ends early is not a finished answer',
  'A stream that ends early on another provider is not a finished answer',
  'An answer cut by the token limit is flagged or continued',
  'An answer stopped by a content filter is flagged',
  'A conversation that is too long is shortened and sent again',
  'A retry after a tool ran does not run the tool again',
  // output
  'Every provider uses the address it is given',
  'A reply that does not fit the schema is not accepted',
  'JSON Schema output works on other providers',
  'A zod schema on the agent works on Gemini',
  'A zod schema on the agent works',
  'A guardrail retry tells the model what was wrong',
  'A stream retried by a guardrail ends with the final text',
  'A stream improved by reflection ends with the final text',
  'A run reports the tokens it used',
  'With verbose off nothing is written to stdout',
  // delegation
  'Handoffs in overlapping runs answer their own question',
  'A handoff obeys its time limit',
  'A handoff calls its callbacks',
  'Agents that hand off in a circle are stopped',
  'One failure in a parallel team keeps the other results',
  'A team says so when its manager fails',
  'A team can stream',
  'A team run can be cancelled',
  'Cancelling while a tool waits for approval rejects at once',
  'Approval without a terminal refuses clearly',
];
