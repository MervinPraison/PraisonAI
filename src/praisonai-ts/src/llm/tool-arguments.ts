/**
 * The arguments of a tool call that is sent back to the model, as the object
 * that Claude and Gemini require. Anything else the model wrote is wrapped with
 * the key that Anthropic documents for invalid JSON, so it can see its mistake:
 * https://platform.claude.com/docs/en/agents-and-tools/tool-use/fine-grained-tool-streaming
 */
export function toolCallInput(written: unknown): Record<string, unknown> {
  if (written === undefined || written === null || written === '') return {};
  let input = written;
  if (typeof written === 'string') {
    try {
      input = JSON.parse(written);
    } catch {
      // Wrapped below.
    }
  }
  return input !== null && typeof input === 'object' && !Array.isArray(input)
    ? (input as Record<string, unknown>)
    : { INVALID_JSON: typeof written === 'string' ? written : JSON.stringify(written) };
}

/** Tool calls for OpenAI, which refuses the signature that Gemini put on a call of a chat it began. */
export function openAIToolCalls<T>(calls: readonly T[]): T[] {
  return calls.map((call) => {
    if ((call as { thoughtSignature?: string }).thoughtSignature === undefined) return call;
    const { thoughtSignature: _, ...rest } = call as T & { thoughtSignature?: string };
    return rest as T;
  });
}
