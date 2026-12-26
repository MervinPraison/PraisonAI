/**
 * Claude ties each of its thinking blocks to all that came before it: the
 * instructions, the tools and the messages. From 5.1 on it refuses a request in
 * which any of that has changed since ("The block is bound to a different
 * conversation"). A run changes it often: an instruction for the first round
 * only, other knowledge for the next prompt, a shortened conversation, a schema
 * for the last answer. Then the thinking is left out, which Claude allows.
 *
 * Checked 25 December 2026 against
 * https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
 */

/** The hash of `value` and of all before it (cyrb53: quick, and good enough to tell two requests apart). */
function follow(before: string, value: unknown): string {
  const text = before + JSON.stringify(value);
  let a = 0xdeadbeef;
  let b = 0x41c6ce57;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    a = Math.imul(a ^ code, 2654435761);
    b = Math.imul(b ^ code, 1597334677);
  }
  a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
  b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
  return `${(a >>> 0).toString(36)}.${(b >>> 0).toString(36)}`;
}

/**
 * Takes the thinking out of each of `messages` that it no longer fits, and
 * returns the mark of this request, for the thinking in its reply.
 *
 * @param start - What comes before the messages.
 * @param markOf - The mark of the request that a message with thinking replied to.
 */
export function dropStaleThinking<M extends { content?: any }>(start: unknown, messages: M[], markOf: (message: M) => string | undefined): string {
  let mark = follow('', start);
  for (const message of messages) {
    const given = markOf(message);
    if (given !== undefined && given !== mark) {
      message.content = message.content.filter((part: { type: string }) => !/thinking|reasoning/.test(part.type));
    }
    // With the thinking that stayed in: Claude also checks that none is missing in between.
    mark = follow(mark, message);
  }
  return mark;
}
