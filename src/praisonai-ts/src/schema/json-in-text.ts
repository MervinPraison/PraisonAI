/** The JSON in a model's answer: the whole text, or what stands in a code fence or a sentence. */
export function jsonIn(answer: string): { text: string; value: any } | undefined {
  for (const text of candidates(answer)) {
    try {
      return { text, value: JSON.parse(text) };
    } catch {
      // the next one
    }
  }
  return undefined;
}

function* candidates(answer: string): Generator<string> {
  yield answer;
  const fenced = /```(?:json)?([\s\S]*?)```/.exec(answer);
  if (fenced) yield fenced[1].trim();
  // A list may hold objects, so whichever starts first goes first.
  const spans = [['{', '}'], ['[', ']']].map(([open, close]) => [answer.indexOf(open), answer.lastIndexOf(close) + 1]);
  for (const [start, end] of spans.sort((a, b) => a[0] - b[0])) {
    if (start >= 0 && end > start) yield answer.slice(start, end);
  }
}
