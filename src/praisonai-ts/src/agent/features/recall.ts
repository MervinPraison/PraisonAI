/**
 * What agents, tasks and teams take from their memory for one turn.
 *
 * A turn is saved as the prompt and the answer, so a prompt that is sent again
 * (a daily job, a repeated question) finds its own copies first. They tell the
 * model nothing: they are left out, and so is any text that was saved twice.
 * A long text, such as the report of an earlier task, is cut to its best passages.
 */
import { excerptOf } from '../../search/entries';

type Entry = { content: string; role?: string; metadata?: Record<string, any> };

interface RecallStore {
  search(query: string, limit?: number): Promise<Array<{ entry: Entry }> | undefined>;
}

/** The memories that fit `prompt`, one line each and best first; '' when there are none. */
export async function recallFor(
  store: RecallStore,
  prompt: string,
  most = 5,
  line = (text: string, entry: Entry): string => `- (${entry.role}) ${text}`,
  keep: (entry: Entry) => boolean = () => true,
): Promise<string> {
  const asked = prompt.trim();
  if (!asked) return '';
  let found = new Map<string, Entry>();
  // Ask for more only when copies, or entries that are not kept, took the places.
  for (const limit of [10, 250]) {
    let hits: Array<{ entry: Entry }>;
    try {
      hits = (await store.search(prompt, limit)) ?? [];
    } catch (error) {
      // A store may refuse to give that many: then what was found stands.
      if (!found.size) throw error;
      break;
    }
    found = new Map();
    for (const { entry } of hits) {
      const text = typeof entry?.content === 'string' ? entry.content.trim() : '';
      if (text && text !== asked && keep(entry)) found.set(line(text, entry), entry);
    }
    if (found.size >= most || hits.length < limit) break;
  }
  return [...found].slice(0, most).map(([whole, entry]) => {
    const text = excerptOf(entry.content, prompt);
    return text === undefined ? whole : line(text, entry);
  }).join('\n');
}
