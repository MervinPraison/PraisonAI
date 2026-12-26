import { createHash, randomUUID } from 'crypto';
import type { Document } from './rag';

type Stored = Omit<Document, 'embedding'>;

/** The same text with the same settings has the same id: a program that adds its documents at each start adds them once. */
function idOf(content: string, metadata: Record<string, any>): string {
  const hash = createHash('sha256').update(JSON.stringify([content, metadata])).digest('hex');
  return hash.replace(/^(.{8})(.{4}).(.{3}).(.{3})(.{12}).*$/, '$1-$2-8$3-8$4-$5');
}

/**
 * Make documents of `texts`: the id of each text, and the documents that the
 * store does not hold yet. `read` gives those of the ids that it holds.
 */
export async function newDocuments(
  texts: string[], metadata: Record<string, any>, read: (ids: string[]) => Promise<Stored[]> | Stored[],
): Promise<{ ids: string[]; added: Stored[] }> {
  const now = new Date().toISOString();
  // `index()` replaces the texts of a file itself, the new ones first.
  const known = metadata.index_path === undefined;
  const ids = texts.map((content) => (known ? idOf(content, metadata) : randomUUID()));
  const held = new Map((known && ids.length > 0 ? await read([...new Set(ids)]) : []).map((doc) => [doc.id, doc.content]));
  const added = new Map<string, Stored>();
  texts.forEach((content, i) => {
    if (held.get(ids[i]) === content) return;
    if (held.has(ids[i])) ids[i] = randomUUID(); // the stored one was changed with `update()`
    added.set(ids[i], { id: ids[i], content, metadata: { ...metadata, created_at: now, updated_at: now } });
  });
  return { ids, added: [...added.values()] };
}
