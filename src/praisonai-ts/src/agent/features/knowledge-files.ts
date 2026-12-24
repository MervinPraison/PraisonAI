/** Loads the files of `Agent({ knowledge: './folder' })` into the agent's store. Imported on first use. */
import type { KnowledgeBase } from '../../knowledge/rag';
import { passagesOf } from '../../search/entries';
import { Logger } from '../../utils/logger';

/** Characters in one embedded piece of a file, and pieces in one request to the embedder. */
const PIECE_SIZE = 3200;
const PIECES_AT_ONCE = 100;

/**
 * Add one file of a folder source. With an embedder a long file goes in as
 * pieces: one vector for a whole file says little, and models refuse long input.
 */
export async function addKnowledgeFile(store: KnowledgeBase, file: string, content: string): Promise<void> {
  if (!store['embeddingProvider']) {
    await store.add({ id: file, content, metadata: { source: file } });
    return;
  }
  if (!content.trim()) return; // embedding services refuse an empty text
  const pieces = content.length <= PIECE_SIZE
    ? [{ id: file, content, metadata: { source: file } }]
    : passagesOf(content, PIECE_SIZE).map((piece, i) => ({ id: `${file}#${i + 1}`, content: piece, metadata: { source: file } }));
  try {
    for (let i = 0; i < pieces.length; i += PIECES_AT_ONCE) await store.addBatch(pieces.slice(i, i + PIECES_AT_ONCE));
  } catch (error) {
    await Logger.warn(`Knowledge file could not be embedded, so it is not searched: ${file}`, error);
  }
}
