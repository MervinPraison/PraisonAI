/** Loads the sources of `Agent({ knowledge: ['./folder', 'https://...'] })` into the agent's store. Imported on first use. */
import type { Chunking } from '../../knowledge/chunking';
import type { KnowledgeBase } from '../../knowledge/rag';
import { extensionOf, isMediaFile, listFiles, readFileText, readUrlText } from '../../knowledge/source-text';
import { passagesOf } from '../../search/entries';
import { Logger } from '../../utils/logger';
import type { ResolvedKnowledge } from './knowledge-input';
import { warnOfStore } from './knowledge-search';
import { ConfiguredKnowledge } from './knowledge-store';

/** Characters in one embedded piece of a file, and pieces in one request to the embedder. */
const PIECE_SIZE = 3200;
const PIECES_AT_ONCE = 100;

/**
 * Read every source. One that cannot be read gives a warning, and the others are still used.
 * False when the store did not take all of them: call it again later, it goes on with the rest.
 */
export async function loadKnowledgeSources(input: ResolvedKnowledge): Promise<boolean> {
  const { store, sources, chunking } = input;
  const done = (input.loaded ??= new Set());
  // No files in a web page (an empty module) and in React Native (no module): a text still works there.
  const fs: Partial<typeof import('fs')> = await import('fs').catch(() => ({}));
  const base = store as KnowledgeBase | ConfiguredKnowledge;
  const chunker = chunking && new (await import('../../knowledge/chunking')).Chunking(chunking);
  const failures: Array<{ name?: string; error: unknown }> = [];
  let unreachable = false;
  const keep = async (name: string, text: string, folder?: string) => {
    const error = await addKnowledgeFile(base, name, text, chunker, folder);
    if (error === undefined) {
      done.add(name);
      return;
    }
    failures.push({ name: withoutSecrets(name), error });
    // No answer from the database: do not wait for the same with every other file.
    const cause = (error as { cause?: { name?: string; cause?: { code?: string } } })?.cause;
    unreachable = Boolean(cause?.cause?.code) || cause?.name === 'TimeoutError';
  };
  const add = async (name: string, read: () => Promise<string>, folder?: string) => {
    if (unreachable || done.has(name)) return;
    let text: string;
    try {
      text = await read();
    } catch (error) {
      await Logger.warn(`Knowledge source could not be read, so it is not searched: ${withoutSecrets(name)}`, error);
      return;
    }
    await keep(name, text, folder);
  };
  for (const [i, source] of sources.entries()) {
    if (sources.indexOf(source) < i) continue; // the same one again
    if (/^https?:\/\//i.test(source)) {
      await add(source, () => readUrlText(source));
      continue;
    }
    let found: import('fs').Stats | undefined;
    try {
      found = fs.statSync?.(source, { throwIfNoEntry: false });
    } catch {
      // A text that is too long for the name of a file
    }
    if (found?.isFile()) {
      await add(source, () => readFileText(source));
    } else if (found) {
      const media: string[] = [];
      const folder = (await import('path')).resolve(source);
      const files = await listFiles(source, { skipHiddenDirs: true, skipDependencies: true });
      for (const file of files) {
        if (isMediaFile(file)) media.push(file);
        else await add(file, () => readFileText(file), folder);
      }
      // An empty folder is more likely one that is not mounted.
      if (base instanceof ConfiguredKnowledge && files.length > 0 && !unreachable) {
        await base.forgetDeleted(folder).catch((error) => failures.push({ error }));
      }
      if (media.length > 0) {
        await Logger.warn(`Knowledge folder ${source}: ${media.length} picture, sound or video files have no text to search, such as ${media[0]}`);
      }
    } else if (/\s/.test(source.trim()) && !/^[.~]{0,2}[\\/]|[\\/]$/.test(source) && !/^[a-z0-9]{1,5}$/.test(extensionOf(source))) {
      if (!done.has(`text ${i + 1}`)) await keep(`text ${i + 1}`, source); // Python takes a text as well
    } else {
      await Logger.warn(fs.statSync ? `Knowledge source not found: ${source}` : `Knowledge source not used, files cannot be read here: ${source}`);
    }
  }
  if (failures.length > 0) {
    const names = failures.flatMap(({ name }) => name ?? []);
    const which = names.length === 0 ? '' : ` (${names[0]}${names.length > 1 ? ` and ${names.length - 1} more` : ''})`;
    await warnOfStore(
      input, `Not all knowledge of an agent could be stored${which}. Until it is, replies are given without it; it is tried again later`, failures[0].error,
    );
  }
  return failures.length === 0;
}

/** A web address may hold a password or a signed token. */
function withoutSecrets(source: string): string {
  if (!/^https?:/i.test(source)) return source;
  try {
    const { origin, pathname } = new URL(source);
    return origin + pathname;
  } catch {
    return 'a web address that is not valid';
  }
}

/**
 * Add one source. With an embedder a long text goes in as pieces: one vector for
 * a whole file says little, and models refuse long input. With a chunker it goes
 * in as the chunks that the caller asked for. Returns the error when the store does not take it.
 */
export async function addKnowledgeFile(
  store: KnowledgeBase | ConfiguredKnowledge, file: string, content: string, chunker?: Chunking, folder?: string,
): Promise<unknown> {
  const configured = store instanceof ConfiguredKnowledge;
  if (!configured && !chunker && !store['embeddingProvider']) {
    await store.add({ id: file, content, metadata: { source: file } });
    return undefined;
  }
  if (!content.trim()) return undefined; // embedding services refuse an empty text
  try {
    const texts = chunker ? (await chunker.chunkAsync(content)).map((chunk) => chunk.content)
      : content.length <= PIECE_SIZE ? [content] : passagesOf(content, PIECE_SIZE);
    if (configured) {
      const place = folder && { source_folder: folder, source_path: (await import('path')).resolve(file) };
      return await store.addSource(withoutSecrets(file), texts.filter((text) => text.trim()), place || undefined);
    }
    const pieces = texts.map((piece, i) => ({ id: texts.length === 1 ? file : `${file}#${i + 1}`, content: piece, metadata: { source: file } }));
    for (let i = 0; i < pieces.length; i += PIECES_AT_ONCE) await store.addBatch(pieces.slice(i, i + PIECES_AT_ONCE));
    return undefined;
  } catch (error) {
    return error ?? new Error('unknown');
  }
}
