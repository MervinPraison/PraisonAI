/** The chunker settings of `Knowledge` and of an Agent's `knowledge`, as Python names them. */
import { notYetHonoured } from '../utils/parity-notice';
import type { ChunkingConfig, ChunkStrategy } from './chunking';
import type { EmbeddingProvider } from './rag';

/** Python's `Chunking.CHUNKER_PARAMS` and aliases, and the closest strategy here. */
const STRATEGIES = new Map<string, ChunkStrategy>(Object.entries({
  recursive: 'recursive', code: 'recursive', neural: 'recursive', slumber: 'recursive',
  token: 'size', fixed: 'size', size: 'size', word: 'size', character: 'size',
  sentence: 'sentence', paragraph: 'paragraph',
  semantic: 'semantic', sdpm: 'semantic', late: 'semantic',
}));

export interface ChunkerSettings {
  type?: string;
  chunk_size?: number;
  chunk_overlap?: number;
  embedding_model?: EmbeddingProvider | string;
  [key: string]: any;
}

/** Settings for `Chunking`. An unknown type is refused, as in Python. */
export function chunkingConfigOf(settings: ChunkerSettings, embeddingProvider?: EmbeddingProvider): ChunkingConfig {
  const type = String(settings.type ?? 'recursive').trim().toLowerCase();
  const strategy = STRATEGIES.get(type);
  if (!strategy) {
    throw new RangeError(`Unknown chunking strategy "${settings.type}". Use one of: ${[...STRATEGIES.keys()].join(', ')}`);
  }
  if (type === 'neural' || type === 'slumber') {
    notYetHonoured('Knowledge', `chunker type ${type}`, 'Text is split at paragraphs, lines and sentences instead.');
  }
  const embeddingModel = settings.embedding_model ?? settings.embeddingModel ?? embeddingProvider;
  if (strategy === 'semantic' && !embeddingModel) {
    notYetHonoured('Knowledge', `chunker type ${type} without an embedding model`,
      'Text is split at headings and list items. Set embeddingProvider to split where the subject changes.');
  }
  return {
    strategy,
    chunkSize: settings.chunk_size ?? settings.chunkSize ?? 512,
    overlap: settings.chunk_overlap ?? settings.chunkOverlap,
    embeddingModel: strategy === 'semantic' ? embeddingModel : undefined,
  };
}
