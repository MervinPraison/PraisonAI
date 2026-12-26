/**
 * Short and long term memory in MongoDB, with Python's collections and documents
 * (`memory/adapters/factories.py`), so either SDK reads what the other wrote.
 */
import type { AdapterKwargs } from '../utils/adapter-registry';
import { createKeywordSearch } from '../search/keyword';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import { optionalImport } from '../utils/optional-import';
import { embeddingOf, nextMemoryId, pick, userOf, type ManagedMemory, type MemoryEmbedder, type MemoryRecord } from './adapters';

type Tier = 'short' | 'long';

export interface MongodbMemoryConfig {
  /** Default `"mongodb://localhost:27017/"`. */
  connectionString?: string;
  /** Default: the database in the connection string, else `"praisonai"`. */
  database?: string;
  /** Search by meaning first, through an Atlas index named `vector_index`. Default: false. */
  useVectorSearch?: boolean;
  /** Embedding model for that. Default: that of `setEmbeddingConfig()`, else `"text-embedding-3-small"`. */
  embeddingModel?: string;
  embedder?: MemoryEmbedder;
  /** A `MongoClient` of your own. It is used as it is, and never closed. */
  client?: any;
}

/** How many of the newest memories are compared with a question. */
const COMPARED = 1000;

/** An open connection keeps a program running, so one that is not used is closed after this time. */
const IDLE_MS = 1500;

export class MongodbMemoryAdapter implements ManagedMemory {
  private readonly database: string;
  private readonly vectors: boolean;
  private readonly model: string;
  private readonly embedder: MemoryEmbedder;
  private readonly url!: string;
  private readonly ownClient: any;
  private connected?: Promise<any>;
  private indexed?: Promise<void>;
  private running = 0;
  private idle?: ReturnType<typeof setTimeout>;

  constructor(config: MongodbMemoryConfig & AdapterKwargs = {}) {
    // Python passes the settings inside `config`.
    const all = { ...config, ...(config.config && typeof config.config === 'object' ? config.config : {}) } as Record<string, unknown>;
    const url = pick<string>(all, 'connectionString', 'connection_string') ?? (all.url as string | undefined) ?? 'mongodb://localhost:27017/';
    // The path of a connection string is often only the database to log in to.
    const named = /^mongodb(?:\+srv)?:\/\/[^/]+\/([^/?]+)/.exec(url)?.[1];
    this.database = (all.database as string | undefined) ?? (named && named !== 'admin' ? named : 'praisonai');
    this.vectors = Boolean(pick(all, 'useVectorSearch', 'use_vector_search'));
    ({ model: this.model, embed: this.embedder } = embeddingOf(all));
    setHidden(this, { url, ownClient: all.client });
  }

  private async newClient(): Promise<any> {
    if (this.ownClient) return this.ownClient;
    // @ts-ignore -- optional peer dependency
    const mod: any = await optionalImport('mongodb', () => import('mongodb'), { neededBy: 'The mongodb memory backend' });
    const MongoClient = mod.MongoClient ?? mod.default?.MongoClient;
    const client = new MongoClient(this.url, { serverSelectionTimeoutMS: 5000 });
    await client.connect();
    return client;
  }

  /** Connect now, to learn of a wrong address before the first memory. */
  async connect(): Promise<void> {
    await this.use('long', async () => undefined);
  }

  /** Run one operation on a collection. */
  private async use<T>(tier: Tier, work: (collection: any) => Promise<T>): Promise<T> {
    clearTimeout(this.idle);
    this.running++;
    try {
      this.connected ??= this.newClient();
      let client: any;
      try {
        client = await this.connected;
      } catch (error) {
        this.connected = undefined; // try again next time
        throw error;
      }
      const db = client.db(this.database);
      await (this.indexed ??= this.createIndexes(db));
      return await work(db.collection(`${tier}_term_memory`));
    } finally {
      this.running--;
      if (this.running === 0 && this.connected && !this.ownClient) {
        this.idle = setTimeout(() => { if (this.running === 0) void this.close().catch(() => {}); }, IDLE_MS);
        (this.idle as { unref?: () => void }).unref?.();
      }
    }
  }

  private async createIndexes(db: any): Promise<void> {
    try {
      for (const tier of ['short', 'long']) {
        await db.collection(`${tier}_term_memory`).createIndex({ content: 'text' });
        await db.collection(`${tier}_term_memory`).createIndex({ created_at: -1, 'metadata.quality': -1 });
      }
    } catch (error) {
      await Logger.debug('Could not create the MongoDB memory indexes', error);
    }
  }

  private async embed(text: string): Promise<number[] | undefined> {
    try {
      const vector = await this.embedder(text, this.model);
      return vector?.length ? vector : undefined;
    } catch (error) {
      await Logger.warn('MongoDB memory: no embedding, so this one is found by its words only', error);
      return undefined;
    }
  }

  private async store(tier: Tier, text: string, metadata: Record<string, unknown> | null): Promise<string> {
    const embedding = this.vectors ? await this.embed(text) : undefined;
    const _id = nextMemoryId();
    await this.use(tier, (collection) => collection.insertOne({
      _id, content: text, metadata: metadata ?? {}, created_at: new Date(), memory_type: `${tier}_term`, ...(embedding && { embedding }),
    }));
    return _id;
  }

  private async search(tier: Tier, query: string, limit: number, kwargs: AdapterKwargs): Promise<MemoryRecord[]> {
    if (limit <= 0 || !query.trim()) return [];
    const mine = ofUser(kwargs);
    const vector = this.vectors ? await this.embed(query) : undefined;
    return this.use(tier, async (collection) => {
      if (vector) {
        try {
          const found = await collection.aggregate([
            // The user is matched afterwards: the index need not know that field.
            { $vectorSearch: { index: 'vector_index', path: 'embedding', queryVector: vector, numCandidates: limit * 20, limit: limit * 4 } },
            { $addFields: { score: { $meta: 'vectorSearchScore' } } },
            { $match: mine },
            { $limit: limit },
          ]).toArray();
          if (found.length > 0) return found.map((doc: any) => recordOf(doc, tier, doc.score));
        } catch (error) {
          await Logger.debug('MongoDB vector search failed; searching by words', error);
        }
      }
      // MongoDB's text search does not match "allergies" with "allergic", nor words of a language without
      // spaces. So its best matches in all memories, and the newest ones, are ranked as in the other stores.
      const fields = { embedding: 0 };
      const [matching, newest] = await Promise.all([
        collection.find({ $text: { $search: query }, ...mine }, { projection: { ...fields, score: { $meta: 'textScore' } } })
          .sort({ score: { $meta: 'textScore' } }).limit(limit * 4).toArray(),
        collection.find(mine, { projection: fields }).sort({ created_at: -1 }).limit(COMPARED).toArray(),
      ]);
      const docs = new Map<string, any>([...newest, ...matching].map((doc: any) => [String(doc._id), doc]));
      const entries = [...docs].map(([id, doc]) => ({ id, content: String(doc.content), doc }));
      return createKeywordSearch<{ id: string; content: string; doc: any }>().search(entries, query, limit)
        .map(({ item, score }) => recordOf(item.doc, tier, score));
    });
  }

  storeShortTerm(text: string, metadata: Record<string, unknown> | null = null): Promise<string> { return this.store('short', text, metadata); }
  storeLongTerm(text: string, metadata: Record<string, unknown> | null = null): Promise<string> { return this.store('long', text, metadata); }
  searchShortTerm(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> { return this.search('short', query, limit, kwargs); }
  searchLongTerm(query: string, limit: number = 5, kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> { return this.search('long', query, limit, kwargs); }

  async getAllMemories(kwargs: AdapterKwargs = {}): Promise<MemoryRecord[]> {
    const read = (tier: Tier) => this.use(tier, async (collection) =>
      (await collection.find(ofUser(kwargs), { projection: { embedding: 0 } }).toArray()).map((doc: any) => recordOf(doc, tier)));
    return [...await read('short'), ...await read('long')];
  }

  async deleteMemory(memoryId: string, tier: string | null = null): Promise<boolean> {
    let removed = false;
    for (const name of ['short', 'long'] as const) {
      if (tier !== null && tier !== name) continue;
      removed = await this.use(name, async (collection) => (await collection.deleteOne({ _id: memoryId })).deletedCount > 0) || removed;
    }
    return removed;
  }

  async resetShortTerm(): Promise<void> { await this.use('short', (collection) => collection.deleteMany({})); }
  async resetLongTerm(): Promise<void> { await this.use('long', (collection) => collection.deleteMany({})); }

  async close(): Promise<void> {
    clearTimeout(this.idle);
    const connected = this.connected;
    this.connected = undefined;
    if (connected && !this.ownClient) await (await connected).close();
  }
}

function ofUser(kwargs: AdapterKwargs): Record<string, string> {
  const userId = userOf(kwargs);
  return userId === undefined ? {} : { 'metadata.user_id': userId };
}

function recordOf(doc: any, tier: Tier, score?: number): MemoryRecord {
  return {
    id: String(doc._id), text: doc.content, metadata: doc.metadata ?? {}, type: tier, created_at: doc.created_at,
    ...(score === undefined ? {} : { score }),
  };
}
