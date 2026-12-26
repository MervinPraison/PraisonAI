/**
 * Chroma Vector Store Integration
 *
 * Speaks version 2 of Chroma's REST API (Chroma 0.6 and later, and Chroma Cloud).
 * Start a server with `chroma run --path ./my-data`; it also serves a folder that
 * the Python SDK has written.
 */

import {
  BaseVectorStore, CreateIndexParams, UpsertParams, QueryParams, DeleteParams, ListParams,
  QueryResult, IndexStats, StoredVectorDocument,
} from './base';
import { batches, packMetadata, requestJson, unpackMetadata } from './wire';
import { setHidden } from '../../utils/hidden';

export interface ChromaConfig {
  /** Server name (default "localhost"). */
  host?: string;
  /** Server port (default 8000). */
  port?: number;
  /** Address of the server, such as "http://localhost:8000". Wins over `host` and `port`. */
  path?: string;
  /** Sent as `x-chroma-token`. */
  apiKey?: string;
  /** Default "default_tenant". */
  tenant?: string;
  /** Default "default_database". */
  database?: string;
  /** Used for every request instead of the global `fetch`. */
  fetchImpl?: typeof fetch;
}

type Space = 'cosine' | 'euclidean' | 'dotProduct';
const SPACES: Record<Space, string> = { cosine: 'cosine', euclidean: 'l2', dotProduct: 'ip' };

interface Collection {
  id: string;
  name: string;
  dimension?: number | null;
  metadata?: Record<string, any> | null;
  configuration_json?: { hnsw?: { space?: string } | null; spann?: { space?: string } | null };
}

export class ChromaVectorStore extends BaseVectorStore {
  private readonly baseUrl: string;
  private apiKey!: string | undefined;
  private readonly fetchImpl?: typeof fetch;
  private readonly collections = new Map<string, Promise<Collection>>();

  constructor(config: ChromaConfig & { id?: string } = {}) {
    super({ id: config.id || 'chroma', name: 'ChromaVectorStore' });
    const server = (config.path || `http://${config.host || 'localhost'}:${config.port || 8000}`).replace(/\/+$/, '');
    const tenant = encodeURIComponent(config.tenant || 'default_tenant');
    const database = encodeURIComponent(config.database || 'default_database');
    this.baseUrl = `${server}/api/v2/tenants/${tenant}/databases/${database}`;
    this.fetchImpl = config.fetchImpl;
    setHidden(this, { apiKey: config.apiKey });
  }

  private request(path: string, method = 'GET', body?: unknown): Promise<any> {
    return requestJson(
      'Chroma', `${this.baseUrl}${path}`,
      { method, body: body === undefined ? undefined : JSON.stringify(body) }, { 'x-chroma-token': this.apiKey }, this.fetchImpl,
    );
  }

  private static page(limit: number, offset: number): string {
    return `?limit=${limit}&offset=${offset}`;
  }

  /** Every call but these names a collection by its id. */
  private collection(name: string): Promise<Collection> {
    let found = this.collections.get(name);
    if (!found) {
      found = this.request(`/collections/${encodeURIComponent(name)}`) as Promise<Collection>;
      this.collections.set(name, found);
      found.catch(() => this.collections.delete(name));
    }
    return found;
  }

  /** Call one collection. If somebody deleted and made it again, it has a new id: look that up once. */
  private async on(indexName: string, action: string, body?: unknown): Promise<any> {
    const send = async () =>
      this.request(`/collections/${(await this.collection(indexName)).id}/${action}`, body === undefined ? 'GET' : 'POST', body);
    const known = this.collections.has(indexName);
    try {
      return await send();
    } catch (error) {
      if (!known || (error as { status?: number }).status !== 404) throw error;
      this.collections.delete(indexName);
      return send();
    }
  }

  async createIndex(params: CreateIndexParams): Promise<void> {
    const space = SPACES[params.metric || 'cosine'];
    await this.request('/collections', 'POST', {
      name: params.indexName,
      metadata: { 'hnsw:space': space, dimension: params.dimension },
      configuration: { hnsw: { space } },
      get_or_create: true,
    });
    this.collections.delete(params.indexName);
  }

  async listIndexes(): Promise<string[]> {
    const names: string[] = [];
    for (;;) {
      const page: Collection[] = await this.request(`/collections${ChromaVectorStore.page(100, names.length)}`);
      names.push(...page.map((c) => c.name));
      if (page.length < 100) return names;
    }
  }

  async hasIndex(indexName: string): Promise<boolean> {
    try {
      await this.collection(indexName);
      return true;
    } catch (error) {
      if ((error as { status?: number }).status === 404) return false;
      throw error;
    }
  }

  async describeIndex(indexName: string): Promise<IndexStats> {
    this.collections.delete(indexName); // the dimension is known only after the first upsert
    const collection = await this.collection(indexName);
    const configured = collection.configuration_json;
    const space = configured?.hnsw?.space ?? configured?.spann?.space ?? collection.metadata?.['hnsw:space'];
    return {
      dimension: collection.dimension ?? collection.metadata?.dimension ?? 0,
      count: await this.on(indexName, 'count'),
      metric: (Object.keys(SPACES) as Space[]).find((metric) => SPACES[metric] === space) ?? 'cosine',
    };
  }

  async deleteIndex(indexName: string): Promise<void> {
    await this.request(`/collections/${encodeURIComponent(indexName)}`, 'DELETE');
    this.collections.delete(indexName);
  }

  async upsert(params: UpsertParams): Promise<string[]> {
    for (const part of batches(params.vectors)) {
      await this.on(params.indexName, 'upsert', {
        ids: part.map((v) => v.id),
        embeddings: part.map((v) => v.vector),
        metadatas: part.map((v) => {
          const metadata = packMetadata(v.metadata, false);
          return Object.keys(metadata).length > 0 ? metadata : null; // an empty one is refused
        }),
        documents: part.map((v) => v.content ?? ''),
      });
    }
    return params.vectors.map((v) => v.id);
  }

  async query(params: QueryParams): Promise<QueryResult[]> {
    const response = await this.on(params.indexName, 'query', {
      query_embeddings: [params.vector],
      n_results: params.topK || 10,
      where: whereOf(params.filter),
      include: [
        'documents',
        'distances',
        ...(params.includeMetadata === false ? [] : ['metadatas']),
        ...(params.includeVectors ? ['embeddings'] : []),
      ],
    });

    const ids: string[] = response.ids?.[0] || [];
    return ids.map((id, i) => ({
      id,
      score: 1 - (response.distances?.[0]?.[i] || 0), // Convert distance to similarity
      metadata: params.includeMetadata === false ? undefined : unpackMetadata(response.metadatas?.[0]?.[i] ?? {}),
      content: response.documents?.[0]?.[i] ?? undefined,
      vector: response.embeddings?.[0]?.[i],
    }));
  }

  async list(params: ListParams): Promise<StoredVectorDocument[]> {
    if (params.ids?.length === 0) return [];
    const wanted = params.limit ?? 100;
    const found: StoredVectorDocument[] = [];
    while (found.length < wanted) {
      const limit = Math.min(100, wanted - found.length); // Chroma Cloud gives at most 300 at once
      const page = await this.on(params.indexName, 'get', {
        ids: params.ids, where: whereOf(params.filter), limit, offset: found.length, include: ['documents', 'metadatas'],
      });
      const ids: string[] = page.ids ?? [];
      found.push(...ids.map((id, i) => ({
        id, metadata: unpackMetadata(page.metadatas?.[i] ?? {}), content: page.documents?.[i] ?? undefined,
      })));
      if (ids.length < limit) break;
    }
    return found;
  }

  async delete(params: DeleteParams): Promise<void> {
    if (params.ids) {
      if (params.ids.length > 0) await this.on(params.indexName, 'delete', { ids: params.ids });
    } else if (params.filter) {
      await this.on(params.indexName, 'delete', { where: whereOf(params.filter) });
    }
  }

  async update(indexName: string, id: string, metadata: Record<string, any>): Promise<void> {
    await this.on(indexName, 'update', { ids: [id], metadatas: [packMetadata(metadata, false)] });
  }
}

/** Chroma wants `$and` as soon as there are two conditions. A filter in Chroma's own form is sent as it is. */
function whereOf(filter?: Record<string, any>): Record<string, any> | undefined {
  const entries = Object.entries(filter ?? {});
  if (entries.length === 0) return undefined;
  return entries.length === 1 ? filter : { $and: entries.map(([key, value]) => ({ [key]: value })) };
}

export function createChromaStore(config?: ChromaConfig): ChromaVectorStore {
  return new ChromaVectorStore(config);
}
