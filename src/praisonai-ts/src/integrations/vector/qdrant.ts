/**
 * Qdrant Vector Store Integration
 *
 * REST API of Qdrant 1.10 and later. A document id that is neither a number nor a
 * UUID is kept next to the document, because Qdrant takes no other ids.
 */

import {
  BaseVectorStore, CreateIndexParams, UpsertParams, QueryParams, DeleteParams, ListParams,
  QueryResult, IndexStats, StoredVectorDocument,
} from './base';
import { batches, requestJson, uuidFor } from './wire';
import { setHidden } from '../../utils/hidden';

export interface QdrantConfig {
  /** Default "http://localhost:6333". */
  url: string;
  apiKey?: string;
}

const CONTENT_KEY = '_content';
const ID_KEY = '_praisonai_id';

const DISTANCES: Record<string, string> = { cosine: 'Cosine', euclidean: 'Euclid', dotProduct: 'Dot' };

/** Qdrant takes whole numbers and UUIDs. */
async function pointId(id: string | number): Promise<string | number> {
  if (typeof id === 'number') return id;
  const number = Number(id);
  if (/^\d+$/.test(id) && Number.isSafeInteger(number) && String(number) === id) return number;
  return uuidFor(id);
}

function filterOf(filter?: Record<string, any>): { must: object[] } | undefined {
  const entries = Object.entries(filter ?? {});
  if (entries.length === 0) return undefined;
  return { must: entries.map(([key, value]) => ({ key, match: Array.isArray(value) ? { any: value } : { value } })) };
}

function read(point: any): StoredVectorDocument {
  const { [CONTENT_KEY]: content, [ID_KEY]: ownId, ...metadata } = point.payload ?? {};
  return { id: ownId ?? point.id, metadata: point.payload && metadata, content };
}

export class QdrantVectorStore extends BaseVectorStore {
  private readonly url: string;
  private apiKey!: string | undefined;

  constructor(config: QdrantConfig & { id?: string }) {
    super({ id: config.id || 'qdrant', name: 'QdrantVectorStore' });
    this.url = config.url.replace(/\/+$/, '');
    setHidden(this, { apiKey: config.apiKey });
  }

  private request(path: string, method = 'GET', body?: unknown): Promise<any> {
    return requestJson(
      'Qdrant', `${this.url}${path}`,
      { method, body: body === undefined ? undefined : JSON.stringify(body) }, { 'api-key': this.apiKey },
    );
  }

  private at(indexName: string, rest = ''): string {
    return `/collections/${encodeURIComponent(indexName)}${rest}`;
  }

  /**
   * Send a request with a filter. Qdrant Cloud refuses to filter on a field
   * without a payload index, so make the index it names and ask again.
   */
  private async filtered(indexName: string, path: string, filter: Record<string, any> | undefined, body: object): Promise<any> {
    const made = new Set<string>();
    for (;;) {
      try {
        return await this.request(this.at(indexName, path), 'POST', { ...body, filter: filterOf(filter) });
      } catch (error) {
        const field = /Index required but not found for \\?"([^"\\]+)\\?"/.exec((error as Error).message)?.[1];
        if (!field || !filter || !(field in filter) || made.has(field)) throw error;
        made.add(field);
        const value = Array.isArray(filter[field]) ? filter[field][0] : filter[field];
        const schema = typeof value === 'boolean' ? 'bool' : typeof value === 'number' ? 'integer' : 'keyword';
        await this.request(this.at(indexName, '/index?wait=true'), 'PUT', { field_name: field, field_schema: schema });
      }
    }
  }

  async createIndex(params: CreateIndexParams): Promise<void> {
    await this.request(this.at(params.indexName), 'PUT', {
      vectors: { size: params.dimension, distance: DISTANCES[params.metric || 'cosine'] }
    });
  }

  async listIndexes(): Promise<string[]> {
    const response = await this.request('/collections');
    return (response.result?.collections || []).map((c: any) => c.name);
  }

  async describeIndex(indexName: string): Promise<IndexStats> {
    const { result } = await this.request(this.at(indexName));
    const config = result?.config?.params?.vectors;
    const metric = (Object.keys(DISTANCES) as IndexStats['metric'][]).find((name) => DISTANCES[name] === config?.distance);
    return {
      dimension: config?.size || 0,
      count: result?.points_count || 0,
      metric: metric ?? 'cosine'
    };
  }

  async deleteIndex(indexName: string): Promise<void> {
    await this.request(this.at(indexName), 'DELETE');
  }

  async upsert(params: UpsertParams): Promise<string[]> {
    const points = await Promise.all(params.vectors.map(async (v) => {
      const id = await pointId(v.id);
      return {
        id,
        vector: v.vector,
        payload: {
          ...v.metadata,
          [CONTENT_KEY]: v.content,
          ...(String(id) === String(v.id) ? {} : { [ID_KEY]: v.id })
        }
      };
    }));
    for (const batch of batches(points)) {
      await this.request(this.at(params.indexName, '/points?wait=true'), 'PUT', { points: batch });
    }
    return params.vectors.map(v => v.id);
  }

  async query(params: QueryParams): Promise<QueryResult[]> {
    const response = await this.filtered(params.indexName, '/points/query', params.filter, {
      query: params.vector,
      limit: params.topK || 10,
      with_payload: params.includeMetadata !== false ? true : [CONTENT_KEY, ID_KEY],
      with_vector: params.includeVectors ?? false
    });
    return (response.result?.points || []).map((point: any) => {
      const { id, metadata, content } = read(point);
      return {
        id,
        score: point.score,
        metadata: params.includeMetadata === false ? undefined : metadata,
        content,
        vector: point.vector ?? undefined
      };
    });
  }

  async list(params: ListParams): Promise<StoredVectorDocument[]> {
    if (params.ids) {
      const ids = await Promise.all(params.ids.map(pointId));
      const { result } = await this.request(this.at(params.indexName, '/points'), 'POST', { ids, with_payload: true });
      return (result as any[]).map(read)
        .filter((doc) => Object.entries(params.filter ?? {}).every(([key, value]) => doc.metadata?.[key] === value))
        .slice(0, params.limit ?? 100);
    }
    const wanted = params.limit ?? 100;
    const found: StoredVectorDocument[] = [];
    let offset: string | number | null | undefined;
    do {
      const { result } = await this.filtered(params.indexName, '/points/scroll', params.filter, {
        limit: Math.min(100, wanted - found.length), offset, with_payload: true, with_vector: false
      });
      found.push(...(result.points as any[]).map(read));
      offset = result.next_page_offset;
    } while (offset !== null && offset !== undefined && found.length < wanted);
    return found;
  }

  async delete(params: DeleteParams): Promise<void> {
    const path = '/points/delete?wait=true';
    if (params.ids) {
      await this.request(this.at(params.indexName, path), 'POST', { points: await Promise.all(params.ids.map(pointId)) });
    } else if (params.filter) {
      await this.filtered(params.indexName, path, params.filter, {});
    }
  }

  async update(indexName: string, id: string, metadata: Record<string, any>): Promise<void> {
    await this.request(this.at(indexName, '/points/payload?wait=true'), 'POST', {
      points: [await pointId(id)],
      payload: metadata
    });
  }
}

export function createQdrantStore(config: QdrantConfig): QdrantVectorStore {
  return new QdrantVectorStore(config);
}
