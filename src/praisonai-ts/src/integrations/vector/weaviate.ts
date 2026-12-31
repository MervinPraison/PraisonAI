/**
 * Weaviate Vector Store Integration
 *
 * REST and GraphQL. Weaviate has a fixed schema, so an index made here has four
 * properties: the text, the metadata as JSON, the metadata as `key=value` entries
 * to filter on, and the document id (Weaviate itself takes only UUIDs).
 */

import {
  BaseVectorStore, CreateIndexParams, UpsertParams, QueryParams, DeleteParams, ListParams,
  QueryResult, IndexStats, StoredVectorDocument,
} from './base';
import { batches, requestJson, uuidFor } from './wire';
import { setHidden } from '../../utils/hidden';

export interface WeaviateConfig {
  /** Server name, with a port if needed ("localhost:8080"), or a whole address ("http://localhost:8080"). */
  host: string;
  apiKey?: string;
  scheme?: 'http' | 'https';
}

const DISTANCES: Record<string, string> = { cosine: 'cosine', euclidean: 'l2-squared', dotProduct: 'dot' };

/** One entry per metadata value; a list matches on each of its values. */
function tagsOf(metadata: Record<string, any> = {}): string[] {
  return Object.entries(metadata).flatMap(([key, value]) =>
    value === null || value === undefined ? []
      : (Array.isArray(value) ? value : [value]).map((entry) => `${key}=${JSON.stringify(entry)}`));
}

const propertiesOf = (doc: StoredVectorDocument) => ({
  content: doc.content ?? '',
  metadata: JSON.stringify(doc.metadata ?? {}),
  tags: tagsOf(doc.metadata),
  docId: doc.id,
});

function metadataOf(stored: unknown): Record<string, any> {
  if (typeof stored !== 'string') return (stored as Record<string, any>) ?? {};
  return JSON.parse(stored);
}

export class WeaviateVectorStore extends BaseVectorStore {
  private readonly baseUrl: string;
  private apiKey!: string | undefined;

  constructor(config: WeaviateConfig & { id?: string }) {
    super({ id: config.id || 'weaviate', name: 'WeaviateVectorStore' });
    const address = config.host.includes('://') ? config.host : `${config.scheme || 'https'}://${config.host}`;
    this.baseUrl = address.replace(/\/+$/, '');
    setHidden(this, { apiKey: config.apiKey });
  }

  private request(path: string, method = 'GET', body?: unknown): Promise<any> {
    return requestJson(
      'Weaviate', `${this.baseUrl}${path}`,
      { method, body: body === undefined ? undefined : JSON.stringify(body) },
      { Authorization: this.apiKey && `Bearer ${this.apiKey}` },
    );
  }

  /** GraphQL answers 200 to a query that failed. */
  private async graphql(query: string): Promise<any> {
    const response = await this.request('/v1/graphql', 'POST', { query });
    if (response.errors?.length) {
      throw new Error(`Weaviate query error: ${response.errors.map((e: any) => e.message).join('; ')}`);
    }
    return response.data;
  }

  /** Class names start with a capital and have only letters, digits and underscores. */
  private toClassName(indexName: string): string {
    const name = indexName.replace(/[^A-Za-z0-9_]/g, '_');
    return /^[A-Za-z]/.test(name) ? name.charAt(0).toUpperCase() + name.slice(1) : `Index_${name}`;
  }

  async createIndex(params: CreateIndexParams): Promise<void> {
    const exact = { indexSearchable: false, tokenization: 'field' };
    await this.request('/v1/schema', 'POST', {
      class: this.toClassName(params.indexName),
      vectorizer: 'none',
      vectorIndexConfig: { distance: DISTANCES[params.metric || 'cosine'] },
      properties: [
        { name: 'content', dataType: ['text'] },
        { name: 'metadata', dataType: ['text'], indexFilterable: false, indexSearchable: false },
        { name: 'tags', dataType: ['text[]'], ...exact },
        { name: 'docId', dataType: ['text'], ...exact }
      ]
    });
  }

  /** Names as `createIndex` takes them: starting with a small letter. */
  async listIndexes(): Promise<string[]> {
    const response = await this.request('/v1/schema');
    return (response.classes || []).map((c: any) => c.class.charAt(0).toLowerCase() + c.class.slice(1));
  }

  async hasIndex(indexName: string): Promise<boolean> {
    const className = this.toClassName(indexName);
    const response = await this.request('/v1/schema');
    return (response.classes || []).some((c: any) => c.class === className);
  }

  async describeIndex(indexName: string): Promise<IndexStats> {
    const className = this.toClassName(indexName);
    const response = await this.request(`/v1/schema/${className}`);
    const data = await this.graphql(`{ Aggregate { ${className} { meta { count } } } }`);
    const metric = (Object.keys(DISTANCES) as IndexStats['metric'][])
      .find((name) => DISTANCES[name] === response.vectorIndexConfig?.distance);
    return {
      dimension: response.vectorIndexConfig?.dimensions || 0, // Weaviate does not tell
      count: data?.Aggregate?.[className]?.[0]?.meta?.count || 0,
      metric: metric ?? 'cosine'
    };
  }

  async deleteIndex(indexName: string): Promise<void> {
    await this.request(`/v1/schema/${this.toClassName(indexName)}`, 'DELETE');
  }

  async upsert(params: UpsertParams): Promise<string[]> {
    const className = this.toClassName(params.indexName);
    const objects = await Promise.all(params.vectors.map(async (v) => ({
      class: className,
      id: await uuidFor(v.id),
      vector: v.vector,
      properties: propertiesOf(v)
    })));
    for (const batch of batches(objects)) {
      // The batch answers 200 even when an object in it was refused.
      const answers: any[] = await this.request('/v1/batch/objects', 'POST', { objects: batch });
      const failed = answers.flatMap((a) => (a.result?.errors?.error ?? []).map((e: any) => `${a.properties?.docId ?? a.id}: ${e.message}`));
      if (failed.length > 0) throw new Error(`Weaviate did not store ${failed.length} of ${batch.length} documents. ${failed[0]}`);
    }
    return params.vectors.map(v => v.id);
  }

  private async get(indexName: string, args: string[], additional: string[]): Promise<any[]> {
    const className = this.toClassName(indexName);
    const extra = `_additional { ${additional.join(' ')} }`;
    const data = await this.graphql(`{ Get { ${className}(${args.join(' ')}) { ${extra} content metadata docId } } }`);
    return data?.Get?.[className] || [];
  }

  private static read(object: any): StoredVectorDocument {
    return { id: object.docId || object._additional.id, metadata: metadataOf(object.metadata), content: object.content };
  }

  async query(params: QueryParams): Promise<QueryResult[]> {
    const found = await this.get(
      params.indexName,
      [`nearVector: { vector: [${params.vector.map(Number).join(',')}] }`, `limit: ${Number(params.topK || 10)}`, ...whereOf(params.filter)],
      ['id', 'distance', ...(params.includeVectors ? ['vector'] : [])],
    );
    return found.map((r) => {
      const { id, metadata, content } = WeaviateVectorStore.read(r);
      return {
        id,
        score: 1 - (r._additional.distance || 0), // Convert distance to similarity
        metadata: params.includeMetadata === false ? undefined : metadata,
        content,
        vector: r._additional.vector
      };
    });
  }

  async list(params: ListParams): Promise<StoredVectorDocument[]> {
    const wanted = params.limit ?? 100;
    const found: StoredVectorDocument[] = [];
    if (params.ids) {
      for (const id of params.ids) {
        try {
          const object = await this.object(params.indexName, id);
          found.push({ id, metadata: metadataOf(object.properties?.metadata), content: object.properties?.content });
        } catch (error) {
          if ((error as { status?: number }).status !== 404) throw error;
        }
      }
      return found
        .filter((doc) => Object.entries(params.filter ?? {}).every(([key, value]) => doc.metadata?.[key] === value))
        .slice(0, wanted);
    }
    while (found.length < wanted) {
      const limit = Math.min(100, wanted - found.length);
      const page = await this.get(params.indexName, [`limit: ${limit}`, `offset: ${found.length}`, ...whereOf(params.filter)], ['id']);
      found.push(...page.map(WeaviateVectorStore.read));
      if (page.length < limit) break;
    }
    return found;
  }

  private async object(indexName: string, id: string, method = 'GET', body?: unknown): Promise<any> {
    return this.request(`/v1/objects/${this.toClassName(indexName)}/${await uuidFor(id)}`, method, body);
  }

  async delete(params: DeleteParams): Promise<void> {
    if (params.ids) {
      for (const id of params.ids) {
        try {
          await this.object(params.indexName, id, 'DELETE');
        } catch (error) {
          if ((error as { status?: number }).status !== 404) throw error; // already gone
        }
      }
    } else if (params.filter) {
      const tags = tagsOf(params.filter);
      if (tags.length === 0) return;
      const match = {
        class: this.toClassName(params.indexName),
        where: { path: ['tags'], operator: 'ContainsAll', valueTextArray: tags }
      };
      for (;;) { // one call deletes a limited number
        const { results } = await this.request('/v1/batch/objects', 'DELETE', { match });
        if (results?.failed) throw new Error(`Weaviate could not delete ${results.failed} documents.`);
        if (!results?.successful || results.matches <= results.limit) return;
      }
    }
  }

  async update(indexName: string, id: string, metadata: Record<string, any>): Promise<void> {
    const { properties = {} } = await this.object(indexName, id);
    const merged = { ...metadataOf(properties.metadata), ...metadata };
    await this.object(indexName, id, 'PATCH', {
      class: this.toClassName(indexName),
      properties: { metadata: JSON.stringify(merged), tags: tagsOf(merged) }
    });
  }
}

function whereOf(filter?: Record<string, any>): string[] {
  const tags = tagsOf(filter);
  return tags.length === 0 ? [] : [`where: { path: ["tags"], operator: ContainsAll, valueText: ${JSON.stringify(tags)} }`];
}

export function createWeaviateStore(config: WeaviateConfig): WeaviateVectorStore {
  return new WeaviateVectorStore(config);
}
