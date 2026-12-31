/**
 * Pinecone Vector Store Integration
 *
 * REST API, version 2025-10. New vectors can take a few seconds before a query finds them.
 */

import {
  BaseVectorStore, CreateIndexParams, UpsertParams, QueryParams, DeleteParams, ListParams,
  QueryResult, IndexStats, StoredVectorDocument,
} from './base';
import { batches, packMetadata, requestJson, unpackMetadata } from './wire';
import { setHidden } from '../../utils/hidden';

export interface PineconeConfig {
  apiKey: string;
  /** Not used by Pinecone's current API. */
  environment?: string;
  /** Not used by Pinecone's current API. */
  projectId?: string;
  /** Keep this data apart from other data in the same index. */
  namespace?: string;
  /** Where `createIndex` puts a new index (default "aws" and "us-east-1"). */
  cloud?: string;
  region?: string;
  /** Address of the index, when you know it. Else it is looked up by name. */
  host?: string;
  /** Address of the control API (default "https://api.pinecone.io"). */
  controllerUrl?: string;
}

const API_VERSION = '2025-10';

/** Metadata key for a document's text. Prefixed, so it can't hide a caller's own key. */
const CONTENT_KEY = '_praisonai_content';

const METRICS: Record<string, 'cosine' | 'euclidean' | 'dotProduct'> = {
  cosine: 'cosine', euclidean: 'euclidean', dotproduct: 'dotProduct',
};

/** Pinecone allows lower-case letters, digits and hyphens. */
const nameOf = (indexName: string): string => indexName.toLowerCase().replace(/[^a-z0-9-]/g, '-');

export class PineconeVectorStore extends BaseVectorStore {
  private apiKey!: string;
  private readonly baseUrl: string;
  private readonly host?: string;
  private readonly namespace?: string;
  private readonly place: { cloud: string; region: string };
  private readonly indexHosts: Map<string, string> = new Map();

  constructor(config: PineconeConfig & { id?: string }) {
    super({ id: config.id || 'pinecone', name: 'PineconeVectorStore' });
    setHidden(this, { apiKey: config.apiKey });
    this.baseUrl = (config.controllerUrl || 'https://api.pinecone.io').replace(/\/+$/, '');
    this.host = config.host;
    this.namespace = config.namespace;
    this.place = { cloud: config.cloud || 'aws', region: config.region || 'us-east-1' };
  }

  private send(url: string, method: string, body?: unknown): Promise<any> {
    return requestJson(
      'Pinecone', url, { method, body: body === undefined ? undefined : JSON.stringify(body) },
      { 'Api-Key': this.apiKey, 'X-Pinecone-Api-Version': API_VERSION },
    );
  }

  private request(path: string, method = 'GET', body?: unknown): Promise<any> {
    return this.send(`${this.baseUrl}${path}`, method, body);
  }

  private async indexRequest(indexName: string, path: string, method = 'POST', body?: Record<string, unknown>): Promise<any> {
    const name = nameOf(indexName);
    let host = this.host ?? this.indexHosts.get(name);
    if (!host) {
      host = (await this.request(`/indexes/${name}`)).host as string;
      this.indexHosts.set(name, host);
    }
    const address = (host.includes('://') ? host : `https://${host}`).replace(/\/+$/, '');
    return this.send(`${address}${path}`, method, body && { ...body, namespace: this.namespace });
  }

  async createIndex(params: CreateIndexParams): Promise<void> {
    const name = nameOf(params.indexName);
    let info = await this.request('/indexes', 'POST', {
      name,
      dimension: params.dimension,
      metric: (params.metric || 'cosine').toLowerCase(),
      spec: { serverless: this.place },
    });

    // Wait for index to be ready
    const giveUp = Date.now() + 120_000;
    for (let pause = 100; info.status?.ready !== true; pause = Math.min(pause * 2, 2000)) {
      if (Date.now() > giveUp) throw new Error(`Pinecone index ${name} was created, but is not ready after 2 minutes.`);
      await new Promise(r => setTimeout(r, pause));
      try {
        info = await this.request(`/indexes/${name}`);
      } catch {
        // Index not ready yet
      }
    }
  }

  async listIndexes(): Promise<string[]> {
    const response = await this.request('/indexes');
    return (response.indexes || []).map((idx: any) => idx.name);
  }

  async hasIndex(indexName: string): Promise<boolean> {
    return (await this.listIndexes()).includes(nameOf(indexName));
  }

  async describeIndex(indexName: string): Promise<IndexStats> {
    const info = await this.request(`/indexes/${nameOf(indexName)}`);
    const stats = await this.indexRequest(indexName, '/describe_index_stats', 'POST', {});
    return {
      dimension: info.dimension,
      count: (this.namespace ? stats.namespaces?.[this.namespace]?.vectorCount : stats.totalVectorCount) || 0,
      metric: METRICS[info.metric] || 'cosine'
    };
  }

  async deleteIndex(indexName: string): Promise<void> {
    const name = nameOf(indexName);
    await this.request(`/indexes/${name}`, 'DELETE');
    this.indexHosts.delete(name);
  }

  async upsert(params: UpsertParams): Promise<string[]> {
    const vectors = params.vectors.map(v => ({
      id: v.id,
      values: v.vector,
      metadata: this.stored(v)
    }));
    for (const batch of batches(vectors)) { // Pinecone refuses a request above 2 MB
      await this.indexRequest(params.indexName, '/vectors/upsert', 'POST', { vectors: batch });
    }
    return params.vectors.map(v => v.id);
  }

  /** Pinecone keeps only vectors and metadata, so the text goes in there. */
  private stored(doc: StoredVectorDocument): Record<string, any> | undefined {
    if (doc.content === undefined) return doc.metadata && packMetadata(doc.metadata);
    return { ...packMetadata(doc.metadata), [CONTENT_KEY]: doc.content };
  }

  private static read(record: { id: string; metadata?: Record<string, any> }): StoredVectorDocument {
    const { [CONTENT_KEY]: content, ...metadata } = record.metadata ?? {};
    return { id: record.id, metadata: record.metadata && unpackMetadata(metadata), content };
  }

  async query(params: QueryParams): Promise<QueryResult[]> {
    // The text is part of the metadata, so that is always asked for.
    const response = await this.indexRequest(params.indexName, '/query', 'POST', {
      vector: params.vector,
      topK: params.topK || 10,
      filter: params.filter,
      includeMetadata: true,
      includeValues: params.includeVectors
    });

    return (response.matches || []).map((match: any) => {
      const { id, metadata, content } = PineconeVectorStore.read(match);
      return {
        id,
        score: match.score,
        metadata: params.includeMetadata === false ? undefined : metadata,
        content,
        vector: match.values?.length ? match.values : undefined
      };
    });
  }

  async list(params: ListParams): Promise<StoredVectorDocument[]> {
    const wanted = params.limit ?? 100;
    const found: StoredVectorDocument[] = [];
    let paginationToken: string | undefined;
    if (params.filter && !params.ids) {
      do {
        const page = await this.indexRequest(params.indexName, '/vectors/fetch_by_metadata', 'POST', {
          filter: params.filter, limit: Math.min(100, wanted - found.length), paginationToken
        });
        found.push(...Object.values<any>(page.vectors ?? {}).map(PineconeVectorStore.read));
        paginationToken = page.pagination?.next;
      } while (paginationToken && found.length < wanted);
      return found.slice(0, wanted);
    }

    const fetchIds = async (ids: string[]) => {
      for (let i = 0; i < ids.length; i += 50) { // the ids are part of the address
        const query = new URLSearchParams(ids.slice(i, i + 50).map((id) => ['ids', id]));
        if (this.namespace) query.set('namespace', this.namespace);
        const page = await this.indexRequest(params.indexName, `/vectors/fetch?${query}`, 'GET');
        found.push(...Object.values<any>(page.vectors ?? {}).map(PineconeVectorStore.read));
      }
    };
    if (params.ids) {
      await fetchIds(params.ids);
      return found
        .filter((doc) => Object.entries(params.filter ?? {}).every(([key, value]) => doc.metadata?.[key] === value))
        .slice(0, wanted);
    }
    do {
      const query = new URLSearchParams({ limit: String(Math.min(100, wanted - found.length)) });
      if (this.namespace) query.set('namespace', this.namespace);
      if (paginationToken) query.set('paginationToken', paginationToken);
      const page = await this.indexRequest(params.indexName, `/vectors/list?${query}`, 'GET');
      await fetchIds((page.vectors ?? []).map((v: any) => v.id));
      paginationToken = page.pagination?.next;
    } while (paginationToken && found.length < wanted);
    return found.slice(0, wanted);
  }

  async delete(params: DeleteParams): Promise<void> {
    if (params.ids) {
      for (let i = 0; i < params.ids.length; i += 1000) {
        await this.indexRequest(params.indexName, '/vectors/delete', 'POST', { ids: params.ids.slice(i, i + 1000) });
      }
    } else if (params.filter) {
      await this.indexRequest(params.indexName, '/vectors/delete', 'POST', { filter: params.filter });
    }
  }

  async update(indexName: string, id: string, metadata: Record<string, any>): Promise<void> {
    await this.indexRequest(indexName, '/vectors/update', 'POST', { id, setMetadata: packMetadata(metadata) });
  }
}

export function createPineconeStore(config: PineconeConfig): PineconeVectorStore {
  return new PineconeVectorStore(config);
}
