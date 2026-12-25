/**
 * Knowledge Base (RAG) - Retrieval Augmented Generation
 */

import type { EntrySearch, ExcerptCache } from '../search/entries';

export interface Document {
  id: string;
  content: string;
  metadata?: Record<string, any>;
  embedding?: number[];
}

export interface SearchResult {
  document: Document;
  score: number;
  /** The best passages of a long document, unless it holds the whole query as typed. */
  excerpt?: string;
}

export interface EmbeddingProvider {
  embed(text: string): Promise<number[]>;
  embedBatch(texts: string[]): Promise<number[][]>;
}

export interface KnowledgeBaseConfig {
  embeddingProvider?: EmbeddingProvider;
  /** Least similarity of a result when there is an embedding provider. Default: none, the best `maxResults` are returned. */
  similarityThreshold?: number;
  maxResults?: number;
}

/**
 * Simple in-memory vector store for RAG
 */
export class KnowledgeBase {
  private documents: Map<string, Document> = new Map();
  private embeddingProvider?: EmbeddingProvider;
  private similarityThreshold: number;
  /** Filled on the first search. */
  private finder?: EntrySearch<Document>;
  private readonly excerpts: ExcerptCache = new Map();
  private maxResults: number;

  constructor(config: KnowledgeBaseConfig = {}) {
    this.embeddingProvider = config.embeddingProvider;
    // No fixed cut-off: a good match scores 0.3 with one embedding model and 0.8 with another.
    this.similarityThreshold = config.similarityThreshold ?? Number.MIN_VALUE;
    this.maxResults = config.maxResults ?? 5;
  }

  /**
   * Add a document to the knowledge base
   */
  async add(doc: Omit<Document, 'embedding'>): Promise<Document> {
    const document: Document = { ...doc };
    
    if (this.embeddingProvider) {
      document.embedding = await this.embeddingProvider.embed(doc.content);
    }
    
    this.documents.set(doc.id, document);
    return document;
  }

  /**
   * Add multiple documents
   */
  async addBatch(docs: Array<Omit<Document, 'embedding'>>): Promise<Document[]> {
    if (this.embeddingProvider && docs.length > 0) {
      const embeddings = await this.embeddingProvider.embedBatch(docs.map(d => d.content));
      if (embeddings.length !== docs.length) {
        throw new Error(`Expected ${docs.length} embeddings, received ${embeddings.length}`);
      }
      return docs.map((doc, i) => {
        const document: Document = { ...doc, embedding: embeddings[i] };
        this.documents.set(doc.id, document);
        return document;
      });
    }
    
    return Promise.all(docs.map(doc => this.add(doc)));
  }

  /**
   * Get a document by ID
   */
  get(id: string): Document | undefined {
    return this.documents.get(id);
  }

  /**
   * Delete a document
   */
  delete(id: string): boolean {
    return this.documents.delete(id);
  }

  /**
   * The documents that answer `query` best, best first: by meaning with an
   * embedding provider, by the words of the query without one.
   */
  async search(query: string, limit?: number): Promise<SearchResult[]> {
    const { EntrySearch, excerptOf } = await import('../search/entries');
    this.finder ??= new EntrySearch<Document>({ embedder: this.embeddingProvider, lowest: this.similarityThreshold });
    const hits = await this.finder.search(() => this.documents.values(), query, limit ?? this.maxResults);
    return hits.map(({ item, score, exact }) => {
      const excerpt = exact ? undefined : excerptOf(item.content, query, this.excerpts);
      return excerpt === undefined ? { document: item, score } : { document: item, score, excerpt };
    });
  }

  /**
   * Get all documents
   */
  list(): Document[] {
    return Array.from(this.documents.values());
  }

  /**
   * Clear all documents
   */
  clear(): void {
    this.documents.clear();
  }

  /**
   * Get document count
   */
  get size(): number {
    return this.documents.size;
  }

  /**
   * Build context from search results for RAG
   */
  buildContext(results: SearchResult[]): string {
    if (results.length === 0) return '';
    
    return results
      .map((r, i) => `[${i + 1}] ${r.excerpt ?? r.document.content}`)
      .join('\n\n');
  }
}

/**
 * Create a knowledge base
 */
export function createKnowledgeBase(config?: KnowledgeBaseConfig): KnowledgeBase {
  return new KnowledgeBase(config);
}
