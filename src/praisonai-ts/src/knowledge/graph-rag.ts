/**
 * Graph RAG - Graph-based Retrieval Augmented Generation
 * Inspired by mastra's graph-rag module
 */
import { cosineSimilarity } from '../search/entries';
import { createKeywordSearch } from '../search/keyword';

export interface GraphNode {
  id: string;
  type: string;
  content: string;
  metadata?: Record<string, any>;
  embedding?: number[];
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  type: string;
  weight?: number;
  metadata?: Record<string, any>;
}

export interface GraphQueryResult {
  nodes: GraphNode[];
  edges: GraphEdge[];
  paths: GraphNode[][];
  score: number;
}

export interface GraphRAGConfig {
  maxDepth?: number;
  maxNodes?: number;
  minScore?: number;
  includeEdges?: boolean;
}

/** A graph as plain data, for a file or a database. */
export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/**
 * In-memory Graph Store for Graph RAG. `JSON.stringify(store)` saves it and
 * `GraphStore.from(JSON.parse(text))` brings it back.
 */
export class GraphStore {
  static from({ nodes, edges }: GraphData): GraphStore {
    const store = new GraphStore();
    nodes.forEach((node) => store.addNode(node));
    edges.forEach((edge) => store.addEdge(edge));
    return store;
  }

  toJSON(): GraphData {
    return { nodes: this.getAllNodes(), edges: this.getAllEdges() };
  }

  private nodes: Map<string, GraphNode> = new Map();
  private edges: Map<string, GraphEdge> = new Map();
  private adjacencyList: Map<string, Set<string>> = new Map();
  private reverseAdjacencyList: Map<string, Set<string>> = new Map();

  /**
   * Add a node to the graph
   */
  addNode(node: GraphNode): void {
    this.nodes.set(node.id, node);
    if (!this.adjacencyList.has(node.id)) {
      this.adjacencyList.set(node.id, new Set());
    }
    if (!this.reverseAdjacencyList.has(node.id)) {
      this.reverseAdjacencyList.set(node.id, new Set());
    }
  }

  /**
   * Add an edge to the graph
   */
  addEdge(edge: GraphEdge): void {
    const previous = this.edges.get(edge.id);
    this.edges.set(edge.id, edge);

    if (previous && (previous.source !== edge.source || previous.target !== edge.target)) {
      // Another edge may still connect the old endpoints.
      let hasParallelEdge = false;
      for (const candidate of this.edges.values()) {
        if (candidate.source === previous.source && candidate.target === previous.target) {
          hasParallelEdge = true;
          break;
        }
      }
      if (!hasParallelEdge) {
        this.adjacencyList.get(previous.source)?.delete(previous.target);
        this.reverseAdjacencyList.get(previous.target)?.delete(previous.source);
      }
    }
    
    // Update adjacency lists
    if (!this.adjacencyList.has(edge.source)) {
      this.adjacencyList.set(edge.source, new Set());
    }
    this.adjacencyList.get(edge.source)!.add(edge.target);

    if (!this.reverseAdjacencyList.has(edge.target)) {
      this.reverseAdjacencyList.set(edge.target, new Set());
    }
    this.reverseAdjacencyList.get(edge.target)!.add(edge.source);
  }

  /**
   * Get a node by ID
   */
  getNode(id: string): GraphNode | undefined {
    return this.nodes.get(id);
  }

  /**
   * Get all nodes
   */
  getAllNodes(): GraphNode[] {
    return Array.from(this.nodes.values());
  }

  /**
   * Get all edges
   */
  getAllEdges(): GraphEdge[] {
    return Array.from(this.edges.values());
  }

  /**
   * Get neighbors of a node
   */
  getNeighbors(nodeId: string, direction: 'outgoing' | 'incoming' | 'both' = 'both'): GraphNode[] {
    const neighborIds = new Set<string>();

    if (direction === 'outgoing' || direction === 'both') {
      const outgoing = this.adjacencyList.get(nodeId);
      if (outgoing) {
        outgoing.forEach(id => neighborIds.add(id));
      }
    }

    if (direction === 'incoming' || direction === 'both') {
      const incoming = this.reverseAdjacencyList.get(nodeId);
      if (incoming) {
        incoming.forEach(id => neighborIds.add(id));
      }
    }

    return Array.from(neighborIds)
      .map(id => this.nodes.get(id))
      .filter((n): n is GraphNode => n !== undefined);
  }

  /**
   * Get edges between two nodes
   */
  getEdgesBetween(sourceId: string, targetId: string): GraphEdge[] {
    return Array.from(this.edges.values()).filter(
      e => (e.source === sourceId && e.target === targetId) ||
           (e.source === targetId && e.target === sourceId)
    );
  }

  /**
   * Find paths between two nodes using BFS
   */
  findPaths(startId: string, endId: string, maxDepth: number = 3): GraphNode[][] {
    const paths: GraphNode[][] = [];
    const queue: Array<{ path: string[]; visited: Set<string> }> = [
      { path: [startId], visited: new Set([startId]) }
    ];

    while (queue.length > 0) {
      const { path, visited } = queue.shift()!;
      const currentId = path[path.length - 1];

      if (currentId === endId) {
        paths.push(path.map(id => this.nodes.get(id)!).filter(n => n));
        continue;
      }

      if (path.length >= maxDepth) {
        continue;
      }

      const neighbors = this.adjacencyList.get(currentId) || new Set();
      for (const neighborId of neighbors) {
        if (!visited.has(neighborId)) {
          const newVisited = new Set(visited);
          newVisited.add(neighborId);
          queue.push({ path: [...path, neighborId], visited: newVisited });
        }
      }
    }

    return paths;
  }

  /**
   * Get subgraph around a node
   */
  getSubgraph(nodeId: string, depth: number = 2): { nodes: GraphNode[]; edges: GraphEdge[] } {
    const visitedNodes = new Set<string>();
    const resultEdges: GraphEdge[] = [];
    const queue: Array<{ id: string; currentDepth: number }> = [{ id: nodeId, currentDepth: 0 }];

    while (queue.length > 0) {
      const { id, currentDepth } = queue.shift()!;
      
      if (visitedNodes.has(id) || currentDepth > depth) {
        continue;
      }
      
      visitedNodes.add(id);

      if (currentDepth < depth) {
        const neighbors = this.getNeighbors(id);
        for (const neighbor of neighbors) {
          if (!visitedNodes.has(neighbor.id)) {
            queue.push({ id: neighbor.id, currentDepth: currentDepth + 1 });
            
            // Add edges
            const edges = this.getEdgesBetween(id, neighbor.id);
            resultEdges.push(...edges);
          }
        }
      }
    }

    const resultNodes = Array.from(visitedNodes)
      .map(id => this.nodes.get(id))
      .filter((n): n is GraphNode => n !== undefined);

    return { nodes: resultNodes, edges: resultEdges };
  }

  /**
   * Clear the graph
   */
  clear(): void {
    this.nodes.clear();
    this.edges.clear();
    this.adjacencyList.clear();
    this.reverseAdjacencyList.clear();
  }

  /**
   * Get graph statistics
   */
  getStats(): { nodeCount: number; edgeCount: number } {
    return {
      nodeCount: this.nodes.size,
      edgeCount: this.edges.size
    };
  }
}

/** Options of `createGraphRAG()`. */
export interface GraphRAGOptions {
  /** Compare by meaning. Without it documents are found by the words of the question. */
  embedFn?: (text: string) => Promise<number[]>;
  /** A graph made or loaded before (default: a new, empty one). */
  graphStore?: GraphStore;
}

/**
 * Graph RAG - Combines graph traversal with vector similarity.
 * It has `search()`, so an agent takes it as `knowledge`.
 */
export class GraphRAG {
  private graphStore: GraphStore;
  private embedFn?: (text: string) => Promise<number[]>;

  constructor(config: GraphRAGOptions = {}) {
    this.graphStore = config.graphStore ?? new GraphStore();
    this.embedFn = config.embedFn;
  }

  /**
   * Add a document as a node
   */
  async addDocument(doc: { id: string; content: string; type?: string; metadata?: Record<string, any> }): Promise<void> {
    const embedding = this.embedFn ? await this.embedFn(doc.content) : undefined;
    
    this.graphStore.addNode({
      id: doc.id,
      type: doc.type || 'document',
      content: doc.content,
      metadata: doc.metadata,
      embedding
    });
  }

  /**
   * Add a relationship between documents
   */
  addRelationship(sourceId: string, targetId: string, type: string, weight?: number): void {
    this.graphStore.addEdge({
      id: `${sourceId}-${type}-${targetId}`,
      source: sourceId,
      target: targetId,
      type,
      weight
    });
  }

  /**
   * Query the graph with a natural language query
   */
  async query(query: string, config: GraphRAGConfig = {}): Promise<GraphQueryResult> {
    const { maxDepth = 2, maxNodes = 10, minScore = 0, includeEdges = true } = config;

    // Get all nodes and score them
    const allNodes = this.graphStore.getAllNodes();
    
    let scoredNodes: Array<{ node: GraphNode; score: number }>;

    if (this.embedFn) {
      // Use embedding similarity
      const queryEmbedding = await this.embedFn(query);
      scoredNodes = allNodes
        .filter(n => n.embedding)
        .map(node => ({
          node,
          score: cosineSimilarity(queryEmbedding, node.embedding!)
        }));
    } else {
      // Only documents that share a word with the query
      scoredNodes = createKeywordSearch<GraphNode>().search(allNodes, query, allNodes.length)
        .map(({ item, score }) => ({ node: item, score }));
    }

    // Filter and sort by score
    scoredNodes = scoredNodes
      .filter(s => s.score >= minScore)
      .sort((a, b) => b.score - a.score);

    // Get top nodes and expand graph
    const topNodes = scoredNodes.slice(0, Math.min(3, maxNodes));
    const resultNodes: GraphNode[] = [];
    const resultEdges: GraphEdge[] = [];
    const seenNodeIds = new Set<string>();

    // The best ones first: the neighbors of one must not push out another
    for (const { node } of topNodes) {
      seenNodeIds.add(node.id);
      resultNodes.push(node);
    }
    for (const { node } of topNodes) {
      const subgraph = this.graphStore.getSubgraph(node.id, maxDepth);
      
      for (const n of subgraph.nodes) {
        if (!seenNodeIds.has(n.id) && resultNodes.length < maxNodes) {
          seenNodeIds.add(n.id);
          resultNodes.push(n);
        }
      }

      if (includeEdges) {
        resultEdges.push(...subgraph.edges);
      }
    }

    // Find paths between top nodes
    const paths: GraphNode[][] = [];
    if (topNodes.length >= 2) {
      for (let i = 0; i < topNodes.length - 1; i++) {
        const foundPaths = this.graphStore.findPaths(
          topNodes[i].node.id,
          topNodes[i + 1].node.id,
          maxDepth
        );
        paths.push(...foundPaths.slice(0, 3));
      }
    }

    return {
      nodes: resultNodes,
      edges: [...new Set(resultEdges)].filter((edge) => seenNodeIds.has(edge.source) && seenNodeIds.has(edge.target)),
      paths,
      score: topNodes.length > 0 ? topNodes[0].score : 0
    };
  }

  /** The best documents and those they lead to, each with its relations as text: what an agent asks for. */
  async search(query: string, limit = 5): Promise<Array<{ id: string; content: string; metadata: Record<string, any> }>> {
    const result = await this.query(query, { maxNodes: limit });
    return result.nodes.map((node) => ({ id: node.id, content: withRelations(node, result), metadata: { source: node.id, ...node.metadata } }));
  }

  /**
   * Get context string from query results: the documents, each with its relations.
   */
  getContext(result: GraphQueryResult): string {
    return result.nodes.map((node) => withRelations(node, result)).join('\n\n---\n\n');
  }

  /**
   * Get the underlying graph store
   */
  getGraphStore(): GraphStore {
    return this.graphStore;
  }
}

/** A document, with a line such as "ts extends js" for each relation that starts at it. */
function withRelations({ id, content }: GraphNode, { edges }: GraphQueryResult): string {
  return [content, ...edges.filter((edge) => edge.source === id).map((edge) => `${id} ${edge.type} ${edge.target}`)].join('\n');
}

// Factory function
export function createGraphRAG(config?: GraphRAGOptions): GraphRAG {
  return new GraphRAG(config);
}
