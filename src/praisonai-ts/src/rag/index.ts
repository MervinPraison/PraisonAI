/**
 * RAG Module Index - Export all RAG utilities
 * 
 * Python parity with praisonaiagents/rag/__init__.py
 */

// Models
export {
  RetrievalStrategy,
  type RetrievalStrategyType,
  type Citation,
  createCitation,
  formatCitation,
  type ContextPack,
  createContextPack,
  hasCitations,
  formatContextPackForPrompt,
  type RAGResult,
  createRAGResult,
  formatAnswerWithCitations,
  type RAGConfig,
  DEFAULT_RAG_TEMPLATE,
  createRAGConfig,
} from './models';

// Retrieval Config
export {
  RetrievalPolicy,
  type RetrievalPolicyType,
  CitationsMode,
  type CitationsModeType,
  type RetrievalConfig,
  createRetrievalConfig,
  createSimpleRetrievalConfig,
  createSmartRetrievalConfig,
} from './retrieval-config';

// Pipeline
export {
  RAG,
  createRAG,
  type RAGOptions,
  type RAGQueryOptions,
  type RAGModel,
  type RetrievedText,
} from './pipeline';
