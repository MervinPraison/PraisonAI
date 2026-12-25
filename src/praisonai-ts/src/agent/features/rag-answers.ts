/** `agent.query()` and `agent.retrieve()`: answers from the agent's knowledge, with sources. Imported on first use. */
import { RAG, type RAGModel } from '../../rag/pipeline';
import type { ContextPack } from '../../rag/models';
import type { AgentKnowledgeStore } from './knowledge-input';

/** `RAG` over the agent's knowledge, answered by the agent's own model. */
export function agentRAG(knowledge: AgentKnowledgeStore, llm: RAGModel): RAG {
  const { limit, maxResults } = knowledge as { limit?: unknown; maxResults?: unknown };
  const topK = [limit, maxResults].find((value): value is number => typeof value === 'number') ?? 5;
  return new RAG({ knowledge, llm, config: { topK } });
}

/** Python's prompt for `chat_with_context()`. */
export function promptWithContext(message: string, { context }: ContextPack): string {
  return `Based on the following context, answer the question.\n\nContext:\n${context}\n\nQuestion: ${message}\n\nAnswer:`;
}

export function withSources(answer: string, { citations }: ContextPack): string {
  if (citations.length === 0) return answer;
  return `${answer}\n\nSources:\n${citations.map(({ id, source }) => `  [${id}] ${source}\n`).join('')}`;
}
