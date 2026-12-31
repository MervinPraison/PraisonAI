/**
 * Deep research done by the vendor, which searches the web itself:
 * OpenAI's Responses API and Google's Interactions API. Loaded on first use.
 *
 * Both run in the background: one request starts the work, further ones ask
 * whether it is done, so that no connection has to stay open for many minutes.
 */
import { requestJson } from '../utils/request-json';
import { wait } from '../llm/retry';
import { Logger } from '../utils/logger';
import { checkModelRequest } from '../model-harness/guard';
import type {
  Citation, CodeExecutionStep, FileSearchCall, MCPCall, ReasoningStep, ResearchMCPServer, WebSearchCall,
} from './research';

export interface HostedRequest {
  query: string;
  /** Without a vendor prefix. */
  model: string;
  instructions?: string;
  apiKey: string;
  baseUrl: string;
  summaryMode?: 'auto' | 'detailed' | 'concise';
  webSearch: boolean;
  codeInterpreter?: boolean;
  fileIds?: string[];
  mcpServers: ResearchMCPServer[];
  fileSearchStores: string[];
  maxToolCalls?: number;
  previousId?: string;
  /** Longest pause between two questions whether the work is done, in milliseconds. */
  pollIntervalMs: number;
  maxWaitMs: number;
  /** Told once that the work has begun. */
  onStart?: (id: string) => void;
}

export interface HostedResult {
  id: string;
  report: string;
  citations: Citation[];
  reasoning: ReasoningStep[];
  webSearches: WebSearchCall[];
  codeExecutions: CodeExecutionStep[];
  mcpCalls: MCPCall[];
  fileSearches: FileSearchCall[];
  raw: any;
}

/** Collects what both vendors report, in the order it happened. */
class Findings {
  readonly citations: Citation[] = [];
  readonly reasoning: ReasoningStep[] = [];
  readonly webSearches: WebSearchCall[] = [];
  readonly codeExecutions: CodeExecutionStep[] = [];
  readonly mcpCalls: MCPCall[] = [];
  readonly fileSearches: FileSearchCall[] = [];

  think(thought: string | undefined, more: Partial<ReasoningStep> = {}): void {
    if (thought) this.reasoning.push({ step: this.reasoning.length + 1, thought, ...more });
  }

  search(queries: string[], sources: string[] = []): void {
    if (queries.length === 0) return;
    const query = queries.join('; ');
    this.webSearches.push({ query, results: sources.map((url) => ({ title: url, url })), count: sources.length });
    this.think(`Searched for: "${query}"`, { action: 'web_search', ...(sources.length ? { result: `Found ${sources.length} results` } : {}) });
  }
}

export async function researchWithOpenAI(request: HostedRequest): Promise<HostedResult> {
  checkModelRequest(request.model);
  if (request.fileSearchStores.length > 0) Logger.warn('DeepResearchAgent: fileSearchStores works with Gemini only and was not used.');
  const tools = [
    ...(request.webSearch ? [{ type: 'web_search' }] : []),
    ...(request.codeInterpreter ? [{ type: 'code_interpreter', container: { type: 'auto', file_ids: request.fileIds ?? [] } }] : []),
    ...request.mcpServers.map(({ label, url, requireApproval }) => ({
      type: 'mcp', server_label: label ?? 'mcp_server', server_url: url, require_approval: requireApproval ?? 'never',
    })),
  ];
  const body = {
    model: request.model,
    ...(request.instructions ? { instructions: request.instructions } : {}),
    input: request.query,
    ...(tools.length > 0 ? { tools } : {}),
    ...(request.webSearch ? { include: ['web_search_call.action.sources'] } : {}),
    ...(request.maxToolCalls ? { max_tool_calls: request.maxToolCalls } : {}),
    ...(request.previousId ? { previous_response_id: request.previousId } : {}),
    background: true,
  };
  const headers = { authorization: `Bearer ${request.apiKey}` };
  const send = (extra: object) => requestJson(`${request.baseUrl}/responses`, { service: 'OpenAI', headers, body: { ...body, ...extra }, startsWork: true });
  const started = await send({ reasoning: { summary: request.summaryMode ?? 'auto' } }).catch((error) => {
    // Models that do not reason, and accounts that are not verified, get no summaries.
    if (error.status === 400 && /reasoning|summar/i.test(error.message)) return send({});
    throw error;
  });

  const done = await untilDone(request, started, {
    ask: () => requestJson(`${request.baseUrl}/responses/${started.id}`, { service: 'OpenAI', method: 'GET', headers }),
    cancel: () => requestJson(`${request.baseUrl}/responses/${started.id}/cancel`, { service: 'OpenAI', headers, maxRetries: 0 }),
  });

  const found = new Findings();
  let report = '';
  for (const item of done.output ?? []) {
    if (item.type === 'reasoning') {
      for (const part of item.summary ?? []) found.think(part.text, { action: 'reasoning' });
    } else if (item.type === 'web_search_call') {
      const { type, query, queries, sources } = item.action ?? {};
      if (type === 'search') found.search(queries?.length ? queries : query ? [query] : [], (sources ?? []).map((s: any) => s.url).filter(Boolean));
    } else if (item.type === 'code_interpreter_call') {
      const output = (item.outputs ?? []).map((each: any) => each.logs).filter(Boolean).join('\n');
      found.codeExecutions.push({ code: item.code ?? '', language: 'python', output, success: item.status === 'completed' });
    } else if (item.type === 'mcp_call') {
      found.mcpCalls.push({
        server: item.server_label, tool: item.name, arguments: parseArguments(item.arguments),
        result: item.output ?? undefined, ...(item.error ? { error: String(item.error?.message ?? item.error) } : {}),
      });
    } else if (item.type === 'message' && item.content?.some((part: any) => part.text)) {
      // The last message is the report. What came before it told the user what was going on.
      report = '';
      found.citations.length = 0;
      for (const part of item.content) {
        if (typeof part.text !== 'string') continue;
        for (const note of part.annotations ?? []) {
          if (note.type !== 'url_citation') continue;
          found.citations.push({
            title: note.title || note.url, url: note.url,
            startIndex: report.length + note.start_index, endIndex: report.length + note.end_index,
          });
        }
        report += part.text;
      }
    }
  }
  return finish('OpenAI', done, report, found, done.error?.message ?? done.incomplete_details?.reason);
}

/** Google's research agents take `agent`; every other name is a model that is given Google Search. */
const GEMINI_AGENT = /^(?:deep-research|antigravity)/i;

export async function researchWithGemini(request: HostedRequest): Promise<HostedResult> {
  checkModelRequest(request.model);
  const isAgent = GEMINI_AGENT.test(request.model);
  const unused = [
    request.fileIds?.length && 'fileIds',
    request.maxToolCalls && 'maxIterations',
    request.summaryMode && request.summaryMode !== 'auto' && 'summaryMode',
  ].filter(Boolean);
  if (unused.length > 0) Logger.warn(`DeepResearchAgent: ${unused.join(', ')} works with OpenAI only and was not used.`);

  const extra = [
    ...(request.fileSearchStores.length > 0 ? [{ type: 'file_search', file_search_store_names: request.fileSearchStores }] : []),
    ...request.mcpServers.map(({ label, url }) => ({ type: 'mcp_server', name: label ?? 'mcp_server', url })),
  ];
  // Left out, an agent has all three of these. Naming any tool replaces them.
  const own = [
    ...(request.webSearch ? [{ type: 'google_search' }, { type: 'url_context' }] : []),
    ...(isAgent || request.codeInterpreter ? [{ type: 'code_execution' }] : []),
  ];
  const tools = isAgent && request.webSearch && extra.length === 0 ? [] : [...own, ...extra];
  const headers = { 'x-goog-api-key': request.apiKey, 'api-revision': '2026-05-20' };
  const started = await requestJson(`${request.baseUrl}/interactions`, {
    service: 'Gemini',
    headers,
    startsWork: true,
    body: {
      ...(isAgent
        ? { agent: request.model, agent_config: { type: 'deep-research', thinking_summaries: 'auto' } }
        : { model: request.model }),
      input: request.instructions ? `${request.instructions}\n\n${request.query}` : request.query,
      ...(tools.length > 0 ? { tools } : {}),
      ...(request.previousId ? { previous_interaction_id: request.previousId } : {}),
      background: true,
      store: true,
    },
  });

  const done = await untilDone(request, started, {
    ask: () => requestJson(`${request.baseUrl}/interactions/${started.id}`, { service: 'Gemini', method: 'GET', headers }),
    cancel: () => requestJson(`${request.baseUrl}/interactions/${started.id}/cancel`, { service: 'Gemini', headers, maxRetries: 0 }),
  });

  const found = new Findings();
  const code = new Map<string, CodeExecutionStep>();
  const calls = new Map<string, MCPCall>();
  let report = '';
  for (const step of done.steps ?? []) {
    if (step.type === 'thought') {
      for (const part of step.summary ?? []) found.think(part.text, { action: 'reasoning' });
    } else if (step.type === 'google_search_call') {
      found.search(step.arguments?.queries ?? []);
    } else if (step.type === 'code_execution_call') {
      const execution = { code: step.arguments?.code ?? '', language: step.arguments?.language ?? 'python', success: true };
      code.set(step.id, execution);
      found.codeExecutions.push(execution);
    } else if (step.type === 'code_execution_result') {
      const text = textOf(step.result);
      Object.assign(code.get(step.call_id) ?? {}, step.is_error ? { error: text, success: false } : { output: text });
    } else if (step.type === 'mcp_server_tool_call') {
      const call: MCPCall = { server: step.server_name, tool: step.name, arguments: step.arguments ?? {} };
      calls.set(step.id, call);
      found.mcpCalls.push(call);
    } else if (step.type === 'mcp_server_tool_result') {
      Object.assign(calls.get(step.call_id) ?? {}, step.is_error ? { error: textOf(step.result) } : { result: step.result });
    } else if (step.type === 'file_search_call') {
      // Google does not say what it looked for.
      found.fileSearches.push({ query: '', files: request.fileSearchStores });
    } else if (step.type === 'model_output' && step.content?.some((part: any) => part.text)) {
      report = '';
      found.citations.length = 0;
      for (const part of step.content) {
        if (part.type !== 'text') continue;
        for (const note of part.annotations ?? []) {
          if (note.type !== 'url_citation' || !note.url) continue;
          found.citations.push({
            title: note.title || note.url, url: note.url,
            ...(note.end_index === undefined ? {} : {
              startIndex: report.length + characters(part.text, note.start_index ?? 0),
              endIndex: report.length + characters(part.text, note.end_index),
            }),
          });
        }
        report += part.text;
      }
    }
  }
  return finish('Gemini', done, report, found, done.errors?.[0]?.message ?? done.error?.message);
}

/** Google counts in UTF-8 bytes, JavaScript in UTF-16 units. */
function characters(text: string, bytes: number): number {
  return new TextDecoder().decode(new TextEncoder().encode(text).subarray(0, bytes)).length;
}

function textOf(result: unknown): string {
  if (typeof result === 'string') return result;
  if (Array.isArray(result)) return result.map((part) => part?.text ?? '').join('');
  return result === undefined ? '' : JSON.stringify(result);
}

function parseArguments(text: unknown): Record<string, any> {
  if (typeof text !== 'string') return (text as any) ?? {};
  try {
    return JSON.parse(text);
  } catch {
    return { text };
  }
}

const RUNNING = new Set(['queued', 'in_progress']);

/** Ask again, first after a second and then more rarely, until the work is no longer running. */
async function untilDone(
  request: HostedRequest, started: any, { ask, cancel }: { ask: () => Promise<any>; cancel: () => Promise<any> }
): Promise<any> {
  if (typeof started?.id === 'string') request.onStart?.(started.id);
  const deadline = Date.now() + request.maxWaitMs;
  let current = started;
  for (let pause = 1000; RUNNING.has(current.status); pause *= 1.5) {
    const left = deadline - Date.now();
    if (left <= 0) {
      // Work that nobody waits for would still be billed.
      await cancel().catch(() => undefined);
      throw new Error(`Deep research was not finished after ${request.maxWaitMs / 1000} s and was cancelled (${started.id}).`);
    }
    await wait(Math.min(pause, request.pollIntervalMs, left));
    current = await ask();
  }
  return current;
}

function finish(service: string, done: any, report: string, found: Findings, why?: string): HostedResult {
  if (!report || !['completed', 'incomplete'].includes(done.status)) {
    throw new Error(`${service} deep research ${done.status === 'completed' ? 'gave no report' : `ended as '${done.status}'`}${why ? `: ${why}` : '.'}`);
  }
  if (done.status === 'incomplete') Logger.warn(`DeepResearchAgent: the report is incomplete${why ? ` (${why})` : ''}.`);
  const { citations, reasoning, webSearches, codeExecutions, mcpCalls, fileSearches } = found;
  return { id: done.id, report, citations, reasoning, webSearches, codeExecutions, mcpCalls, fileSearches, raw: done };
}
