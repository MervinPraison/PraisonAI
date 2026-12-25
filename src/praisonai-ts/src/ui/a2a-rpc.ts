/**
 * The JSON-RPC side of {@link A2A}: tasks and the methods on them. Loaded with
 * the first call.
 *
 * A2A 1.0 and 0.3 have different method names and spell the same values
 * differently. The method a client calls tells which one it speaks; inside,
 * tasks are kept once, in a neutral form.
 */
import { randomUUID } from 'crypto';
import { isSdkAgent } from '../agent/fork';
import type { Answerer } from '../agent/served-events';
import { redactError } from '../observability/redact';
import { AgentSessions } from '../os/agent-sessions';
import type { A2AAgentCard } from '../protocols';
import { streamRun } from '../utils/event-stream';
import { errorText, HttpError, jsonResponse, readJsonBody, sseEvent, streamResponse } from '../utils/web-server';
import { a2uiMessagesOf, a2uiPart } from './a2ui';
import { promptOf, UnreadablePartError, type Part } from './parts';

/** Tasks kept in memory; of the finished ones the oldest goes first. */
const MAX_TASKS = 10_000;
/** And characters that those tasks hold: one picture has millions. */
const MAX_HELD = 100_000_000;
const MAX_ID_LENGTH = 512;

type State = 'submitted' | 'working' | 'completed' | 'failed' | 'canceled';
type Version = '1.0' | '0.3';

interface Message { messageId: string; role: 'user' | 'agent'; parts: Part[]; metadata?: Record<string, unknown> }
interface Artifact { artifactId: string; name: string; parts: Part[] }

interface Task {
  id: string;
  contextId: string;
  state: State;
  /** Why it failed */
  reason?: string;
  timestamp: string;
  history: Message[];
  /** Characters it holds */
  size: number;
  artifacts: Artifact[];
  metadata?: Record<string, unknown>;
  stop: AbortController;
  watchers: Set<(update: Update) => void>;
  /** Settles when the task has ended. */
  ended: Promise<void>;
}

type Update =
  | { type: 'status' }
  | { type: 'artifact'; artifact: Artifact; append: boolean; lastChunk: boolean };

const isOver = (task: Task): boolean => task.state !== 'submitted' && task.state !== 'working';

/** A JSON-RPC error. `reason` is the name A2A 1.0 gives it. */
class RpcError extends Error {
  constructor(readonly code: number, message: string, readonly reason?: string) {
    super(message);
  }
}
const invalid = (message: string) => new RpcError(-32602, `Invalid params: ${message}`);

/** The 1.0 name of each method, by the names of both versions. */
const METHODS = new Map<string, [name: string, version: Version]>(Object.entries({
  ...Object.fromEntries([
    'SendMessage', 'SendStreamingMessage', 'GetTask', 'ListTasks', 'CancelTask', 'SubscribeToTask', 'GetExtendedAgentCard',
    'CreateTaskPushNotificationConfig', 'GetTaskPushNotificationConfig', 'ListTaskPushNotificationConfigs',
    'DeleteTaskPushNotificationConfig',
  ].map((name) => [name, [name, '1.0'] as [string, Version]])),
  'message/send': ['SendMessage', '0.3'],
  'message/stream': ['SendStreamingMessage', '0.3'],
  'tasks/get': ['GetTask', '0.3'],
  'tasks/list': ['ListTasks', '0.3'],
  'tasks/cancel': ['CancelTask', '0.3'],
  'tasks/resubscribe': ['SubscribeToTask', '0.3'],
  'agent/getAuthenticatedExtendedCard': ['GetExtendedAgentCard', '0.3'],
  'agent/getExtendedCard': ['GetExtendedAgentCard', '0.3'],
  'tasks/pushNotificationConfig/set': ['CreateTaskPushNotificationConfig', '0.3'],
  'tasks/pushNotificationConfig/get': ['GetTaskPushNotificationConfig', '0.3'],
  'tasks/pushNotificationConfig/list': ['ListTaskPushNotificationConfigs', '0.3'],
  'tasks/pushNotificationConfig/delete': ['DeleteTaskPushNotificationConfig', '0.3'],
}));

export interface A2ACallContext {
  /** Every caller has shown the token, so callers may see each other's tasks. */
  private: boolean;
  extendedCard(): Promise<A2AAgentCard>;
}

export class A2ARpc {
  /** Oldest first. */
  private readonly tasks = new Map<string, Task>();
  private held = 0;
  private readonly sessions: AgentSessions;

  constructor(private readonly target: Answerer, maxSessions: number) {
    this.sessions = new AgentSessions(maxSessions);
  }

  async handle(request: Request, context: A2ACallContext): Promise<Response> {
    let id: unknown = null;
    const envelope = (content: object) => ({ jsonrpc: '2.0', id, ...content });
    const failure = (error: unknown) => {
      if (error instanceof UnreadablePartError) error = new RpcError(-32005, error.message, 'CONTENT_TYPE_NOT_SUPPORTED');
      if (!(error instanceof RpcError)) console.error('A2A error:', redactError(error));
      const { code, message, reason } = error instanceof RpcError ? error : new RpcError(-32603, 'Internal error');
      const data = reason && [{ '@type': 'type.googleapis.com/google.rpc.ErrorInfo', reason, domain: 'a2a-protocol.org' }];
      return envelope({ error: { code, message, ...(data && { data }) } });
    };
    try {
      const body = await readJsonBody(request).catch((error) => {
        throw error instanceof HttpError && error.status === 400 ? new RpcError(-32700, 'Parse error: invalid JSON') : error;
      });
      if (['string', 'number'].includes(typeof body?.id)) id = body.id;
      if (body?.jsonrpc !== '2.0' || typeof body.method !== 'string') {
        throw new RpcError(-32600, "Invalid Request: send one object with jsonrpc '2.0' and a method");
      }
      const [method, version] = METHODS.get(body.method) ?? [];
      if (!method || !version) throw new RpcError(-32601, `Method not found: ${body.method}`);
      const asked = request.headers.get('a2a-version');
      if (asked && !/^(0\.3|1)(\.|$)/.test(asked)) {
        throw new RpcError(-32009, `A2A version ${asked} is not supported; use 1.0 or 0.3`, 'VERSION_NOT_SUPPORTED');
      }
      const params = body.params ?? {};
      if (typeof params !== 'object' || Array.isArray(params)) throw invalid('params must be an object');

      if (method === 'SendStreamingMessage' || method === 'SubscribeToTask') {
        // Found and started before the answer begins, so that what is wrong with the call is an ordinary error.
        const task = method === 'SubscribeToTask' ? this.running(params) : this.start(params);
        return streamResponse((gone) => (async function* follow(updates) {
          for await (const update of updates) yield sseEvent(envelope({ result: update }));
        })(this.follow(task, version, gone)));
      }
      return jsonResponse(envelope({ result: await this.call(method, params, version, context) }));
    } catch (error) {
      if (error instanceof HttpError) throw error;
      return jsonResponse(failure(error));
    }
  }

  private async call(method: string, params: any, version: Version, context: A2ACallContext): Promise<unknown> {
    switch (method) {
      case 'SendMessage': {
        const task = this.start(params);
        const { returnImmediately, blocking, historyLength } = params.configuration ?? {};
        if (!returnImmediately && blocking !== false) await task.ended;
        const result = taskOnWire(task, version, lengthOf(historyLength));
        return version === '1.0' ? { task: result } : result;
      }
      case 'GetTask':
        return taskOnWire(this.find(params), version, lengthOf(params.historyLength));
      case 'CancelTask': {
        const task = this.find(params);
        if (isOver(task)) throw new RpcError(-32002, `Task cannot be canceled: it is ${task.state}`, 'TASK_NOT_CANCELABLE');
        this.cancel(task);
        return taskOnWire(task, version);
      }
      case 'ListTasks':
        return this.list(params, version, context);
      case 'GetExtendedAgentCard':
        if (!context.private) {
          throw new RpcError(-32007, 'There is no extended card: the server has no token', 'EXTENDED_AGENT_CARD_NOT_CONFIGURED');
        }
        return context.extendedCard();
      default:
        throw noPush();
    }
  }

  // --- tasks -------------------------------------------------------------

  /** Make a task of a message and start on it, once every parameter is checked. */
  private start(params: any): Task {
    const { message, configuration, metadata } = params;
    if (!message || typeof message !== 'object') throw invalid("'message' required");
    for (const [name, value] of Object.entries({ configuration, metadata, 'message.metadata': message.metadata })) {
      if (typeof (value ?? {}) !== 'object' || Array.isArray(value)) throw invalid(`'${name}' must be an object`);
    }
    for (const name of ['returnImmediately', 'blocking']) {
      if (typeof (configuration?.[name] ?? true) !== 'boolean') throw invalid(`'${name}' must be true or false`);
    }
    lengthOf(configuration?.historyLength);
    if (configuration?.taskPushNotificationConfig ?? configuration?.pushNotificationConfig) throw noPush();
    if (!['user', 'ROLE_USER', undefined].includes(message.role)) throw invalid('the message must come from the user');
    if (message.taskId) {
      const task = this.find({ id: message.taskId });
      throw new RpcError(-32004, `Task ${task.id} takes no further messages; send the message with its contextId only`, 'UNSUPPORTED_OPERATION');
    }
    const parts = readParts(message.parts);
    const prompt = promptOf(parts, isSdkAgent(this.target));
    if (!prompt.text && prompt.attachments.length === 0) throw invalid('the message is empty');

    const task: Task = {
      id: randomUUID(),
      contextId: idOf(message.contextId, 'contextId') ?? randomUUID(),
      state: 'submitted',
      timestamp: new Date().toISOString(),
      history: [{ messageId: idOf(message.messageId, 'messageId') ?? randomUUID(), role: 'user', parts, metadata: message.metadata }],
      size: 0,
      artifacts: [],
      metadata,
      stop: new AbortController(),
      watchers: new Set(),
      ended: Promise.resolve(),
    };
    this.tasks.set(task.id, task);
    this.count(task, [task.history, metadata]);
    this.evict();
    // The next turn of the event loop: whoever started it is watching by then.
    task.ended = Promise.resolve().then(() => this.run(task, prompt));
    return task;
  }

  private count(task: Task, kept: unknown): void {
    if (!this.tasks.has(task.id)) return; // cancelled, and forgotten since
    const size = (JSON.stringify(kept) ?? '').length;
    task.size += size;
    this.held += size;
  }

  private evict(): void {
    for (const [id, task] of this.tasks) {
      if (this.tasks.size <= MAX_TASKS && this.held <= MAX_HELD) return;
      if (!isOver(task)) continue;
      this.tasks.delete(id);
      this.held -= task.size;
    }
  }

  private find(params: any): Task {
    const id = idOf(params.id, 'id');
    if (!id) throw invalid("'id' required");
    const task = this.tasks.get(id);
    if (!task) throw new RpcError(-32001, `Task not found: ${id}`, 'TASK_NOT_FOUND');
    return task;
  }

  private running(params: any): Task {
    const task = this.find(params);
    if (isOver(task)) throw new RpcError(-32004, `Task ${task.id} has ended: it is ${task.state}`, 'UNSUPPORTED_OPERATION');
    return task;
  }

  private setState(task: Task, state: State, reason?: string): void {
    if (isOver(task)) return;
    Object.assign(task, { state, reason, timestamp: new Date().toISOString() });
    this.tell(task, { type: 'status' });
  }

  private cancel(task: Task): void {
    this.setState(task, 'canceled');
    task.stop.abort();
  }

  /** Cancel every task that has not ended. */
  cancelAll(): void {
    for (const task of this.tasks.values()) if (!isOver(task)) this.cancel(task);
  }

  private tell(task: Task, update: Update): void {
    for (const watcher of task.watchers) watcher(update);
  }

  private async run(task: Task, { text, attachments }: { text: string; attachments: string[] }): Promise<void> {
    if (isOver(task)) return;
    this.setState(task, 'working');
    const answer: Artifact = { artifactId: randomUUID(), name: 'response', parts: [] };
    /** Sends a piece of the answer, unless the task was cancelled. */
    const send = (artifact: Artifact, append: boolean, lastChunk: boolean) => {
      if (!isOver(task)) this.tell(task, { type: 'artifact', artifact, append, lastChunk });
    };
    let sent = '';
    try {
      const events = this.sessions.stream(this.target, text, {
        sessionId: task.contextId,
        signal: task.stop.signal,
        ...(attachments.length > 0 && { attachments }),
      });
      for await (const event of events) {
        if (event.type === 'text' && event.delta) {
          send({ ...answer, parts: [{ text: event.delta }] }, sent !== '', false);
          sent += event.delta;
          answer.parts = [{ text: sent }];
          if (task.artifacts[0] !== answer) task.artifacts.unshift(answer);
        } else if (event.type === 'tool_result') {
          const messages = a2uiMessagesOf(event.output);
          if (!messages) continue;
          const surface: Artifact = { artifactId: randomUUID(), name: 'a2ui', parts: [a2uiPart({ messages })] };
          task.artifacts.push(surface);
          send(surface, false, true);
        } else if (event.type === 'finish') {
          answer.parts = [{ text: event.text }];
          if (task.artifacts[0] !== answer) task.artifacts.unshift(answer);
          // What was sent may hold more than the answer, such as words before a tool call: then it is replaced.
          const complete = sent !== '' && sent === event.text;
          send(complete ? { ...answer, parts: [{ text: '' }] } : answer, complete, true);
          task.history.push({ messageId: randomUUID(), role: 'agent', parts: [{ text: event.text }] });
          this.count(task, event.text);
        }
      }
      this.setState(task, 'completed');
    } catch (error: any) {
      if (isOver(task)) return;
      console.error('A2A task failed:', redactError(error));
      this.setState(task, 'failed', errorText(error, 'The agent failed'));
    } finally {
      task.watchers.clear();
    }
  }

  /** The task as it is, then what happens to it. A client that leaves does not end it. */
  private async *follow(task: Task, version: Version, gone: AbortSignal): AsyncGenerator<object, void> {
    // Watch first: nothing may happen between the picture of the task and its first update.
    const updates = streamRun<object>(gone, (emit, left) => new Promise<void>((resolve) => {
      const watcher = (update: Update) => {
        emit(updateOnWire(task, update, version));
        if (isOver(task)) resolve();
      };
      task.watchers.add(watcher);
      left.addEventListener('abort', () => { task.watchers.delete(watcher); resolve(); }, { once: true });
      emit(version === '1.0' ? { task: taskOnWire(task, version) } : taskOnWire(task, version));
      if (isOver(task)) resolve();
    }));
    yield* updates;
  }

  private list(params: any, version: Version, context: A2ACallContext): object {
    const contextId = idOf(params.contextId, 'contextId');
    if (!contextId && !context.private) {
      throw invalid('contextId required: without a token the server does not tell callers about the tasks of others');
    }
    const { status, statusTimestampAfter, includeArtifacts = false } = params;
    const pageSize = params.pageSize ?? 50;
    if (!Number.isInteger(pageSize) || pageSize < 1 || pageSize > 100) throw invalid('pageSize must be from 1 to 100');
    const start = Number(params.pageToken || 0);
    if (!Number.isInteger(start) || start < 0) throw invalid('unknown pageToken');
    const after = statusTimestampAfter ? Date.parse(statusTimestampAfter) : 0;
    if (Number.isNaN(after)) throw invalid('statusTimestampAfter is not a time');
    const historyLength = lengthOf(params.historyLength);

    const found = [...this.tasks.values()].reverse()
      .filter((task) => (!contextId || task.contextId === contextId)
        && (!status || status === 'TASK_STATE_UNSPECIFIED' || status === stateOnWire(task.state, '1.0') || status === task.state)
        && Date.parse(task.timestamp) >= after)
      .sort((a, b) => b.timestamp.localeCompare(a.timestamp));
    const page = found.slice(start, start + pageSize).map((task) => {
      const { artifacts, ...rest } = taskOnWire(task, version, historyLength) as any;
      return includeArtifacts ? { ...rest, artifacts } : rest;
    });
    const next = start + pageSize;
    return { tasks: page, nextPageToken: next < found.length ? String(next) : '', pageSize, totalSize: found.length };
  }
}

// --- reading what a client sends --------------------------------------------

const noPush = () => new RpcError(-32003, 'Push notifications are not supported', 'PUSH_NOTIFICATION_NOT_SUPPORTED');

function idOf(value: unknown, name: string): string | undefined {
  if (value === undefined || value === null || value === '') return undefined;
  if (typeof value !== 'string' || value.length > MAX_ID_LENGTH) throw invalid(`'${name}' must be a string of at most ${MAX_ID_LENGTH} characters`);
  return value;
}

function lengthOf(value: unknown): number | undefined {
  if (value === undefined || value === null) return undefined;
  if (!Number.isInteger(value) || (value as number) < 0) throw invalid('historyLength must be 0 or more');
  return value as number;
}

/** The parts of a message in either version's form. */
function readParts(parts: unknown): Part[] {
  if (!Array.isArray(parts) || parts.length === 0) throw invalid('the message needs at least one part');
  return parts.map((part): Part => {
    const { text, data, metadata } = part ?? {};
    if (typeof text === 'string') return { text, metadata };
    const file = part?.file ?? part ?? {};
    const about = { filename: file.filename ?? file.name, mediaType: file.mediaType ?? file.mimeType, metadata };
    const url = file.url ?? file.uri ?? file.fileWithUri;
    if (typeof url === 'string') return { url, ...about };
    const raw = file.raw ?? file.bytes;
    if (typeof raw === 'string') return { raw, ...about };
    if (data !== undefined) return { data, metadata, mediaType: part.mediaType };
    throw invalid('a part needs one of text, data, url or raw');
  });
}

// --- what a client gets, in its version's form --------------------------------

const stateOnWire = (state: State, version: Version): string => (version === '1.0' ? `TASK_STATE_${state.toUpperCase()}` : state);

function partOnWire(part: Part, version: Version): object {
  if (version === '1.0') return part;
  const { metadata, text, data, url, raw, filename: name, mediaType: mimeType } = part;
  if (text !== undefined) return { kind: 'text', text, metadata };
  if (data !== undefined) return { kind: 'data', data, metadata };
  return { kind: 'file', file: { uri: url, bytes: raw, name, mimeType }, metadata };
}

function messageOnWire(task: Task, message: Message, version: Version): object {
  return {
    ...(version === '0.3' && { kind: 'message' }),
    messageId: message.messageId,
    contextId: task.contextId,
    taskId: task.id,
    role: version === '1.0' ? `ROLE_${message.role.toUpperCase()}` : message.role,
    parts: message.parts.map((part) => partOnWire(part, version)),
    metadata: message.metadata,
  };
}

const artifactOnWire = (artifact: Artifact, version: Version) =>
  ({ ...artifact, parts: artifact.parts.map((part) => partOnWire(part, version)) });

function statusOnWire(task: Task, version: Version): object {
  const message: Message | undefined = task.reason
    ? { messageId: `${task.id}-status`, role: 'agent', parts: [{ text: task.reason }] }
    : undefined;
  return {
    state: stateOnWire(task.state, version),
    timestamp: task.timestamp,
    ...(message && { message: messageOnWire(task, message, version) }),
  };
}

function taskOnWire(task: Task, version: Version, historyLength?: number): object {
  const history = historyLength === undefined ? task.history : historyLength === 0 ? [] : task.history.slice(-historyLength);
  return {
    ...(version === '0.3' && { kind: 'task' }),
    id: task.id,
    contextId: task.contextId,
    status: statusOnWire(task, version),
    ...(historyLength !== 0 && { history: history.map((message) => messageOnWire(task, message, version)) }),
    ...(task.artifacts.length > 0 && { artifacts: task.artifacts.map((artifact) => artifactOnWire(artifact, version)) }),
    metadata: task.metadata,
  };
}

function updateOnWire(task: Task, update: Update, version: Version): object {
  const ids = { taskId: task.id, contextId: task.contextId };
  if (update.type === 'status') {
    const event = { ...ids, status: statusOnWire(task, version) };
    return version === '1.0' ? { statusUpdate: event } : { kind: 'status-update', ...event, final: isOver(task) };
  }
  const { append, lastChunk } = update;
  const event = { ...ids, artifact: artifactOnWire(update.artifact, version), append, lastChunk };
  return version === '1.0' ? { artifactUpdate: event } : { kind: 'artifact-update', ...event };
}
