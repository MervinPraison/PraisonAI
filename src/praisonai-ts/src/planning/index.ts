/**
 * Planning System - Plans, Steps, and TodoLists
 * 
 * Python parity with praisonaiagents/planning module
 */

import type { SimpleAgentConfig } from '../agent/simple';
import { connectionOf } from '../llm/openaiClientOptions';
import type { LLMProvider } from '../llm/providers/types';

// ============================================================================
// READ_ONLY_TOOLS & RESTRICTED_TOOLS (Python parity)
// ============================================================================

/**
 * Read-only tools that are allowed in plan mode.
 * These tools only read data and don't modify anything.
 * 
 * Python parity: praisonaiagents/planning/__init__.py:38-52
 */
export const READ_ONLY_TOOLS: readonly string[] =
  'read_file list_directory search_codebase search_files grep_search find_files web_search get_file_content list_files read_document search_web fetch_url get_context'.split(' ');

/**
 * Restricted tools that are blocked in plan mode.
 * These tools can modify files, execute commands, or have side effects.
 * 
 * Python parity: praisonaiagents/planning/__init__.py:55-73
 */
export const RESTRICTED_TOOLS: readonly string[] =
  'write_file create_file delete_file execute_command run_command shell_command modify_file edit_file remove_file move_file copy_file mkdir rmdir git_commit git_push npm_install pip_install'.split(' ');

/**
 * Research tools that are safe for planning research.
 * 
 * Python parity: praisonaiagents/planning/__init__.py:76-90
 */
export const RESEARCH_TOOLS: readonly string[] =
  'web_search search_web duckduckgo_search tavily_search brave_search google_search read_url fetch_url read_file list_directory search_codebase grep_search find_files'.split(' ');

// ============================================================================
// ApprovalCallback (Python parity)
// ============================================================================

/**
 * Configuration for ApprovalCallback.
 * 
 * Python parity: praisonaiagents/planning/approval.py:27-58
 */
export interface ApprovalCallbackConfig {
  /** Whether to automatically approve all plans */
  autoApprove?: boolean;
  /** Custom approval function (sync or async) */
  approveFn?: (plan: Plan) => boolean | Promise<boolean>;
  /** Callback when plan is rejected */
  onReject?: (plan: Plan) => void;
}

/**
 * Callback for plan approval flow.
 * 
 * Handles the approval process for plans before execution.
 * Can be configured for auto-approval or custom approval logic.
 * 
 * Python parity: praisonaiagents/planning/approval.py:27-131
 * 
 * @example
 * ```typescript
 * // Auto-approve all plans
 * const callback = new ApprovalCallback({ autoApprove: true });
 * 
 * // Custom approval function
 * const callback = new ApprovalCallback({
 *   approveFn: (plan) => plan.steps.length <= 5
 * });
 * ```
 */
export class ApprovalCallback {
  private autoApprove: boolean;
  private approveFn?: (plan: Plan) => boolean | Promise<boolean>;
  private onReject?: (plan: Plan) => void;

  constructor(config: ApprovalCallbackConfig = {}) {
    this.autoApprove = config.autoApprove ?? false;
    this.approveFn = config.approveFn;
    this.onReject = config.onReject;
  }

  private finalize(plan: Plan, ok: boolean): boolean { if (!ok) this.onReject?.(plan); return ok; }

  /**
   * Synchronously check if plan is approved.
   */
  call(plan: Plan): boolean {
    if (this.autoApprove) return true;
    if (!this.approveFn) return false;
    const r = this.approveFn(plan);
    if (r instanceof Promise) { console.warn('ApprovalCallback: approveFn is async, use asyncCall instead'); return false; }
    return this.finalize(plan, r);
  }

  /**
   * Asynchronously check if plan is approved.
   */
  async asyncCall(plan: Plan): Promise<boolean> {
    return this.autoApprove ? true : this.approveFn ? this.finalize(plan, await this.approveFn(plan)) : false;
  }

  /**
   * Always approve plans.
   */
  static alwaysApprove(_plan: Plan): boolean { return true; }

  /**
   * Always reject plans.
   */
  static alwaysReject(_plan: Plan): boolean { return false; }

  /**
   * Approve plans with few steps automatically.
   */
  static approveIfSmall(maxSteps: number = 5): (plan: Plan) => boolean { return (plan: Plan) => plan.steps.length <= maxSteps; }

  /**
   * Approve plans that don't use dangerous tools.
   */
  static approveIfNoDangerousTools(plan: Plan): boolean {
    return !plan.steps.some((s) => ((s.metadata?.tools as string[] | undefined) ?? []).some((t) => RESTRICTED_TOOLS.includes(t)));
  }
}

/**
 * Create an ApprovalCallback.
 */
export function createApprovalCallback(config?: ApprovalCallbackConfig): ApprovalCallback {
  return new ApprovalCallback(config);
}

// ============================================================================
// Core Types
// ============================================================================

export type PlanStatus = 'pending' | 'in_progress' | 'completed' | 'failed' | 'cancelled';
export type TodoStatus = 'pending' | 'in_progress' | 'completed';

export interface PlanConfig {
  name: string;
  description?: string;
  metadata?: Record<string, any>;
}

export interface PlanStepConfig {
  description: string;
  status?: PlanStatus;
  order?: number;
  dependencies?: string[];
  metadata?: Record<string, any>;
}

export interface TodoItemConfig {
  content: string;
  priority?: 'low' | 'medium' | 'high';
  status?: TodoStatus;
  dueDate?: Date;
  metadata?: Record<string, any>;
}

const now = Date.now;
const genId = (prefix: string) => `${prefix}_${now()}_${Math.random().toString(36).substr(2, 9)}`;
const byId = <T extends { id: string }>(a: T[], id: string) => a.find((x) => x.id === id);
const byStatus = <T extends { status: string }>(a: T[], s: string) => a.filter((x) => x.status === s);
const calcProgress = (items: ReadonlyArray<{ status: string }>) => {
  const completed = byStatus(items as Array<{ status: string }>, 'completed').length, total = items.length;
  return { completed, total, percentage: total > 0 ? Math.round((completed / total) * 100) : 0 };
};
const removeById = <T extends { id: string }>(arr: T[], id: string): boolean => {
  const i = arr.findIndex((x) => x.id === id);
  return i >= 0 ? (arr.splice(i, 1), true) : false;
};

/**
 * PlanStep - A single step in a plan
 */
export class PlanStep {
  readonly id: string;
  description: string;
  status: PlanStatus;
  order: number;
  dependencies: string[];
  metadata: Record<string, any>;
  startedAt?: number;
  completedAt?: number;

  constructor(c: PlanStepConfig) {
    this.id = genId('step'); this.description = c.description; this.status = c.status ?? 'pending';
    this.order = c.order ?? 0; this.dependencies = c.dependencies ?? []; this.metadata = c.metadata ?? {};
  }

  start(): this { this.status = 'in_progress'; this.startedAt = now(); return this; }
  complete(): this { this.status = 'completed'; this.completedAt = now(); return this; }
  fail(): this { this.status = 'failed'; this.completedAt = now(); return this; }
  cancel(): this { this.status = 'cancelled'; return this; }
}

/**
 * Plan - A collection of steps to accomplish a goal
 */
export class Plan {
  readonly id: string;
  name: string;
  description?: string;
  steps: PlanStep[] = [];
  status: PlanStatus = 'pending';
  metadata: Record<string, any>;
  createdAt: number;
  updatedAt: number;

  constructor(c: PlanConfig) {
    this.id = genId('plan'); this.name = c.name; this.description = c.description;
    this.metadata = c.metadata ?? {}; this.createdAt = this.updatedAt = now();
  }

  addStep(step: PlanStep): this { step.order = this.steps.length; this.steps.push(step); this.updatedAt = now(); return this; }
  removeStep(stepId: string): boolean { const ok = removeById(this.steps, stepId); if (ok) this.updatedAt = now(); return ok; }
  getStep(stepId: string): PlanStep | undefined { return byId(this.steps, stepId); }
  getNextStep(): PlanStep | undefined { return this.steps.find((s) => s.status === 'pending'); }
  getProgress(): { completed: number; total: number; percentage: number } { return calcProgress(this.steps); }
  start(): this { this.status = 'in_progress'; this.updatedAt = now(); return this; }
  complete(): this { this.status = 'completed'; this.updatedAt = now(); return this; }
}

/**
 * TodoItem - A single todo item
 */
export class TodoItem {
  readonly id: string;
  content: string;
  priority: 'low' | 'medium' | 'high';
  status: TodoStatus;
  dueDate?: Date;
  metadata: Record<string, any>;
  createdAt: number;
  completedAt?: number;

  constructor(c: TodoItemConfig) {
    this.id = genId('todo'); this.content = c.content; this.priority = c.priority ?? 'medium';
    this.status = c.status ?? 'pending'; this.dueDate = c.dueDate; this.metadata = c.metadata ?? {}; this.createdAt = now();
  }

  start(): this { this.status = 'in_progress'; return this; }
  complete(): this { this.status = 'completed'; this.completedAt = now(); return this; }
  reset(): this { this.status = 'pending'; this.completedAt = undefined; return this; }
}

/**
 * TodoList - A collection of todo items
 */
export class TodoList {
  readonly id: string;
  name: string;
  items: TodoItem[] = [];
  createdAt: number;

  constructor(name: string = 'Todo List') { this.id = genId('todolist'); this.name = name; this.createdAt = now(); }
  add(item: TodoItem): this { this.items.push(item); return this; }
  remove(itemId: string): boolean { return removeById(this.items, itemId); }
  get(itemId: string): TodoItem | undefined { return byId(this.items, itemId); }
  getPending(): TodoItem[] { return byStatus(this.items, 'pending'); }
  getCompleted(): TodoItem[] { return byStatus(this.items, 'completed'); }
  getByPriority(priority: 'low' | 'medium' | 'high'): TodoItem[] { return this.items.filter((i) => i.priority === priority); }
  getProgress(): { completed: number; total: number; percentage: number } { return calcProgress(this.items); }
  clear(): this { this.items = []; return this; }
}

/**
 * PlanStorage - Persist plans (in-memory implementation)
 */
export class PlanStorage {
  private plans = new Map<string, Plan>();
  private todoLists = new Map<string, TodoList>();
  savePlan(plan: Plan): void { this.plans.set(plan.id, plan); }
  getPlan(planId: string): Plan | undefined { return this.plans.get(planId); }
  deletePlan(planId: string): boolean { return this.plans.delete(planId); }
  listPlans(): Plan[] { return [...this.plans.values()]; }
  saveTodoList(list: TodoList): void { this.todoLists.set(list.id, list); }
  getTodoList(listId: string): TodoList | undefined { return this.todoLists.get(listId); }
  deleteTodoList(listId: string): boolean { return this.todoLists.delete(listId); }
  listTodoLists(): TodoList[] { return [...this.todoLists.values()]; }
}

/**
 * Create a Plan
 */
export const createPlan = (config: PlanConfig): Plan => new Plan(config);

/**
 * Create a TodoList
 */
export const createTodoList = (name?: string): TodoList => new TodoList(name);

/**
 * Create a PlanStorage
 */
export const createPlanStorage = (): PlanStorage => new PlanStorage();

/**
 * PlanningAgent - Agent with built-in planning capabilities
 * 
 * @example Simple usage (4 lines)
 * ```typescript
 * import { PlanningAgent } from 'praisonai';
 * 
 * const agent = new PlanningAgent({ instructions: 'You break down tasks into steps' });
 * const result = await agent.planAndExecute('Build a web scraper');
 * console.log(result.plan);  // The plan that was created
 * console.log(result.results);  // Results from each step
 * ```
 */
export interface PlanningAgentConfig {
  instructions?: string;
  name?: string;
  /** Model name, or a model object (such as ScriptedModel) to plan with. */
  llm?: string | LLMProvider;
  /** Tools the planning agent may use while researching or drafting a plan. */
  tools?: SimpleAgentConfig['tools'];
  verbose?: boolean;
  maxSteps?: number;
  /** Credentials of the planning model, as on `Agent`. `new Agent({ planning })` passes its own. */
  apiKey?: string;
  baseURL?: string;
  fetch?: typeof fetch;
}

export interface PlanResult {
  plan: Plan;
  results: string[];
  success: boolean;
}

let AgentClass: any = null;
async function makeAgent(opts: Record<string, unknown>) {
  AgentClass ??= (await import('../agent/simple')).Agent;
  return new AgentClass(opts);
}

export class PlanningAgent {
  private config: PlanningAgentConfig;
  private agent: any = null;
  private currentPlan: Plan | null = null;
  private _sharedBudget: any = undefined;

  constructor(config: PlanningAgentConfig = {}) {
    const { instructions, name, llm, tools, verbose = true, maxSteps = 10, fetch } = config;
    this.config = {
      instructions: instructions || 'You are a planning agent that breaks down complex tasks into steps.',
      name: name || 'PlanningAgent',
      llm, tools, verbose, maxSteps, ...connectionOf(config), fetch,
    };
  }

  private async getAgent() {
    if (!this.agent) {
      const { name, instructions, llm, tools, apiKey, baseURL, fetch, verbose } = this.config;
      this.agent = await makeAgent({ name, instructions, llm, tools, apiKey, baseURL, fetch, rules: false, verbose, stream: false });
      if (this._sharedBudget) { this.agent._budget = this._sharedBudget; this.agent.configureModel?.(this.agent.llm); }
    }
    return this.agent;
  }

  /**
   * Create a plan for a task. An Agent with `planning` gives `ask`, and answers by its own model connection.
   */
  async createPlan(
    task: string, signal?: AbortSignal, ask?: (messages: Array<{ role: string; content: string }>) => Promise<string>,
    callOptions?: { temperature?: number; seed?: number },
  ): Promise<Plan> {
    const planPrompt = `Create a step-by-step plan for: ${task}\n\nReturn ONLY a numbered list of steps, one per line. Example:\n1. First step\n2. Second step\n3. Third step`;
    const safeCall: { temperature?: number; seed?: number } = {};
    if (callOptions?.temperature !== undefined) safeCall.temperature = callOptions.temperature;
    if (callOptions?.seed !== undefined) safeCall.seed = callOptions.seed;
    const response: string = ask
      ? await ask([{ role: 'system', content: this.config.instructions! }, { role: 'user', content: planPrompt }])
      : await (await this.getAgent()).chat(planPrompt, undefined, signal, Object.keys(safeCall).length ? safeCall : undefined);
    const plan = new Plan({ name: task });
    for (const line of response.split('\n')) {
      const m = line.trim().match(/^\d+[.)]\s*(.+)/);
      if (m) plan.addStep(new PlanStep({ description: m[1].trim() }));
    }
    return (this.currentPlan = plan);
  }

  /**
   * Execute a single step
   */
  async executeStep(step: PlanStep): Promise<string> {
    const agent = await this.getAgent();
    step.start();
    try { const res = await agent.chat(`Execute this step: ${step.description}`); step.complete(); return res; }
    catch (e) { step.fail(); throw e; }
  }

  /**
   * Plan and execute a task in one call
   */
  async planAndExecute(task: string): Promise<PlanResult> {
    const plan = await this.createPlan(task), results: string[] = [];
    let success = true;
    plan.start();
    for (const step of plan.steps.slice(0, this.config.maxSteps)) {
      try {
        if (this.config.verbose) console.log(`[${plan.getProgress().percentage}%] Executing: ${step.description}`);
        results.push(await this.executeStep(step));
      } catch (e) { success = false; results.push(`Error: ${e}`); break; }
    }
    if (success) plan.complete();
    return { plan, results, success };
  }

  /**
   * Get the current plan
   */
  getPlan(): Plan | null { return this.currentPlan; }

  /**
   * Simple chat (without planning)
   */
  async chat(message: string): Promise<string> { return (await this.getAgent()).chat(message); }
}

/**
 * Create a planning agent
 */
export const createPlanningAgent = (config?: PlanningAgentConfig): PlanningAgent => new PlanningAgent(config);

/**
 * TaskAgent - Agent with built-in todo list management
 * 
 * @example Simple usage (4 lines)
 * ```typescript
 * import { TaskAgent } from 'praisonai';
 * 
 * const agent = new TaskAgent();
 * await agent.addTask('Fix critical bug', 'high');
 * await agent.addTask('Write docs', 'medium');
 * console.log(agent.getPendingTasks());
 * ```
 */
export class TaskAgent {
  private todos = new TodoList('Agent Tasks');
  private agent: any = null;
  private config: { name?: string; llm?: string; verbose?: boolean };

  constructor(config?: { name?: string; llm?: string; verbose?: boolean }) { this.config = config || {}; }

  private async getAgent() {
    const c = this.config;
    return (this.agent ??= await makeAgent({ name: c.name || 'TaskAgent', instructions: 'You are a task management assistant.', llm: c.llm, verbose: c.verbose ?? false }));
  }

  /**
   * Add a task
   */
  addTask(content: string, priority: 'low' | 'medium' | 'high' = 'medium'): TodoItem {
    const item = new TodoItem({ content, priority });
    this.todos.add(item);
    return item;
  }

  /**
   * Complete a task by content (partial match)
   */
  completeTask(contentMatch: string): boolean {
    const item = this.todos.items.find((t) => t.content.toLowerCase().includes(contentMatch.toLowerCase()) && t.status !== 'completed');
    return item ? (item.complete(), true) : false;
  }

  /**
   * Get pending tasks
   */
  getPendingTasks(): TodoItem[] { return this.todos.getPending(); }

  /**
   * Get all tasks
   */
  getAllTasks(): TodoItem[] { return [...this.todos.items]; }

  /**
   * Get progress
   */
  getProgress(): { completed: number; total: number; percentage: number } { return this.todos.getProgress(); }

  /**
   * Clear all tasks
   */
  clearTasks(): void { this.todos.clear(); }

  /**
   * Chat with AI about tasks
   */
  async chat(message: string): Promise<string> {
    const ctx = `Current tasks:\n${this.todos.items.map((t) => `- [${t.status}] ${t.content} (${t.priority})`).join('\n') || 'No tasks'}`;
    return (await this.getAgent()).chat(`${ctx}\n\nUser: ${message}`);
  }
}

/**
 * Create a task agent
 */
export const createTaskAgent = (config?: { name?: string; llm?: string; verbose?: boolean }): TaskAgent => new TaskAgent(config);
