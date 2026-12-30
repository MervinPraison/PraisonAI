/**
 * What happens to an answer after the last model call of a run: it is improved,
 * checked, and kept. An optional part is loaded by the first answer that needs it.
 */
import type { ContextManager } from '../../context/manager';
import type { Guardrail } from '../../guardrails';
import { cancelledOr } from '../../llm/answer-outcome';
import type { RulesManager } from '../../memory/rules-manager';
import { jsonSchemaOf } from '../../schema/to-json-schema';
import { Logger } from '../../utils/logger';
import { completeHooks, hasAnyHook, type HookedAgent } from '../features/agent-hooks';
import type { AgentMemory } from '../features/agent-memory';
import { withTaskContext } from '../features/chat-options';
import type { Learning } from '../features/learning';
import type { ReflectionMessage, RunReflectionLoopOptions } from '../features/reflection';
import type { ReflectionConfig } from '../features/reflection-option';
import type { RawSkillToolCall } from '../features/self-improve';
import type { SelfImproveConfig, SkillProposal } from '../features/self-improve-option';
import { applyResponseTemplate, type TemplateConfig } from '../features/templates';
import { keepTurn } from '../features/turn-end';
import type { PreparedTurn } from './prepare';
import type { TypedOutput } from './typed-output';

/** What a finished turn takes from its agent. */
export interface FinishHost {
  agent: HookedAgent;
  templates?: TemplateConfig;
  rules?: RulesManager;
  guardrails: readonly Guardrail[];
  context?: ContextManager;
  memory?: AgentMemory;
  learning?: Learning;
  selfImprove?: SelfImproveConfig;
  /** Asks a model something beside the run; the agent's own unless `model` is given. */
  ask(prompt: string, model?: string, signal?: AbortSignal): Promise<string>;
  /** Asks the agent's model with this tool and no other. */
  askWithTool(prompt: string, tool: object, signal?: AbortSignal): Promise<RawSkillToolCall[]>;
  /** Hears what a skill review proposed. */
  proposed(proposals: SkillProposal[]): void;
}

// Loaded with the first answer that needs them, and kept: `import()` of a loaded module still costs a few microseconds.
let checks: typeof import('../features/output-checks') | undefined;
let remembering: typeof import('../features/agent-memory') | undefined;
let learning: typeof import('../features/learning') | undefined;

/**
 * Python parity: the reflection loop in `agent/chat_mixin.py`. The model criticises
 * its own answer and says whether it is satisfactory. One that is not is written
 * again, up to `maxIterations` rounds; a "yes" counts after `minIterations`.
 * The rounds are left in `turn.reflections`.
 */
export async function reflectOn(
  config: ReflectionConfig,
  agentName: string,
  turn: PreparedTurn,
  response: string,
  signal: AbortSignal | undefined,
  complete: RunReflectionLoopOptions['complete'],
): Promise<string> {
  const { runReflectionLoop } = await import('../features/reflection');
  const result = await runReflectionLoop({
    response,
    messages: [
      // What the turn was asked with: the part of the conversation that fits, and the prompt.
      ...turn.transcript.sent.slice(0, turn.transcript.promptAt + 1) as ReflectionMessage[],
      { role: 'assistant', content: response },
    ],
    config,
    complete,
    // As plain JSON Schema: the provider only asks for it, and the agent checks and reads the answer.
    answerSchema: jsonSchemaOf(turn.outputSchema),
    signal,
    onReflection: (round) => { void Logger.debug(`Agent ${agentName} self reflection`, round); },
  });
  turn.reflections = result.rounds;
  turn.rewritten = result.rewritten;
  return result.response;
}

/** The answer as rules, guardrails and hooks leave it. From then on the turn counts, and the agent learns from it. */
export async function finishTurn(
  host: FinishHost,
  prompt: string,
  response: string,
  { task, toolsUsed, toolCalls = 0 }: Pick<PreparedTurn, 'task' | 'toolsUsed'> & { toolCalls?: number },
  signal: AbortSignal | undefined,
  typed?: TypedOutput,
): Promise<string> {
  const { agent, rules, guardrails, context } = host;
  // A template that does carry {response} is a wrapper around the answer.
  let final = applyResponseTemplate(host.templates, response);
  if (rules || guardrails.length > 0) {
    const sessionId = agent.getSessionId();
    checks ??= await import('../features/output-checks');
    if (rules) final = checks.applyRules(rules, final, agent.name, sessionId);
    if (guardrails.length > 0) final = await checks.applyGuardrails(guardrails, final, { role: 'output', agentName: agent.name, sessionId, signal });
  }
  if (signal?.aborted) throw cancelledOr(undefined, signal, response);
  if (hasAnyHook(agent.getHooks(), 'agent_complete')) final = await completeHooks(agent, prompt, final, withTaskContext({}, task));
  // A guardrail or a hook may have changed it to something that the schema of the call refuses.
  if (typed) await typed.read(final);
  // From here on the turn is kept (context, memory, history, session): the
  // last point where a cancelled one can still leave nothing behind.
  if (signal?.aborted) throw cancelledOr(undefined, signal, response);
  const beside = keepTurn(signal);
  if (context) {
    context.addUser(prompt);
    context.addAssistant(final);
  }
  if (host.memory) {
    remembering ??= await import('../features/agent-memory');
    await remembering.rememberTurn(host.memory, agent.name, agent.getSessionId(), prompt, final);
  }
  if (host.learning) {
    host.learning.toolCalls += toolCalls;
    learning ??= await import('../features/learning');
    await learning.captureLearnings(host.learning, agent.name, prompt, final, host.ask, beside);
  }
  if (host.selfImprove) {
    const { reviewRun } = await import('../features/self-improve');
    await reviewRun(agent, host.selfImprove, { prompt, response: final, toolsUsed: [...toolsUsed] }, host.askWithTool, host.proposed, beside);
  }
  return final;
}
