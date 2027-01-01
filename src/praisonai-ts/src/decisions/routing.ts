import type { QuestionSpec, SystemOneResult } from './system-one';
import { getChoice, systemOne } from './system-one';
import { startWithoutHistory } from '../agent/run-scope';

const hasOwn = (o: object, k: string): boolean => Object.prototype.hasOwnProperty.call(o, k);

export interface AgentLike {
  start(prompt: string): Promise<unknown> | unknown;
}

export type RouteTarget = AgentLike | string | ((decision: SystemOneResult) => unknown);

export interface DecisionRoutePlan {
  routeQuestion?: string;
  decisionModel?: string;
  apiBase?: string;
  apiKey?: string;
  stateKey?: string;
  questions: Record<string, QuestionSpec>;
  routes: Record<string, RouteTarget>;
  fallbackRoute?: string;
  minConfidence?: number;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

export interface TriageDecisionOptions extends Pick<
  DecisionRoutePlan,
  'questions' | 'decisionModel' | 'apiBase' | 'apiKey' | 'stateKey' | 'timeoutMs' | 'fetchImpl'
> {
  extraState?: Record<string, unknown>;
}

export function defaultTicketTriageQuestions(): Record<string, QuestionSpec> {
  return {
    team: {
      type: 'choice',
      instructions: 'Which team should handle this ticket?',
      criteria: {
        billing: 'Payments and refunds',
        technical: 'Bugs and integrations',
        other: 'None of the above',
      },
    },
    refund: { type: 'noul', instructions: 'Does the customer explicitly ask for a refund?' },
    urgency: {
      type: 'score',
      instructions: 'How urgent is this ticket?',
      criteria: ['Routine', 'Soon', 'Urgent'],
    },
  };
}

/** Ask the decision model the questions of `plan`, without starting an agent. Python: `triage_decision`. */
export function triageDecision(
  message: string,
  plan: DecisionRoutePlan | TriageDecisionOptions,
  extraState?: Record<string, unknown>,
): Promise<SystemOneResult> {
  const { stateKey = 'message', questions, decisionModel: model, apiBase, apiKey, timeoutMs, fetchImpl } = plan;
  return systemOne(
    { ...('extraState' in plan ? plan.extraState : undefined), ...extraState, [stateKey]: message },
    questions,
    { model, apiBase, apiKey, timeoutMs, fetchImpl },
  );
}

export async function triagedStart(
  prompt: string,
  plan: DecisionRoutePlan,
  createAgent?: (model: string) => AgentLike,
  extraState?: Record<string, unknown>,
): Promise<{ decision: SystemOneResult; route: string; confidence?: number; response: unknown }> {
  const { routeQuestion: rq = 'team', fallbackRoute, minConfidence, routes } = plan;
  const decision = await triageDecision(prompt, plan, extraState);
  let route = getChoice(decision, rq);
  const conf = decision.answers[rq]?.confidence;
  if ((minConfidence != null && (conf == null || conf < minConfidence)) || !route || !hasOwn(routes, route)) {
    route = fallbackRoute ?? route;
  }
  if (!route || !hasOwn(routes, route)) throw new Error(`No route for ${rq}=${String(route)}`);
  const target = routes[route];
  const response = typeof target === 'string'
    ? (createAgent ? await startWithoutHistory(createAgent(target), prompt) : (() => { throw new Error('createAgent required when route target is a model string'); })())
    : typeof target === 'function' ? await target(decision) : await startWithoutHistory(target, prompt);
  return { decision, route, confidence: conf, response };
}

/** A plan that is kept, to triage many requests. Python: `DecisionTriageRouter`. */
export class DecisionTriageRouter {
  constructor(
    public readonly plan: DecisionRoutePlan,
    private readonly createAgent?: (model: string) => AgentLike,
  ) {
    const qs = plan?.questions, keys = qs ? Object.keys(qs) : [];
    if (!keys.length) throw new Error('DecisionRoutePlan requires a non-empty questions mapping');
    const rq = plan.routeQuestion ?? 'team';
    if (!hasOwn(qs, rq)) throw new Error(`routeQuestion '${rq}' missing from questions keys [${keys.join(', ')}]`);
    if (qs[rq]?.type !== 'choice') throw new Error(`routeQuestion '${rq}' must be a choice question, got type '${String(qs[rq]?.type)}'`);
  }

  decide(message: string, extraState?: Record<string, unknown>): Promise<SystemOneResult> {
    return triageDecision(message, this.plan, extraState);
  }

  start(prompt: string, extraState?: Record<string, unknown>) {
    return triagedStart(prompt, this.plan, this.createAgent, extraState);
  }
}
