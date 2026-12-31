/** The span of a workflow step; one check while tracing is off. */

import { activeTracer } from '../trace/active';
import { Loop } from './loop';
import { agentOfStep } from './loop-scope';
import { If, Include, Parallel, Route, type FlowStep } from './patterns';
import { Repeat } from './repeat';

const PATTERNS = [[Route, 'route'], [Parallel, 'parallel'], [If, 'if'], [Include, 'include'], [Loop, 'loop'], [Repeat, 'repeat']] as const;

/** Run `run` in a span named after `step`: its pattern, its agent, or its own name. */
export function tracedStep<T extends { output?: unknown; error?: unknown }>(step: FlowStep, index: number, run: () => Promise<T>): Promise<T> {
  const tracer = activeTracer();
  if (!tracer) return run();
  const pattern = PATTERNS.find(([type]) => (step as unknown) instanceof type)?.[1];
  // The name of a step made by `AgentFlow.agent()` quotes its prompt, so it takes the agent's.
  const agent = pattern ? undefined : (agentOfStep(step) as { name?: string } | undefined);
  const name = pattern ?? (agent ? agent.name || `agent_${index + 1}` : (step as { name?: string })?.name || `step_${index + 1}`);
  return tracer.span('step', name, {
    attributes: { ...(pattern ? { pattern } : {}), ...(agent?.name ? { agentName: agent.name } : {}) },
    outcome: ({ output, error }) => ({ output, failed: error !== undefined }),
  }, run);
}
