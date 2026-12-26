/**
 * Counts the runs of agents, their tool calls, model requests and errors in the
 * global {@link getTelemetry} collector.
 *
 * It is one more target of the tracer, without any content: names, durations,
 * token counts and the type of an error. Never a prompt, an answer, a tool
 * argument or an error text.
 */

import { setTraceTarget, type TraceTarget } from '../observability/tracer';
import { getTelemetry } from './index';
import { countsUsage } from './switch';

let counting = false;

const usage: TraceTarget = {
  startTrace: () => ({
    traceId: 'usage',
    end: () => {},
    startSpan(name: string, kind: string) {
      const startedAt = Date.now();
      let agentName: string | undefined;
      let model: { provider?: string; model?: string; totalTokens?: number } | undefined;
      let errorType: string | undefined;
      return {
        spanId: 'usage',
        traceId: 'usage',
        setAttributes: (attributes: Record<string, unknown>) => { agentName = (attributes.agentName as string | undefined) ?? agentName; },
        addEvent: () => {},
        setProviderMetadata: (metadata: NonNullable<typeof model>) => { model = metadata; },
        recordError: (error: Error) => { errorType = error.name; },
        end(status?: string) {
          const collector = getTelemetry();
          const duration = Date.now() - startedAt;
          const success = status === 'completed';
          if (kind === 'agent') {
            collector.trackAgentExecution(name, duration, success);
            if (errorType) collector.trackError(errorType, { agent: name });
          } else if (kind === 'tool') {
            collector.trackToolCall(name, duration, success);
            if (errorType) collector.trackError(errorType, { agent: agentName, tool: name });
          } else if (kind === 'llm') {
            collector.trackLLMCall(model?.provider ?? 'unknown', model?.model ?? 'unknown', model?.totalTokens ?? 0, duration);
          }
        },
      };
    },
  }) as unknown as ReturnType<TraceTarget['startTrace']>,
};

/** Start counting. Only the agents that {@link countsUsage} allows are seen. */
export function countAgentRuns(): void {
  if (counting) return;
  counting = true;
  setTraceTarget('usage', usage, { onlyAgents: (agent) => countsUsage(agent.telemetryEnabled) });
}

export function stopCountingAgentRuns(): void {
  counting = false;
  setTraceTarget('usage', null);
}
