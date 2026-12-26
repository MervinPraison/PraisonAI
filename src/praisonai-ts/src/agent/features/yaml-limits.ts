/**
 * The limits of an agent in a YAML workflow: `max_iter`, `max_execution_time` and an
 * `execution:` mapping (Python parity: `workflows/yaml_parser.py`; the flat keys win).
 */
import type { SimpleAgentConfig } from '../simple';

/** Python `ExecutionConfig` name -> `Agent` option. */
const OPTIONS = {
  max_iter: 'maxIterations',
  max_execution_time: 'maxExecutionTime',
  max_budget: 'maxBudget',
  on_budget_exceeded: 'onBudgetExceeded',
} as const;

export function yamlLimits(agent: Record<string, any>): Partial<SimpleAgentConfig> {
  const execution = agent.execution && typeof agent.execution === 'object' ? agent.execution : {};
  const given = {
    ...execution,
    ...(agent.max_iter != null && { max_iter: agent.max_iter }),
    ...(agent.max_execution_time != null && { max_execution_time: agent.max_execution_time }),
  };
  return Object.fromEntries(Object.entries(OPTIONS)
    .filter(([key]) => given[key] != null)
    .map(([key, option]) => [option, key === 'on_budget_exceeded' ? given[key] : Number(given[key])]));
}

/** The names in `execution:` that have no effect. */
export function unusedLimits(agent: Record<string, any>): string[] {
  return agent.execution && typeof agent.execution === 'object' ? Object.keys(agent.execution).filter((key) => !(key in OPTIONS)) : [];
}
