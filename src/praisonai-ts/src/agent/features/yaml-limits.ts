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
  output_continuation: 'outputContinuation',
} as const;

/** `yes`, `no`, `on` and `off` where a setting is on or off, as Python reads them. Anything else stays as it is. */
export const onOff = (value: any): any =>
  (typeof value !== 'string' ? value : /^(yes|on)$/i.test(value) ? true : /^(no|off)$/i.test(value) ? false : value);

export function yamlLimits(agent: Record<string, any>): Partial<SimpleAgentConfig> {
  const execution = agent.execution && typeof agent.execution === 'object' ? agent.execution : {};
  const given = {
    ...execution,
    ...(agent.max_iter != null && { max_iter: agent.max_iter }),
    ...(agent.max_execution_time != null && { max_execution_time: agent.max_execution_time }),
  };
  return Object.fromEntries(Object.entries(OPTIONS)
    .filter(([key]) => given[key] != null)
    .map(([key, option]) => {
      const value = given[key];
      if (key === 'on_budget_exceeded') return [option, value];
      const said = key === 'output_continuation' ? onOff(value) : undefined;
      return [option, typeof said === 'boolean' ? said : Number(value)];
    }));
}

/** The names in `execution:` that have no effect. */
export function unusedLimits(agent: Record<string, any>): string[] {
  return agent.execution && typeof agent.execution === 'object' ? Object.keys(agent.execution).filter((key) => !(key in OPTIONS)) : [];
}
