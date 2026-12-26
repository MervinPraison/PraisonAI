/**
 * What an agent prints (Python parity: `Agent(output=...)`, `OutputConfig`).
 *
 * Without `output` or `verbose` the answer is printed on a terminal only, so a
 * server, a pipe or a log file stays quiet. Warnings go to stderr either way.
 */
import { OUTPUT_PRESETS, type OutputConfig } from '../../config';
import { getEnv } from '../../llm/openaiClientOptions';
import { isSchemaObject, looksLikeJsonSchema } from '../../schema/to-json-schema';
import type { RunLogs } from '../../utils/logger';
import type { Meter } from '../loop/record';

const MODES = Object.keys(OUTPUT_PRESETS);

const FIELDS = new Set<string>([
  'verbose', 'markdown', 'stream', 'metrics', 'reasoningSteps', 'actionsTrace', 'statusTrace', 'simpleOutput',
  'jsonOutput', 'showParameters', 'editorOutput', 'outputFile', 'template', 'toolOutputLimit',
] satisfies Array<keyof OutputConfig>);

const FILE = /[\\/]|\.(?:txt|md|json|ya?ml|html|csv|log|xml|rst)$/i;

/** What one turn prints. */
export interface AgentOutput {
  /** What the SDK's own log lines do meanwhile. */
  logs: RunLogs;
  /** The answer is written to stdout as it arrives. */
  print: boolean;
  /** Set when tool calls, times or tokens are shown as well. */
  report?: OutputConfig;
  /** Every finished answer is saved here. */
  file?: string;
}

/** The settings of an `output` option; `undefined` when there is none. */
function readOutput(output: unknown): OutputConfig | undefined {
  if (output === undefined || output === null) return undefined;
  if (typeof output === 'boolean') return OUTPUT_PRESETS[output ? 'verbose' : 'silent'];
  if (typeof output === 'string') {
    const name = output.trim().toLowerCase();
    if (MODES.includes(name)) return OUTPUT_PRESETS[name];
    if (FILE.test(output)) return { outputFile: output };
    throw new Error(`Unknown output ${JSON.stringify(output)}. Use ${MODES.join(', ')}, a file name such as "report.md", or a settings object`);
  }
  if (isSchemaObject(output) || looksLikeJsonSchema(output)) {
    throw new Error('output of an Agent says what it prints. Give a schema to the call, agent.start(prompt, { output: schema }), or use outputSchema to get every answer as JSON text');
  }
  if (typeof output !== 'object' || Array.isArray(output)) throw new Error('output must be a preset name, a file name or a settings object');
  const unknown = Object.keys(output).filter((key) => !FIELDS.has(key));
  if (unknown.length > 0) throw new Error(`Unknown output field(s): ${unknown.join(', ')}. Valid fields: ${[...FIELDS].join(', ')}`);
  return output;
}

/** Whether stdout is a terminal: where an agent or team prints unless told otherwise. */
export function onTerminal(): boolean {
  return typeof process !== 'undefined' && process.stdout?.isTTY === true;
}

/** `output` decides, then `verbose`, then PRAISONAI_OUTPUT, then PRAISON_VERBOSE. */
export function resolveOutput(output: unknown, verbose?: boolean): AgentOutput {
  let config = readOutput(output);
  if (!config && verbose === undefined) config = OUTPUT_PRESETS[(getEnv('PRAISONAI_OUTPUT') ?? '').toLowerCase()];
  if (!config) {
    const set = getEnv('PRAISON_VERBOSE');
    const asked = verbose ?? (set ? set !== 'false' : undefined);
    const print = asked ?? onTerminal();
    return { print, logs: print ? 'all' : asked === undefined ? 'warnings' : 'none' };
  }
  const print = config.verbose === true;
  const report = config.actionsTrace || config.statusTrace || config.jsonOutput || config.editorOutput || config.metrics;
  return {
    print,
    logs: print ? 'all' : report || config.outputFile ? 'warnings' : 'none',
    ...(report ? { report: config } : {}),
    ...(config.outputFile ? { file: config.outputFile } : {}),
  };
}

type Settings = { stream?: boolean; markdown?: boolean; templates?: Record<string, unknown>; toolConfig?: boolean | Record<string, unknown> };

/**
 * `config`, with the parts of a settings object that are agent options of their
 * own; an option that is set itself wins. A preset name only says what is
 * printed: "silent" must not stop `agent.stream()` from streaming.
 */
export function withOutputSettings<T extends Settings & { output?: unknown }>(config: T): T {
  const { output } = config;
  if (!output || typeof output !== 'object') return config;
  const { stream, markdown, reasoningSteps, template, toolOutputLimit } = readOutput(output)!;
  const { toolConfig } = config;
  return {
    ...config,
    // Reasoning is only readable whole (as `reasoningSteps` of a call).
    stream: config.stream ?? (reasoningSteps ? false : stream),
    markdown: config.markdown ?? markdown,
    ...(template ? { templates: { response: template, ...config.templates } } : {}),
    ...(toolOutputLimit !== undefined
      ? { toolConfig: { outputLimit: toolOutputLimit, ...(typeof toolConfig === 'object' ? toolConfig : {}) } }
      : {}),
  };
}

/** Run one turn with what `output` adds to it: progress lines, and saving the answer. */
export async function runWithOutput<E>(
  output: AgentOutput,
  agent: { name: string; model: string; budget: object; meter?: Meter },
  onEvent: ((event: E) => void) | undefined,
  showAnswer: boolean,
  run: (onEvent?: (event: E) => void) => Promise<string>,
): Promise<string> {
  const { reportRun, saveAnswer } = await import('./output-report');
  const answer = output.report
    ? await reportRun(output.report, agent, onEvent as any, showAnswer && !output.print, run as any)
    : await run(onEvent);
  if (output.file) await saveAnswer(output.file, answer, agent.name);
  return answer;
}
