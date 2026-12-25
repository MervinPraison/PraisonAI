/**
 * The progress lines of `output: 'status' | 'trace' | 'debug' | 'json' | 'editor'`.
 * Loaded by the first turn that prints them.
 *
 * Python parity: `output/status.py`, `output/trace.py`, `output/editor.py`.
 * Progress goes to stderr and the answer to stdout, so that the answer can be
 * piped; `json` writes one JSON object per line to stdout. Credentials in tool
 * arguments and results are left out.
 */
import type { OutputConfig } from '../../config';
import { redact, redactText } from '../../observability/redact';
import { Logger } from '../../utils/logger';
import { metered, newMeter, type Meter } from '../loop/record';
import type { AgentEvent } from '../simple';

interface ReportedAgent {
  name: string;
  model: string;
  /** What its model calls are counted on. */
  budget: object;
  /** Counts the run that this report is about, when its outcome is asked for. */
  meter?: Meter;
}

/** What the `editor` output calls a tool. */
const LABELS: Record<string, string> = {
  internet_search: '🔍 Searching the web', search_web: '🔍 Searching the web', web_search: '🔍 Searching the web',
  read_file: '📖 Reading file', write_file: '📝 Writing file', create_file: '📄 Creating file',
  list_files: '📂 Listing files', execute_command: '⚡ Running command',
};

/** One line of at most `length` characters. */
function short(text: string, length: number): string {
  const line = text.replace(/\s+/g, ' ').trim();
  return line.length > length ? `${line.slice(0, length - 3)}...` : line;
}

function argumentList(args: Record<string, unknown>): string {
  return Object.entries(redact(args) as Record<string, unknown>)
    .map(([name, value]) => `${name}=${short(JSON.stringify(value) ?? String(value), 80)}`).join(', ');
}

export async function reportRun(
  config: OutputConfig,
  agent: ReportedAgent,
  onEvent: ((event: AgentEvent) => void) | undefined,
  showAnswer: boolean,
  run: (onEvent: (event: AgentEvent) => void) => Promise<string>,
): Promise<string> {
  const startedAt = Date.now();
  const meter = newMeter(agent.budget, true, agent.meter);
  const { jsonOutput: json, editorOutput: editor, statusTrace: timed } = config;
  const progress = json || editor || config.actionsTrace || timed;
  const line = (text: string) => {
    console.error(`${timed ? `[${new Date().toTimeString().slice(0, 8)}] ` : ''}${text}`);
  };
  const event = (name: string, fields: Record<string, unknown>) => {
    console.log(JSON.stringify({ event: name, agent_name: agent.name, timestamp: Date.now() / 1000, ...fields }));
  };
  const seconds = (since: number) => `[${((Date.now() - since) / 1000).toFixed(1)}s]`;

  if (json) event('agent_start', { model: agent.model });
  else if (progress && !editor) line(`▸ ${agent.name}${config.showParameters ? ` (${agent.model})` : ''}: thinking...`);

  const calls = new Map<string, { args: Record<string, unknown>; at: number }>();
  let steps = 0;
  const watch = (happened: AgentEvent) => {
    if (happened.type === 'tool_call') {
      calls.set(happened.callId, { args: happened.args, at: Date.now() });
    } else if (happened.type === 'tool_result' && progress) {
      const { name, ok } = happened;
      const { args, at } = calls.get(happened.callId) ?? { args: {}, at: Date.now() };
      calls.delete(happened.callId);
      const result = redactText(happened.output);
      if (json) {
        event('tool_end', {
          tool_name: name, tool_args: redact(args), status: ok ? 'ok' : 'error', duration_ms: Date.now() - at,
          [ok ? 'result_summary' : 'error_message']: short(result, 200),
        });
      } else if (editor) {
        const subject = Object.values(redact(args) as Record<string, unknown>).find((value) => typeof value === 'string');
        line(`Step ${++steps}: ${LABELS[name] ?? `🔧 Using ${name}`}${subject ? `: ${short(subject as string, 80)}` : ''}`);
        line(`  ${ok ? '✓ Done' : `✗ ${short(result, 80)}`}`);
      } else {
        line(`  ${ok ? '✓' : '✗'} ${name}(${short(argumentList(args), 200)}) → ${short(result, 80)}${timed ? ` ${seconds(at)}` : ''}`);
      }
    }
    onEvent?.(happened);
  };

  let answer: string;
  try {
    answer = await metered(meter, () => run(watch));
  } catch (error) {
    const message = redactText(error instanceof Error ? error.message : String(error));
    if (json) event('error', { message, duration_ms: Date.now() - startedAt });
    else line(`✗ ${agent.name}: ${short(message, 200)}`);
    throw error;
  }
  const { tokensIn, tokensOut, cost } = meter;
  if (json) {
    event('output', { content: answer });
    event('agent_end', { duration_ms: Date.now() - startedAt, model: agent.model, tokens_in: tokensIn, tokens_out: tokensOut, cost });
    return answer;
  }
  if (showAnswer) console.log(answer);
  if (config.metrics) {
    // Without an async store, runs of one agent that overlap cannot be told apart.
    const used = Number.isNaN(cost) ? 'tokens not known' : `${tokensIn}→${tokensOut} tokens (~$${cost.toFixed(4)})`;
    line(`  📊 ${agent.model}: ${used} ${seconds(startedAt)}`);
  }
  return answer;
}

/** Save the answer inside the project folder. A file that cannot be written does not fail the run (as in Python). */
export async function saveAnswer(file: string, answer: string, agentName: string): Promise<void> {
  try {
    const { writeTaskOutputFile } = await import('../engine/task-output-file');
    const saved = await writeTaskOutputFile({ createDirectory: true }, file, { raw: answer });
    await Logger.info(`Agent ${agentName}: answer saved to ${saved}`);
  } catch (error) {
    await Logger.warnAlways(`Agent ${agentName}: could not save the answer to ${file}: ${(error as Error)?.message ?? error}`);
  }
}
