/**
 * CLI command: interactive
 * Interactive TUI mode with slash commands
 */

import type { Agent as AgentClass } from '../../agent/simple';
import { createInteractiveTUI, type InteractiveTUI } from '../features/interactive-tui';
import { resolveConfig } from '../config/resolve';

/** Answers with an agent, and follows what /model, /clear and /undo change. */
function createAnswerer(tui: () => InteractiveTUI) {
  let agent: AgentClass | undefined;
  let model: string | undefined;
  /** How many messages the agent had before each question. */
  const before: number[] = [];

  return async (question: string, signal: AbortSignal): Promise<string> => {
    const context = tui().getContext();
    const questions = context.history!;
    if (!agent || context.model !== model) {
      const { Agent } = await import('../../agent/simple');
      const messages = agent?.getHistory();
      model = context.model;
      agent = new Agent({ name: 'Assistant', instructions: 'You are a helpful AI assistant.', llm: model, verbose: false });
      agent['_budget'].onUsage = (used, input, output) => {
        const usage = tui().getCostTracker().addUsage(used, input, output);
        tui().updateContext({ tokenCount: (tui().getContext().tokenCount ?? 0) + usage.usage.totalTokens });
      };
      if (messages) agent.setHistory(messages);
    }
    if (questions.length < before.length) {
      agent.setHistory(agent.getHistory().slice(0, before[questions.length]));
      before.length = questions.length;
    }

    const count = agent.getHistory().length;
    let shown = false;
    const answer = await agent.start(question, undefined, (token) => {
      shown = true;
      process.stdout.write(token);
    }, signal);
    before.push(count);
    questions.push(question);
    if (!shown) return answer;
    process.stdout.write('\n');
    return '';
  };
}

export async function execute(args: string[], options: Record<string, unknown>): Promise<void> {
  const isJson = Boolean(options.output === 'json' || options.json);

  if (isJson) {
    console.log(JSON.stringify({
      success: false,
      error: 'Interactive mode does not support JSON output'
    }));
    process.exit(1);
  }

  const historyFile = options.history as string | undefined;
  const { model } = resolveConfig({
    configPath: options.config as string | undefined,
    profile: options.profile as string | undefined,
    model: options.model as string | undefined,
  });

  console.log('Starting interactive mode...');
  console.log('Type /help for available commands, /exit to quit.\n');

  const answer = createAnswerer(() => tui);
  const tui: InteractiveTUI = createInteractiveTUI({
    prompt: options.prompt as string || '> ',
    historyFile,
    welcomeMessage: `PraisonAI Interactive Mode
Model: ${model}
Type /help for commands, /exit to quit.`,
    onMessage: async (message, signal) => {
      try {
        return await answer(message, signal);
      } catch (error) {
        // A script that pipes its questions in has to see the failure.
        if (!process.stdin.isTTY) process.exitCode = 1;
        throw error;
      }
    },
    onExit: () => {
      console.log('\nGoodbye!');
    }
  });

  tui.updateContext({ model });

  try {
    await tui.start();
  } catch (error: any) {
    console.error(`Error: ${error.message}`);
    process.exit(1);
  }
}

export function showHelp(): void {
  console.log(`Interactive - Interactive TUI mode

Usage:
  praisonai-ts interactive [options]

Options:
  --model, -m     Model to use
  --prompt        Custom prompt string (default: "> ")
  --history       Path to history file

Slash Commands (in interactive mode):
  /help           Show available commands
  /cost           Show token usage and cost
  /clear          Clear conversation history
  /model [name]   Show or change model
  /tokens         Show token count
  /plan           Manage task plan
  /undo           Forget the last question and answer
  /diff           Show pending changes
  /commit [text]  Commit the staged changes
  /settings       Show or modify settings
  /map            Show repository map
  /exit           Exit interactive mode

Examples:
  praisonai-ts interactive
  praisonai-ts interactive --model gpt-6-luna
  praisonai-ts interactive --history ~/.praisonai_history
`);
}
