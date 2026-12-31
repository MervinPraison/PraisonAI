/**
 * CLI command: interactive
 * Interactive TUI mode with slash commands
 */

import type { Agent as AgentClass } from '../../agent/simple';
import { createInteractiveTUI, type InteractiveTUI } from '../features/interactive-tui';
import { resolveConfig } from '../config/resolve';
import { openExtras, type AgentExtras } from '../runtime/agent-extras';
import { openConversation, type Conversation } from '../runtime/conversation';

/** Answers with an agent, and follows what /model, /clear and /undo change. */
function createAnswerer(tui: () => InteractiveTUI, conversation: Conversation, extras?: AgentExtras) {
  let agent: AgentClass | undefined;
  let model: string | undefined;
  /** How many messages the agent had before each question. */
  const before = conversation.history.flatMap(({ role }, index) => (role === 'user' ? [index] : []));
  /** What was said, as it is saved: a question and its answer for each entry of `before`. */
  let said = [...conversation.history];
  const starts = [...before];

  /** Forget here, and in the saved conversation, what /undo or /clear removed. */
  const sync = async () => {
    const questions = tui().getContext().history!;
    if (questions.length >= before.length) return;
    agent?.setHistory(agent.getHistory().slice(0, before[questions.length]));
    said = said.slice(0, starts[questions.length]);
    before.length = starts.length = questions.length;
    await conversation.replace(said);
  };

  const answer = async (question: string, signal: AbortSignal): Promise<string> => {
    const context = tui().getContext();
    const questions = context.history!;
    if (!agent || context.model !== model) {
      const { Agent } = await import('../../agent/simple');
      const messages = agent?.getHistory();
      model = context.model;
      agent = new Agent({ name: 'Assistant', instructions: 'You are a helpful AI assistant.', llm: model, verbose: false, ...extras?.config });
      agent['_budget'].onUsage = (used, input, output) => {
        const usage = tui().getCostTracker().addUsage(used, input, output);
        tui().updateContext({ tokenCount: (tui().getContext().tokenCount ?? 0) + usage.usage.totalTokens });
      };
      agent.setHistory(messages ?? said);
    }
    await sync();

    const count = agent.getHistory().length;
    let shown = false;
    const answer = await agent.start(question, undefined, (token) => {
      shown = true;
      process.stdout.write(token);
    }, signal);
    before.push(count);
    starts.push(said.length);
    said.push({ role: 'user', content: question }, { role: 'assistant', content: answer });
    questions.push(question);
    await conversation.save(question, answer);
    if (!shown) return answer;
    process.stdout.write('\n');
    return '';
  };
  return { answer, sync };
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

  let extras: AgentExtras | undefined;
  let conversation: Conversation;
  try {
    extras = await openExtras(options);
    conversation = await openConversation(options);
  } catch (error) {
    await extras?.close();
    console.error(`Error: ${(error as Error).message}`);
    process.exit(1);
  }

  console.log('Starting interactive mode...');
  console.log('Type /help for available commands, /exit to quit.\n');

  const { answer, sync } = createAnswerer(() => tui, conversation, extras);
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
      // /exit has said it already.
      if (!left) console.log('\nGoodbye!');
    }
  });

  let left = false;
  tui.updateContext({
    model,
    onOutput: (text) => {
      left = text === 'Goodbye!';
      console.log(text);
    },
    history: conversation.history.flatMap(({ role, content }) => (role === 'user' ? [content] : [])),
  });

  try {
    await tui.start();
    await sync();
  } catch (error: any) {
    console.error(`Error: ${error.message}`);
    process.exitCode = 1;
  } finally {
    await extras?.close();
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
  --session <id>  Continue and save this conversation (/undo and /clear change it too)
  --tools <list>  Comma-separated tools
  --memory        Use what was saved with "memory add" (--user-id: whose)
  --knowledge     Use what was saved with "knowledge add"
  --mcp <names>   Use the tools of these MCP servers (names from "mcp add", or all)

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
