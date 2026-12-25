/**
 * Chat command - Chat with an AI agent
 */

import { openExtras, type AgentExtras, type ExtrasOptions } from '../runtime/agent-extras';
import { openConversation, type Turn } from '../runtime/conversation';
import { resolveConfig } from '../config/resolve';
import { printSuccess, printError, outputJson, formatSuccess, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { EXIT_CODES } from '../spec/cli-spec';
import { ERROR_CODES, normalizeError } from '../output/errors';

export interface ChatOptions extends ExtrasOptions {
  model?: string;
  stream?: boolean;
  session?: string;
  verbose?: boolean;
  profile?: string;
  config?: string;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

/** An answer from an agent, as in `run`: it reads the instruction files of the project, such as AGENTS.md. */
async function ask(extras: AgentExtras | undefined, prompt: string, history: Turn[], model: string, markdown: boolean, onToken?: (token: string) => void) {
  const { Agent } = await import('../../agent/simple');
  const agent = new Agent({ name: 'CLI Agent', instructions: 'You are a helpful AI assistant.', llm: model, verbose: false, markdown, stream: onToken !== undefined, ...extras?.config });
  if (history.length > 0) agent.setHistory(history);
  let input = 0;
  let output = 0;
  agent['_budget'].onUsage = (_model, promptTokens, completionTokens) => {
    input += promptTokens;
    output += completionTokens;
  };
  return { text: await agent.start(prompt, undefined, onToken), input, output };
}

export async function execute(args: string[], options: ChatOptions): Promise<void> {
  const prompt = args.join(' ');
  
  if (!prompt) {
    if (options.json || options.output === 'json') {
      printError(ERROR_CODES.MISSING_ARG, 'Please provide a prompt');
    } else {
      await pretty.error('Please provide a prompt');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  // Resolve config with precedence
  const config = resolveConfig({
    configPath: options.config,
    profile: options.profile,
    model: options.model,
    verbose: options.verbose,
    stream: options.stream
  });

  const startTime = Date.now();
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  // A script that reads the answer wants plain text.
  const markdown = outputFormat === 'pretty' && Boolean(process.stdout.isTTY);

  let extras: AgentExtras | undefined;
  try {
    extras = await openExtras(options);
    const conversation = await openConversation(options);

    let responseText = '';

    if (config.stream && outputFormat !== 'json') {
      // Streaming mode (only for non-JSON output)
      const onToken = (token: string) => {
        process.stdout.write(token);
        responseText += token;
      };
      const { text } = await ask(extras, prompt, conversation.history, config.model, markdown, onToken);
      if (!responseText) process.stdout.write(text);
      responseText = text;
      console.log(); // New line after streaming
      await conversation.save(prompt, responseText);
    } else {
      // Non-streaming mode
      const { text, input, output } = await ask(extras, prompt, conversation.history, config.model, markdown);
      responseText = text;
      await conversation.save(prompt, responseText);

      if (outputFormat === 'json') {
        const duration = Date.now() - startTime;
        outputJson(formatSuccess(
          { response: responseText },
          {
            duration_ms: duration,
            model: config.model,
            tokens: {
              input,
              output
            }
          }
        ));
      } else {
        console.log(responseText);
      }
    }

    await extras?.close();
  } catch (error) {
    await extras?.close();
    const cliError = normalizeError(error);
    
    if (outputFormat === 'json') {
      outputJson(formatError(cliError.code, cliError.message, cliError.details));
    } else {
      await pretty.error(cliError.message);
      if (config.verbose && error instanceof Error && error.stack) {
        await pretty.dim(error.stack);
      }
    }
    
    process.exit(cliError.exitCode);
  }
}
