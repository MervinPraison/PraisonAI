/**
 * Chat command - Chat with an AI agent
 */

import { resolveBackend } from '../../llm/backend-resolver';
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

/** An answer from an agent, for the options that need one (tools, memory, knowledge, MCP servers). */
async function askWithExtras(extras: AgentExtras, prompt: string, history: Turn[], model: string, onToken?: (token: string) => void) {
  const { Agent } = await import('../../agent/simple');
  const agent = new Agent({ name: 'CLI Agent', instructions: 'You are a helpful AI assistant.', llm: model, verbose: false, ...extras.config });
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
  const prompt = args[0];
  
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

  let extras: AgentExtras | undefined;
  try {
    extras = await openExtras(options);
    const conversation = await openConversation(options);
    const messages = [...conversation.history, { role: 'user' as const, content: prompt }];

    let responseText = '';
    let inputTokens = 0;
    let outputTokens = 0;

    if (config.stream && outputFormat !== 'json') {
      // Streaming mode (only for non-JSON output)
      const onToken = (token: string) => {
        process.stdout.write(token);
        responseText += token;
      };
      if (extras) {
        const { text } = await askWithExtras(extras, prompt, conversation.history, config.model, onToken);
        if (!responseText) process.stdout.write(text);
        responseText = text;
      } else {
        const { provider } = await resolveBackend(config.model);
        const stream = await provider.streamText({ messages, onToken });
        for await (const chunk of stream) {
          // Stream is consumed by onToken
        }
      }
      console.log(); // New line after streaming
      await conversation.save(prompt, responseText);
    } else {
      // Non-streaming mode
      if (extras) {
        const result = await askWithExtras(extras, prompt, conversation.history, config.model);
        responseText = result.text;
        inputTokens = result.input;
        outputTokens = result.output;
      } else {
        const { provider } = await resolveBackend(config.model);
        const result = await provider.generateText({ messages });
        responseText = result.text;
        inputTokens = result.usage?.promptTokens || 0;
        outputTokens = result.usage?.completionTokens || 0;
      }
      await conversation.save(prompt, responseText);

      if (outputFormat === 'json') {
        const duration = Date.now() - startTime;
        outputJson(formatSuccess(
          { response: responseText },
          {
            duration_ms: duration,
            model: config.model,
            tokens: {
              input: inputTokens,
              output: outputTokens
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
