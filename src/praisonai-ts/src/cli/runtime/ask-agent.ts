/**
 * One question to an agent, for commands that run saved work (jobs, schedules).
 */
import { resolveConfig } from '../config/resolve';

export async function askAgent(prompt: string, options: Record<string, unknown> = {}, signal?: AbortSignal): Promise<string> {
  const { Agent } = await import('../../agent/simple');
  const config = resolveConfig({
    configPath: options.config as string | undefined,
    profile: options.profile as string | undefined,
    model: options.model as string | undefined,
  });
  const agent = new Agent({ name: 'CLI Agent', instructions: 'You are a helpful AI assistant.', llm: config.model, verbose: false });
  return agent.start(prompt, undefined, undefined, signal);
}
