/** Code of a user, compiled only: by `tsc -p tsconfig.test.json` against src, by compile.mjs against a built package. */
import { Agent, AgentTeam, Task, defineTool, handoff, tool, type AgentOptions, type RunOptions, type SimpleAgentConfig } from 'praisonai';
import { Agent as CoreAgent, type AgentOptions as CoreOptions, type RunOptions as CoreRunOptions } from 'praisonai/core';
import { z } from 'zod';

const weather = tool({
  name: 'weather',
  description: 'Weather in a city',
  parameters: z.object({ city: z.string(), days: z.number().optional() }),
  execute: async ({ city, days }) => `${city.toUpperCase()} ${days?.toFixed(0)}`,
});
const search = defineTool({
  name: 'search', description: 'Search the web', parameters: z.object({ query: z.string() }),
  execute: async ({ query }: { query: string }) => query.length,
});

const settings: AgentOptions = {
  name: 'Forecaster', instructions: 'You report the weather.',
  llm: { model: 'gpt-4o-mini', temperature: 0.7, maxTokens: 200 }, tools: [weather, search],
};
const sameSettings: SimpleAgentConfig = settings;
const coreSettings: CoreOptions = settings;

/** A model object of the AI SDK, as its packages type it. */
declare const claude: {
  readonly specificationVersion: 'v3'; readonly provider: string; readonly modelId: string;
  doGenerate(options: { prompt: unknown[] }): PromiseLike<object>; doStream(options: { prompt: unknown[] }): PromiseLike<object>;
};
export const cached: AgentOptions[] = [
  { llm: { model: claude, promptCaching: true, temperature: 0, fallbackModels: ['gpt-6-luna'] } },
  { model: { model: claude, promptCaching: true } },
  { model: claude, llm: { promptCaching: true } },
];

const call: RunOptions = { temperature: 0, signal: new AbortController().signal, toolChoice: 'none', seed: 7 };
const coreCall: CoreRunOptions = call;

export async function oneAgent(): Promise<string[]> {
  const agent = new Agent(settings);
  const coreAgent = new CoreAgent(coreSettings);
  const answers: string[] = [await agent.start('Hi', call), await agent.chat('Hi', call), await coreAgent.chat('Hi', coreCall)];
  for await (const token of agent.stream('Hi', call)) answers.push(token);
  for await (const event of agent.streamEvents('Hi', call)) if (event.type === 'text') answers.push(event.delta);
  return answers;
}

export async function twoAgents(): Promise<unknown> {
  const forecaster = new Agent(sameSettings);
  const writer = new Agent({ instructions: 'You write.', handoffs: [forecaster, handoff({ agent: forecaster })] });
  const facts = new Task({ description: 'Find the facts', agent: forecaster });
  const text = new Task({ description: 'Write about them', agent: writer, dependencies: [facts] });
  return new AgentTeam({ agents: [forecaster, writer], tasks: [facts, text] }).start();
}

export function mistakes(agent: Agent): void {
  // @ts-expect-error instructions
  new Agent({ instructons: 'x' });
  // @ts-expect-error promptCaching
  new Agent({ llm: { model: claude, promptCashing: true } });
  // @ts-expect-error a number is no model
  new Agent({ llm: { model: 42 } });
  // @ts-expect-error a number is no tool
  new Agent({ tools: [42] });
  // @ts-expect-error temperature
  void agent.start('Hi', { temprature: 0.1 });
  // @ts-expect-error temperature
  void agent.chat('Hi', { temprature: 0.1 });
  // @ts-expect-error belongs to the agent: llm: { model, maxTokens }
  agent.stream('Hi', { maxTokens: 10 });
  // @ts-expect-error city is a string
  tool({ name: 'x', description: 'x', parameters: z.object({ city: z.string() }), execute: ({ city }) => city.toFixed() });
}
