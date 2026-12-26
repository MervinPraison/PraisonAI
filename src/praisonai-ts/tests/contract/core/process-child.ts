/** Run by process.test.ts in its own Node process: use an agent in every way, then stop. */
import { Agent } from '../../../src';
import { blockOutsideNetwork } from './network-guard';

const guard = blockOutsideNetwork();
const unhandled: string[] = [];
process.on('unhandledRejection', (reason) => unhandled.push(String(reason)));
process.stdout.write = (() => true) as any;
console.log = console.error = () => undefined;

const agent = (config: object = {}) =>
  new Agent({ name: 'A', instructions: 'S', llm: 'gpt-4o-mini', baseURL: process.env.MODEL_URL, apiKey: 'k', verbose: false, ...config } as any);
const quietly = (run: Promise<unknown>) => run.then(() => undefined, () => undefined);

async function main() {
  const look = (q: string) => q;
  await agent({ tools: [look], toolConfig: { timeout: 20 } }).chat('use the tool');
  await agent({ stream: false, memory: true }).chat('answer');
  await quietly(agent().chat('fail'));
  await quietly(agent().chat('cut'));
  await quietly(agent({ tools: [() => Promise.reject(new Error('kaput'))] }).chat('use the tool'));
  await quietly(agent().chat('wait', undefined, AbortSignal.timeout(20)));
  for await (const _ of agent().stream('answer')) break;
  // Give a late rejection the chance to show itself.
  await new Promise((resolve) => setTimeout(resolve, 20));
  process.send!({ finishedAt: Date.now(), unhandled, refused: guard.refused });
  process.disconnect();
}
void main();
