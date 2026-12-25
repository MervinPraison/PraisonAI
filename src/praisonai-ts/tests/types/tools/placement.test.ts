/**
 * The types of an Agent's `toolsRunOn`, `runOn` and `runtime`. ts-jest compiles this file with full
 * type checks, and that is the test: a place or a managed runtime may be given as an
 * object, also when it is an instance of a class. The code in `uses` never runs.
 */
import { Agent } from '../../../src/agent/simple';
import { ComputeToolPlace, LocalCompute } from '../../../src/compute';
import { PraisonAIRuntime, RuntimeConfig } from '../../../src/runtime';
import { AnthropicManagedAgent } from '../../../src/managed/anthropic';

export function uses(runtime: AnthropicManagedAgent): void {
  new Agent({ toolsRunOn: new ComputeToolPlace(new LocalCompute()) });
  new Agent({ toolsRunOn: 'docker' });
  new Agent({ runOn: runtime });
  new Agent({ runOn: 'anthropic' });
  new Agent({ runtime: new PraisonAIRuntime() });
  new Agent({ runtime: new RuntimeConfig({ runtimeId: 'praisonai' }) });
  // @ts-expect-error a number names no place
  new Agent({ toolsRunOn: 3 });
}

it('compiles', () => expect(uses).toBeInstanceOf(Function));
