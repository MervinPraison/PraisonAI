/**
 * Compute providers: where an agent's tools run.
 *
 * Local, Docker, Daytona, E2B and Modal ship here, and the registry is open, so
 * another one can be added without touching callers. To configure a cloud
 * provider, import its class: `import { E2BCompute } from 'praisonai/compute/e2b'`.
 *
 * Python parity: `praisonai_sandbox.compute`.
 */
import { ComputeError, type ComputeProvider } from './types';
import { BUILTIN_COMPUTE } from './builtin';
import { ComputeToolPlace, registerComputeToolPlaces } from './tool-place';
import { registerToolPlace } from '../agent/features/placement';
import { computeRunner, registerSandboxRunner, sandboxRunnerNames } from '../agent/features/sandbox';

export * from './types';
export { LocalCompute } from './local';
export { DockerCompute } from './docker';
export { ComputeToolPlace, registerComputeToolPlaces } from './tool-place';

type Factory = () => ComputeProvider;

const registry = new Map<string, Factory>(Object.entries(BUILTIN_COMPUTE));

/**
 * Add a provider. Lets a remote one be supplied without changing this file.
 *
 * The name is ALSO registered as a `toolsRunOn` place, so a caller who
 * registers 'e2b' can immediately write `new Agent({ toolsRunOn: 'e2b' })`.
 * Without this bridge the two registries drift: the provider exists here but
 * `resolvePlacement` validates against a separate place registry and still
 * rejects the name as "not a known place". `sandbox: '<name>'` works too, unless
 * a sandbox runner of that name is registered already.
 */
export function registerComputeProvider(name: string, factory: Factory): void {
  const key = name.toLowerCase();
  registry.set(key, factory);
  // A provider is only useful through `toolsRunOn` if it is also a place the
  // agent can select. Registering here but not there is the gap that let
  // `resolveComputeProvider('e2b')` succeed while `new Agent({ toolsRunOn: 'e2b' })`
  // threw "not a known place" -- so mirror the registration into the placement
  // registry, on the same lazy factory.
  registerToolPlace(key, () => new ComputeToolPlace(factory()));
  if (!sandboxRunnerNames().includes(key)) registerSandboxRunner(key, () => computeRunner(key));
}

/** Provider names available in this build. */
export function listComputeProviders(): string[] {
  return [...registry.keys()].sort();
}

/**
 * Resolve a `toolsRunOn`-style value to a provider.
 *
 * An unknown name RAISES and lists what exists. Falling back to local would run
 * on the host something the caller asked to run in a sandbox -- the silent
 * wrongness this package has repeatedly been bitten by, and here it would be a
 * security property rather than an inconvenience.
 */
export function resolveComputeProvider(target: string | ComputeProvider | undefined | null): ComputeProvider | null {
  if (target === undefined || target === null || target === '') return null;
  if (typeof target !== 'string') {
    if (typeof (target as ComputeProvider).execute === 'function') return target as ComputeProvider;
    throw new ComputeError(
      'A compute provider must be a name, or an object implementing execute().'
    );
  }
  const factory = registry.get(target.toLowerCase());
  if (!factory) {
    throw new ComputeError(
      `Unknown compute provider '${target}'. Available: ${listComputeProviders().join(', ')}. ` +
        `Falling back to local would run on the host something you asked to sandbox.`
    );
  }
  return factory();
}

// Populate the toolsRunOn registry by the act of having providers, rather than
// by a caller remembering a setup step.
registerComputeToolPlaces();
