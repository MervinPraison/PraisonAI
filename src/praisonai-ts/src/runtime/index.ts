/**
 * Runtime execution protocols and registry for PraisonAI agents.
 *
 * Port of the protocol and registry parts of `praisonaiagents/runtime/`
 * (`protocols.py`, `registry.py`, `builtin.py`). Turn contexts,
 * capabilities, middleware, doctor rules and health checks are not yet
 * ported. The run journal is in `journal.ts`.
 */
export {
  RuntimeConfig,
  RuntimeResult,
  RuntimeDelta,
  isAgentRuntime,
} from './protocols';
export type {
  RuntimeMode,
  TurnRuntimeProtocol,
  TurnContextBuilderProtocol,
  RuntimeConfigInit,
  RuntimeResultInit,
  RuntimeDeltaInit,
  RuntimeDeltaType,
  RuntimeCapabilityMatrix,
  RunTurnOptions,
  AgentRuntimeProtocol,
} from './protocols';

export {
  RuntimeRegistryEntry,
  RuntimeRegistryError,
  RuntimeRegistry,
  PraisonAIRuntime,
  getRuntimeRegistry,
  registerRuntime,
  unregisterRuntime,
  listRuntimes,
  resolveRuntime,
  addRuntimeAlias,
  isRuntimeAvailable,
} from './registry';
export type {
  RuntimeRegistryEntryInit,
  RuntimeFactory,
  RuntimeRegistryProtocol,
  RuntimeAgentLike,
  PraisonAIRuntimeOptions,
} from './registry';

export { RunJournal } from './journal';
export type { JournalEvent, JournalKind, RunMeta } from './journal';
