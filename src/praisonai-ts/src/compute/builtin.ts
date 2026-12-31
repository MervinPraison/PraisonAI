/** The providers that ship with the SDK. The cloud ones are loaded only when one is used. */
import { DockerCompute } from './docker';
import { LocalCompute } from './local';
import type { ComputeConfig, ComputeInstance, ComputeProvider, ExecResult } from './types';

/** Stands in for a provider until its first call loads the real one. */
class LazyCompute implements ComputeProvider {
  private real?: Promise<ComputeProvider>;

  constructor(readonly name: string, readonly needs: string, private readonly load: () => Promise<ComputeProvider>) {}

  private get provider(): Promise<ComputeProvider> {
    return (this.real ??= this.load());
  }

  async isAvailable(): Promise<boolean> { return (await this.provider).isAvailable(); }
  async provision(config?: ComputeConfig): Promise<ComputeInstance> { return (await this.provider).provision(config); }
  async execute(id: string, command: string, config?: ComputeConfig): Promise<ExecResult> {
    return (await this.provider).execute(id, command, config);
  }
  async shutdown(id: string): Promise<void> { return (await this.provider).shutdown(id); }
  async listInstances(): Promise<ComputeInstance[]> { return (await this.provider).listInstances(); }
  async getStatus(id: string): Promise<ComputeInstance | null> { return (await this.provider).getStatus(id); }
}

export const BUILTIN_COMPUTE: Readonly<Record<string, () => ComputeProvider>> = {
  local: () => new LocalCompute(),
  docker: () => new DockerCompute(),
  daytona: () => new LazyCompute('daytona', 'DAYTONA_API_KEY', async () => new (await import('./daytona')).DaytonaCompute()),
  e2b: () => new LazyCompute('e2b', 'E2B_API_KEY', async () => new (await import('./e2b')).E2BCompute()),
  modal: () => new LazyCompute('modal', "the 'modal' package, and MODAL_TOKEN_ID with MODAL_TOKEN_SECRET or ~/.modal.toml",
    async () => new (await import('./modal')).ModalCompute()),
};
