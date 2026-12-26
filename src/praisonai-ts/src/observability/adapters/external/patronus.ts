/**
 * Patronus Observability Adapter
 *
 * NOTHING IS DELIVERED: Patronus has retired its platform and takes no traces
 * any more (https://docs.patronus.ai). This adapter records traces in memory and sends
 * nothing to Patronus. It therefore reports `isEnabled === false` and warns on
 * construction; see `./undelivered.ts` for the rationale.
 */
import type { ObservabilityToolConfig } from '../../types';
import { UndeliveredObservabilityAdapter } from './undelivered';

export class PatronusObservabilityAdapter extends UndeliveredObservabilityAdapter {
  constructor(config?: ObservabilityToolConfig) {
    super('patronus', config, 'Patronus has retired its platform');
  }
}
