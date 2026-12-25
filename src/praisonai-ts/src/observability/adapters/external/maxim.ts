/** Maxim Observability Adapter: sends traces by OTLP, see `../otlp.ts`. */
import type { ObservabilityToolConfig } from '../../types';
import { OtlpObservabilityAdapter } from '../otlp';

export class MaximObservabilityAdapter extends OtlpObservabilityAdapter {
  constructor(config?: ObservabilityToolConfig) {
    super('maxim', config);
  }
}
