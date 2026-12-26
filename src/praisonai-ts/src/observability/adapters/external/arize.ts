/** Arize AX Observability Adapter: sends traces by OTLP, see `../otlp.ts`. */
import type { ObservabilityToolConfig } from '../../types';
import { OtlpObservabilityAdapter } from '../otlp';

export class ArizeObservabilityAdapter extends OtlpObservabilityAdapter {
  constructor(config?: ObservabilityToolConfig) {
    super('arize', config);
  }
}
