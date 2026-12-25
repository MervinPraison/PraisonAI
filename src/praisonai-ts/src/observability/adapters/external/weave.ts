/** Weights & Biases Weave Observability Adapter: sends traces by OTLP, see `../otlp.ts`. */
import type { ObservabilityToolConfig } from '../../types';
import { OtlpObservabilityAdapter } from '../otlp';

export class WeaveObservabilityAdapter extends OtlpObservabilityAdapter {
  constructor(config?: ObservabilityToolConfig) {
    super('weave', config);
  }
}
