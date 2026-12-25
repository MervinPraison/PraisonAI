/** Axiom Observability Adapter: sends traces by OTLP, see `../otlp.ts`. */
import type { ObservabilityToolConfig } from '../../types';
import { OtlpObservabilityAdapter } from '../otlp';

export class AxiomObservabilityAdapter extends OtlpObservabilityAdapter {
  constructor(config?: ObservabilityToolConfig) {
    super('axiom', config);
  }
}
