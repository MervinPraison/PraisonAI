import { PREPARE_STEPS } from '../../../src/agent/fork';
import { Agent } from '../../../src/agent/simple';

it('every step that prepares a served agent is a method of Agent', () => {
  // The steps are called by name, so the compiler does not notice a renamed method.
  const missing = PREPARE_STEPS.filter((step) => typeof (Agent.prototype as any)[step] !== 'function');
  expect(missing).toEqual([]);
});
