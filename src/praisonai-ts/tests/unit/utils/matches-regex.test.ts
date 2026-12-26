import { ApprovalManager, createDangerousPatternChecker } from '../../../src/ai/tool-approval';
import { routeConditions } from '../../../src/agent/router';
import { DictCondition } from '../../../src/conditions';
import { builtinGuardrails } from '../../../src/guardrails';
import { RulesManager } from '../../../src/memory/rules-manager';

/** `regex.test()` keeps its place in a `g` or `y` regex, so every second call missed. */
describe.each(['g', 'y', 'gi', ''])('a pattern with the flags "%s" matches every time', (flags) => {
  const pattern = () => new RegExp('delete', flags);
  const always = async (check: () => unknown) => {
    for (let i = 0; i < 4; i++) expect(await check()).toBe(true);
  };

  it('in the rules of an ApprovalManager', async () => {
    const manager = new ApprovalManager();
    manager.onApprovalRequest(async () => true);
    manager.addAutoDeny(pattern());
    await always(async () => !(await manager.requestApproval({ toolName: 'delete_file', input: {} })));

    const quoted = () => new RegExp('"delete', flags.replace('y', ''));
    const byInput = new ApprovalManager();
    byInput.onApprovalRequest(async () => false);
    byInput.addAutoApprove(/^run/g, quoted());
    await always(() => byInput.requestApproval({ toolName: 'run', input: ['delete'] }));
  });

  it('in a guardrail, a rule, a route, a condition and a check for approval', async () => {
    const guardrail = builtinGuardrails.pattern(pattern(), false);
    await always(async () => (await guardrail.run('delete it')).status === 'failed');
    const rules = new RulesManager({ rules: [{ id: 'r', pattern: pattern(), action: 'block' } as any] });
    await always(() => !rules.evaluate('delete it').passed);
    const route = routeConditions.pattern(pattern());
    await always(() => route('delete it'));
    const condition = new DictCondition({ text: pattern() });
    await always(() => condition.evaluate({ text: 'delete it' }));
    const needsApproval = createDangerousPatternChecker([new RegExp('launch', flags)]);
    await always(() => needsApproval('launch it'));
  });
});
