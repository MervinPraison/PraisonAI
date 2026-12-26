/** Rules that allow and rules that deny a call match it in the same way. */
import { ApprovalManager } from '../../../src/ai/tool-approval';

type Rule = Parameters<ApprovalManager['addAutoApprove']>;
const input = { path: '/tmp/a.txt' };

it.each<[string, boolean, Rule]>([
  ['the name', true, ['write']],
  ['another name', false, ['writ']],
  ['a name by pattern', true, [/^wri/]],
  ['another name by pattern', false, [/^read/]],
  ['the input', true, ['write', /\.txt/]],
  ['another input', false, ['write', /\.md/]],
  ['a check of the input', true, ['write', (given) => given === input]],
  ['a check that says no', false, ['write', () => false]],
  ['the input for another name', false, ['read', /\.txt/]],
  ['a global pattern', true, [/write/g, /txt/g]],
])('%s', async (_name, matches, rule) => {
  const ask = async (manager: ApprovalManager, handler: boolean) => {
    const handled = jest.fn(async () => handler);
    manager.onApprovalRequest(handled);
    const events: string[] = [];
    for (const name of ['auto-approved', 'auto-denied']) manager.on(name, () => events.push(name));
    const answers = [await manager.requestApproval({ toolName: 'write', input }), await manager.requestApproval({ toolName: 'write', input })];
    return { answers, events, asked: handled.mock.calls.length };
  };
  const allow = new ApprovalManager();
  allow.addAutoApprove('nosuch');
  allow.addAutoApprove(...rule);
  expect(await ask(allow, false)).toEqual(matches
    ? { answers: [true, true], events: ['auto-approved', 'auto-approved'], asked: 0 }
    : { answers: [false, false], events: [], asked: 2 });

  const deny = new ApprovalManager();
  deny.addAutoDeny('nosuch');
  deny.addAutoDeny(...rule);
  expect(await ask(deny, true)).toEqual(matches
    ? { answers: [false, false], events: ['auto-denied', 'auto-denied'], asked: 0 }
    : { answers: [true, true], events: [], asked: 2 });
});

it('a rule that denies goes before one that allows', async () => {
  const manager = new ApprovalManager();
  manager.addAutoApprove(/./);
  manager.addAutoDeny('write', /secret/);
  expect(await manager.requestApproval({ toolName: 'write', input: 'a secret' })).toBe(false);
  expect(await manager.requestApproval({ toolName: 'write', input: 'a note' })).toBe(true);
});
