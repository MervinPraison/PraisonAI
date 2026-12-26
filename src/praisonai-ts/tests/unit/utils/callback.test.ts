import vm from 'vm';
import { callAndForget } from '../../../src/utils/callback';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';

it.each([
  ['throws', () => { throw 'no'; }],
  ['rejects', async () => { throw 'no'; }],
  ['rejects in another realm', () => vm.runInNewContext('Promise.reject("no")')],
])('tells what went wrong when the callback %s', async (_how, call) => {
  const failed = jest.fn();
  callAndForget(call, failed);
  await reportUnhandledRejections();
  expect(failed.mock.calls).toEqual([['no']]);
});

it('does not start a query that the callback only returns', async () => {
  const then = jest.fn();
  callAndForget(() => ({ then }), () => undefined);
  await reportUnhandledRejections();
  expect(then).not.toHaveBeenCalled();
});
