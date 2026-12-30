/** What the live tests print (tests/live/reporter.js): no keys, and no failure left out. */
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

const KEY = 'the-key-that-was-pasted-with-a-line-break';
const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'live-reporter-'));
const env = process.env;
const writes = [process.stdout.write, process.stderr.write];
let report: (cases: object[], ledger?: object[]) => string;

beforeAll(() => {
  process.env = { ...env, PASTED_KEY: ` ${KEY}\n`, LIVE_TEST_LEDGER: path.join(folder, 'ledger.jsonl'), GITHUB_STEP_SUMMARY: '' };
  const LiveReporter = require('../live/reporter.js');
  [process.stdout.write, process.stderr.write] = writes;
  report = (cases, ledger = []) => {
    fs.writeFileSync(process.env.LIVE_TEST_LEDGER!, ledger.map((line) => `${JSON.stringify(line)}\n`).join(''));
    return Object.assign(Object.create(LiveReporter.prototype), {
      started: Date.now(), cases: new Map(cases.map((each, i) => [i, { ancestorTitles: ['OpenAI', 'own client'], title: `case ${i}`, fullName: `case ${i}`, ...each }])),
    }).summary(true);
  };
});
afterAll(() => {
  process.env = env;
  fs.rmSync(folder, { recursive: true, force: true });
});
const failure = (message: string) => report([{ status: 'failed', failureMessages: [message] }]);

it.each([
  ['a key without the line break it was pasted with', KEY, '[key]'],
  ['a key of OpenAI', 'sk-proj-abcdefghijklmnopqrstuvwxyz', '[key]'],
  ['a key of Google', 'AIzaSyA1234567890abcdefghij', '[key]'],
  ['a newer key of Google', 'AQ.Ab8RN6Kabcdefgh_ijklmnop-qrstuv', '[key]'],
  ['an organisation', 'org-AbCdEfGh12345678', 'org-[hidden]'],
  ['a project of OpenAI', 'proj_AbCdEfGh12345678', 'proj_[hidden]'],
  ['a project of Google', 'projects/123456789012', 'projects/[hidden]'],
  ['a project of Google in a sentence', 'project 123456789012', 'project [hidden]'],
])('hides %s', (_what, secret, instead) => {
  const text = failure(`Refused for ${secret} today`);
  expect(text).not.toContain(secret);
  expect(text).toContain(`Refused for ${instead} today`);
});

it('keeps the case that reached the limit, whose second try was not made', () => {
  // A check after each case fails too when nothing was asked.
  const notRun = ['Not run: The live tests stopped at their limit.', 'Error: expect(received).toEqual(expected)'];
  const text = report([
    { status: 'failed', failureMessages: notRun, retryReasons: ['LLMError: over the limit'], invocations: 2 },
    { status: 'failed', failureMessages: notRun, retryReasons: notRun, invocations: 2 },
    { status: 'passed' },
  ]);
  expect(text).toContain('| 1 passed, 1 failed, **1 not run** |');
  expect(text).toContain('| case 0 | failed: LLMError: over the limit |');
  expect(text).not.toContain('| case 1 |');
});

it('says which provider was left alone', () => {
  const reason = 'Claude failed 5 times in a row (503, 503, 503, 503, 503), so nothing more was asked of it.';
  expect(report([], [{ type: 'stopped', provider: 'anthropic', test: '', reason }])).toContain(`**${reason}**`);
});
