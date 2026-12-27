/**
 * A test that compares a clock with a second, or listens on a port of its own choice, is red on a slow or shared
 * machine while nothing is wrong. Wait for the event with `tests/helpers/wait.ts`; where time is the subject, compare
 * with what would happen without the promise. `port: 0` gives a free port.
 */
import * as fs from 'fs';
import * as path from 'path';

const TESTS = path.resolve(__dirname, '..');
const CLOCK = /Date\.now\(\)|performance\.now\(\)|elapsed|took|duration|Ms/;

const usesShortLimit = (line: string) => CLOCK.test(line)
  && [...line.matchAll(/toBeLessThan(?:OrEqual)?\(([\d_.]+)\)/g)].some(([, limit]) => Number(limit.replace(/_/g, '')) < 2000);
const usesFixedPort = (line: string) => /^[^'"`]*(\.listen\(|\bserve\(\{ port: )[1-9]|'--port', '[1-9]/.test(line);

const linesWhere = (isWrong: (line: string) => boolean) => (fs.readdirSync(TESTS, { recursive: true }) as string[])
  .filter((file) => /\.[cm]?[jt]s$/.test(file) && !file.startsWith('live') && path.join(TESTS, file) !== __filename)
  .flatMap((file) => fs.readFileSync(path.join(TESTS, file), 'utf8').split('\n')
    .flatMap((line, i) => (isWrong(line) ? [`${file}:${i + 1}`] : [])));

it('no test needs a machine that is fast', () => {
  expect(linesWhere(usesShortLimit)).toEqual([]);
});

it('no test server needs a port that is free by chance', () => {
  expect(linesWhere(usesFixedPort)).toEqual([]);
});

it.each([
  ['expect(Date.now() - start).toBeLessThan(1000);', true],
  ['expect(performance.now() - start).toBeLessThanOrEqual(1_500);', true],
  ['expect(result.exitMs).toBeLessThan(900);', true],
  ['expect(elapsed).toBeLessThan(10_000);', false],
  ['expect(answers.length).toBeLessThan(12);', false],
])('the first rule reads %s', (line, wrong) => {
  expect(usesShortLimit(line)).toBe(wrong);
});

it.each([
  ['server.listen(8080);', true],
  ['await app.serve({ port: 19080 });', true],
  ["await runCli('serve', '--port', '8000');", true],
  ["server.listen(0, '127.0.0.1', done);", false],
  ["expect(isListening('server.listen(3000);')).toBe(true);", false],
])('the second rule reads %s', (line, wrong) => {
  expect(usesFixedPort(line)).toBe(wrong);
});
