/**
 * Reads the log of the phone from stdin until App.js says that it is done.
 *
 *   adb logcat -s ReactNativeJS | node read-log.mjs [seconds to wait]
 *
 * Ends with code 1 when a check failed, when one did not run, when the app
 * crashed, and when no end came in time.
 */
import { createInterface } from 'node:readline';

/** What App.js has to run. Its own count cannot show a check that is gone. */
const CHECKS = ['answer', 'memory', 'stream-whole', 'tool', 'plain-function-tool', 'typed', 'cancel', 'time-limit', 'knowledge', 'claude', 'gemini', 'uuid'];

const seconds = Number(process.argv[2] ?? 300);
const result = new Map();
const problems = [];

function end(problem) {
  if (problem) problems.push(problem);
  for (const name of CHECKS) {
    if (result.get(name) !== 'ok') problems.push(`${name}: ${result.has(name) ? 'failed' : 'did not run'}`);
  }
  console.log(problems.length ? `\nNot good:\n  ${problems.join('\n  ')}` : `\nAll ${CHECKS.length} checks are good.`);
  process.exit(problems.length ? 1 : 0);
}

setTimeout(() => end(`no end after ${seconds} seconds`), seconds * 1000);

createInterface({ input: process.stdin })
  .on('line', (line) => {
    console.log(line);
    const [, kind, rest = ''] = /PRAISON_CHECK (ok|fail|done) ([\w-]+)/.exec(line) ?? [];
    if (kind === 'done') end(rest === '0' ? undefined : `the app counted failures: ${rest}`);
    // A name that failed once stays failed.
    if (kind === 'fail' || (kind === 'ok' && !result.has(rest))) result.set(rest, kind);
    if (/Process: com\.praisontest\b/.test(line)) {
      problems.push('the app crashed');
      // The rest of the crash report follows in the same moment.
      setTimeout(end, 1000);
    }
  })
  .on('close', () => end('the log stopped before the app was done'));
