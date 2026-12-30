import { codeMode } from '../../../src/tools/builtins/code-mode';

/**
 * Keeps 400 MB in use and goes on working for a while: V8 looks at the limit when it collects garbage, so code that
 * ends right after it took the memory can still finish.
 */
const code = `const all = [];
for (let i = 0; i < 400; i++) all.push(new Array(131072).fill(i));
let garbage;
for (let i = 0; i < 2000; i++) garbage = new Array(131072).fill(all[i % 400][0]);
return all.length + garbage.length - 131072;`;

it('maxMemoryMb stops code that takes more memory', async () => {
  expect(await codeMode({ maxMemoryMb: 1024 }).execute({ code })).toMatchObject({ success: true, output: '400' });
  expect(await codeMode({ maxMemoryMb: 32 }).execute({ code })).toMatchObject({
    success: false,
    error: expect.not.stringMatching(/timeout/i),
  });
}, 60000);
