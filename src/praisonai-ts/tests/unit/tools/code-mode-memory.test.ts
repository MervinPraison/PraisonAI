import { codeMode } from '../../../src/tools/builtins/code-mode';

const take = (condition: string) =>
  `const all = []; for (let i = 0; ${condition}; i++) all.push(new Array(131072).fill(i)); return all.length;`;

it('maxMemoryMb stops code that takes more memory', async () => {
  expect(await codeMode({ maxMemoryMb: 1024 }).execute({ code: take('i < 400') })).toMatchObject({ success: true, output: '400' });
  // V8 looks at the limit when it collects garbage, so code that ends just then can still finish.
  expect(await codeMode({ maxMemoryMb: 32 }).execute({ code: take('true') })).toMatchObject({
    success: false,
    error: expect.not.stringMatching(/timeout/i),
  });
}, 30000);
