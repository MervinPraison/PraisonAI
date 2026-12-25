import { codeMode } from '../../../src/tools/builtins/code-mode';

it('maxMemoryMb stops code that takes more memory', async () => {
  const code = 'const all = []; for (let i = 0; i < 400; i++) all.push(new Array(131072).fill(i)); return all.length;';
  expect(await codeMode({ maxMemoryMb: 1024 }).execute({ code })).toMatchObject({ success: true, output: '400' });
  expect(await codeMode({ maxMemoryMb: 32 }).execute({ code })).toMatchObject({ success: false });
}, 30000);
