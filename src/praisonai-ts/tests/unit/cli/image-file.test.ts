/** `image generate` saves the image: today's models send its bytes, not a link. */
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { runCli } from '../../helpers/run-cli';

jest.unmock('openai');

const PICTURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 1, 2, 3]);

it('image generate writes the file and does not print the bytes', async () => {
  const saved = { ...process.env };
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'image-file-'));
  const server = http.createServer((req, res) => {
    req.resume().on('end', () => {
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({ created: 1, data: [{ b64_json: PICTURE.toString('base64') }] }));
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  process.env.OPENAI_API_KEY = 'k';
  process.env.OPENAI_BASE_URL = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  try {
    const file = path.join(dir, 'fox.png');
    const { code, out } = await runCli('image', 'generate', 'a fox', '--file', file);
    expect(code).toBe(0);
    expect(fs.readFileSync(file)).toEqual(PICTURE);
    expect(out).toContain(file);
    expect(out).not.toContain('base64');
  } finally {
    process.env = saved;
    fs.rmSync(dir, { recursive: true, force: true });
    server.closeAllConnections();
    server.close();
  }
});
