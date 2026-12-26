/** The SSE client on Node versions without a built-in EventSource. */
import * as http from 'http';
import type { AddressInfo } from 'net';
import { SSETransport } from '../../src/mcp/transports';

it('connects with the installed eventsource package and sends the key', async () => {
  let authorization: string | undefined;
  const server = http.createServer((req, res) => {
    authorization = req.headers.authorization;
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    res.write('data: {"id":1}\n\n');
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const transport = new SSETransport(`http://127.0.0.1:${(server.address() as AddressInfo).port}/sse`, 'k');
  try {
    await transport.connect();
    expect(transport.isConnected()).toBe(true);
    expect(authorization).toBe('Bearer k');
  } finally {
    await transport.disconnect();
    server.closeAllConnections();
    server.close();
  }
});
