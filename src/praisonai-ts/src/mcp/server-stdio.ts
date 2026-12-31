/** The stdio side of `MCPServer`, loaded when one is started. */
import { Writable } from 'stream';
import type { Server } from '@modelcontextprotocol/sdk/server/index.js';

/**
 * Serve one client over stdin and stdout. stdout carries only the protocol:
 * whatever a tool or an agent prints goes to stderr until the server stops.
 * It stops by itself, after the calls that still run, when the client closes stdin.
 */
export async function startStdioHost(
  createSession: (onClose: () => void) => Promise<Server>,
): Promise<{ close(): Promise<void> }> {
  const { StdioServerTransport } = await import('@modelcontextprotocol/sdk/server/stdio.js');
  const { stdin, stdout, stderr } = process;
  const write = stdout.write;
  const protocol = await createSession(() => {
    stdin.off('end', onEnd);
    stdout.write = write;
  });

  const running = new Set<Promise<unknown>>();
  const answer = protocol.fallbackRequestHandler!;
  protocol.fallbackRequestHandler = (request, extra) => {
    const call = answer(request, extra);
    running.add(call);
    const done = () => { running.delete(call); };
    call.then(done, done);
    return call;
  };

  const messages = new Writable({
    write: (chunk, encoding, callback) => { write.call(stdout, chunk, encoding, callback); },
  });
  stdout.write = ((...args: Parameters<typeof write>) => stderr.write(...args)) as typeof write;

  async function finish() {
    while (running.size > 0) await Promise.allSettled(running);
    await new Promise(resolve => setImmediate(resolve)); // the last answer is written first
    await protocol.close();
  }
  function onEnd() {
    finish().catch((error) => console.error('The MCP server did not stop cleanly:', error));
  }
  stdin.once('end', onEnd);
  await protocol.connect(new StdioServerTransport(stdin, messages));
  return protocol;
}
