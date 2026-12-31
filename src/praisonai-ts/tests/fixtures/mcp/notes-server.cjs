/** A local MCP server made with the official SDK: tools, a resource and a prompt. */
const { McpServer } = require('@modelcontextprotocol/sdk/server/mcp.js');
const { StdioServerTransport } = require('@modelcontextprotocol/sdk/server/stdio.js');
const { z } = require('zod');
const server = new McpServer({ name: 'notes', version: '1.0.0' });
const text = value => ({ content: [{ type: 'text', text: String(value) }] });
server.registerTool('whoami', {}, async () => text(JSON.stringify({ pid: process.pid, cwd: process.cwd(), args: process.argv.slice(2), env: process.env })));
server.registerTool('crash', {}, async () => process.exit(1));
server.registerTool('erase', { inputSchema: { id: z.string() }, annotations: { destructiveHint: true } }, async ({ id }) => text(`erased ${id}`));
server.registerResource('today', 'notes://today', { mimeType: 'text/plain' }, async uri => ({ contents: [{ uri: uri.href, text: 'Buy milk' }] }));
server.registerPrompt('review', { argsSchema: { topic: z.string() } }, ({ topic }) => ({ messages: [{ role: 'user', content: { type: 'text', text: `Review ${topic}` } }] }));
server.connect(new StdioServerTransport());
