// A stdio MCP server made with this SDK. Its tool prints to stdout, which must not disturb the protocol.
const { MCPServer } = require('../../../src/mcp/server');

const server = new MCPServer({
  name: 'local',
  logging: true,
  tools: [{
    name: 'shout', description: 'Upper case',
    inputSchema: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] },
    handler: async ({ text }) => {
      console.log('printed by a tool');
      process.stdout.write('written by a tool\n');
      await new Promise(resolve => setTimeout(resolve, 20));
      return text.toUpperCase();
    },
  }],
});
server.start(process.argv.includes('--port') ? { port: 0, stdio: true } : undefined);
