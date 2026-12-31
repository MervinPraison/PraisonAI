/** The model is offered the computer tools under their own names. */
import { startModelServer } from '../../helpers/http-model-server';
import { createComputerUse } from '../../../src/integrations/computer-use';
import { Agent } from '../../../src/agent/simple';

it('Object.values(getTools()) keeps every tool name', async () => {
  const server = await startModelServer(() => ({ text: 'ok' }));
  try {
    const tools = createComputerUse({ requireApproval: true }).getTools();
    const agent = new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, stream: false,
      tools: Object.values(tools),
    });
    await agent.chat('hi');
    expect(server.requests[0].toolNames).toEqual(Object.keys(tools));
  } finally {
    await server.close();
  }
});
