import { startModelServer } from '../../helpers/http-model-server';
import { Agent, AgentTeam } from '../../../src/index';

it('a team or agent subclass can have its own run(), active and runTool()', async () => {
  const server = await startModelServer(() => ({ text: 'done' }));
  class Crew extends AgentTeam {
    active = 'mine';
    hasRun = 'mine';
    linked = 'mine';
    run() { return this.start(); }
  }
  class Helper extends Agent {
    runTool() { return 'mine'; }
  }
  try {
    const helper = new Helper({ instructions: 'Help.', llm: 'gpt-6-luna', apiKey: 'test', baseURL: server.url, verbose: false });
    const crew = new Crew({ agents: [helper], tasks: ['go'], verbose: false });
    expect(await crew.run()).toEqual(['done']);
    expect(await crew.run()).toEqual(['done']);
    expect([crew.active, crew.hasRun, crew.linked, helper.runTool()]).toEqual(['mine', 'mine', 'mine', 'mine']);
  } finally {
    await server.close();
  }
});
