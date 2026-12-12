// PraisonAI TypeScript SDK adapter (npm `praisonai`). Mirrors adapters/ad_praisonai.py.
'use strict';
const MODEL = 'gpt-4o-mini';
const m = {};

exports.IMPORT = "require('praisonai')";

exports.doImport = () => {
  const p = require('praisonai');
  Object.assign(m, { Agent: p.Agent, AgentTeam: p.AgentTeam, tool: p.tool });
};

let weather;
function tools() {
  weather = weather || m.tool({
    name: 'get_weather',
    description: 'Get the current weather for a city.',
    parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    execute: ({ city }) => `Sunny, 21 C in ${city}`,
  });
  return [weather];
}

// The worker sets OPENAI_BASE_URL / OPENAI_API_KEY before anything is imported.
exports.makeAgent = (instructions, withTools = false) =>
  new m.Agent({ instructions, model: MODEL, verbose: false, stream: false,
                ...(withTools ? { tools: tools() } : {}) });

exports.task = async (agent, prompt) => {
  await agent.clearHistory(false); // independent task: no carried-over history
  return agent.chat(prompt);
};

exports.newConversation = async (agent) => { await agent.clearHistory(false); return null; };
exports.chat = async (agent, state, prompt) => { await agent.chat(prompt); return state; };

function team(instructions, prompt, nAgents) {
  const agents = Array.from({ length: nAgents }, (_, i) =>
    new m.Agent({ name: `agent${i}`, instructions, model: MODEL, verbose: false, stream: false }));
  const tasks = [0, 1, 2].map((i) => `Step ${i + 1}: ${prompt}`);
  return new m.AgentTeam({ agents, tasks, process: 'sequential', verbose: false });
}

const last = (out) => (Array.isArray(out) ? out[out.length - 1] : out);

// One agent, three sequential tasks (AgentTeam), like the Python adapter.
exports.multistep = async (instructions, prompt) => last(await team(instructions, prompt, 1).start());
// Three agents in a sequential pipeline (AgentTeam).
exports.multiagent = async (instructions, prompt) => last(await team(instructions, prompt, 3).start());
