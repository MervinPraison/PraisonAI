// Direct-provider floor for Node: the raw `openai` npm SDK, no framework.
// Mirrors adapters/ad_openai_direct.py so #10 and #15 have a same-language reference.
'use strict';
const MODEL = 'gpt-4o-mini';
const m = {};

exports.IMPORT = "require('openai')";
exports.UNSUPPORTED = {
  multistep: 'no framework: a direct SDK has no workflow construct',
  multiagent: 'no framework: a direct SDK has no multi-agent construct',
};

const TOOLS = [{ type: 'function', function: {
  name: 'get_weather', description: 'Get the current weather for a city.',
  parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } } }];

exports.doImport = () => { m.OpenAI = require('openai').OpenAI; };

exports.makeAgent = (instructions, withTools = false) => ({
  client: new m.OpenAI({ baseURL: process.env.OPENAI_BASE_URL, apiKey: 'sk-bench' }),
  instructions, tools: withTools ? TOOLS : null,
});

async function loop(agent, messages) {
  const kw = agent.tools ? { tools: agent.tools } : {};
  for (;;) {
    const r = await agent.client.chat.completions.create({ model: MODEL, messages, ...kw });
    const msg = r.choices[0].message;
    if (!msg.tool_calls || !msg.tool_calls.length) return msg.content;
    messages.push(msg);
    for (const c of msg.tool_calls) {
      const { city } = JSON.parse(c.function.arguments);
      messages.push({ role: 'tool', tool_call_id: c.id, content: `Sunny, 21 C in ${city}` });
    }
  }
}

const msgs = (agent, prompt) => [{ role: 'system', content: agent.instructions }, { role: 'user', content: prompt }];
exports.task = (agent, prompt) => loop(agent, msgs(agent, prompt));
exports.newConversation = (agent) => [{ role: 'system', content: agent.instructions }];
exports.chat = async (agent, state, prompt) => {
  state.push({ role: 'user', content: prompt });
  const out = await loop(agent, state);
  state.push({ role: 'assistant', content: out });
  return state;
};
