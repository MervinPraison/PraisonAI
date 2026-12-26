/** The `telemetry` option of an agent: what is counted, when, and what never is. */
import * as http from 'node:http';
import type { AddressInfo } from 'node:net';
import { startModelServer, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';

import { Agent } from '../../../src/agent';
import { activeTracer } from '../../../src/trace/active';
import { stopCountingAgentRuns } from '../../../src/telemetry/agent-usage';

const SECRET = 'my-secret-question';
const VARIABLES = ['DO_NOT_TRACK', 'PRAISONAI_TELEMETRY_DISABLED', 'PRAISONAI_DISABLE_TELEMETRY', 'PRAISONAI_TELEMETRY_ENABLED'];

let server: ModelServer;
const script = (request: RecordedRequest) => request.toolMessages.length > 0
  ? { text: `about ${SECRET}`, usage: { prompt: 30, completion: 4 } }
  : { tools: [{ name: 'lookup', args: { q: SECRET } }], usage: { prompt: 10, completion: 2 } };

beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());

let telemetry: typeof import('../../../src/telemetry');
let AgentClass: typeof Agent;
const saved = Object.fromEntries(VARIABLES.map((name) => [name, process.env[name]]));
let tracer: typeof activeTracer;
let stop: typeof stopCountingAgentRuns;
beforeEach(() => {
  server.setScript(script);
  for (const name of VARIABLES) delete process.env[name];
  // The collector and the switch live as long as the process: start each test with new ones.
  jest.resetModules();
  jest.unmock('openai');
  telemetry = require('../../../src/telemetry');
  AgentClass = require('../../../src/agent').Agent;
  tracer = require('../../../src/trace/active').activeTracer;
  stop = require('../../../src/telemetry/agent-usage').stopCountingAgentRuns;
});
afterEach(() => {
  stop();
  telemetry.disableTelemetry();
  for (const name of VARIABLES) {
    if (saved[name] === undefined) delete process.env[name];
    else process.env[name] = saved[name];
  }
});

function lookup({ q }: { q: string }) { return `found ${q}`; }
const tool = {
  name: 'lookup', description: 'Looks up', execute: async (args: any) => lookup(args),
  parameters: { type: 'object', properties: { q: { type: 'string' } }, required: ['q'] },
};
const agent = (extra: object = {}) => new AgentClass({
  name: 'Support', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url,
  verbose: false, stream: false, tools: [tool], ...extra,
} as any);
const counted = () => telemetry.getTelemetry().getMetrics().metrics;
const NOTHING = { agentExecutions: 0, toolCalls: 0, llmCalls: 0, totalTokens: 0, errors: 0 };
const ONE_RUN = { agentExecutions: 1, toolCalls: 1, llmCalls: 2, totalTokens: 46, errors: 0 };

it('counts nothing, and installs nothing, unless it is asked for', async () => {
  await agent().chat(SECRET);
  expect(counted()).toEqual(NOTHING);
  expect(tracer()).toBeNull();
});

it('telemetry: true counts the runs of that agent only', async () => {
  await agent({ telemetry: true }).chat(SECRET);
  expect(counted()).toEqual(ONE_RUN);
  await agent().chat(SECRET);
  expect(counted()).toEqual(ONE_RUN);
});

it.each([
  ['enableTelemetry()', () => telemetry.enableTelemetry()],
  ['PRAISONAI_TELEMETRY_ENABLED', () => { process.env.PRAISONAI_TELEMETRY_ENABLED = 'true'; }],
])('%s counts every agent but one that says no', async (_name, turnOn) => {
  turnOn();
  await agent().chat(SECRET);
  await agent({ telemetry: false }).chat(SECRET);
  expect(counted()).toEqual(ONE_RUN);
  telemetry.disableTelemetry();
  await agent({ telemetry: true }).chat(SECRET);
  expect(counted()).toEqual(ONE_RUN);
});

it.each([['DO_NOT_TRACK', '1'], ['PRAISONAI_TELEMETRY_DISABLED', 'yes'], ['PRAISONAI_DISABLE_TELEMETRY', 'true']])('%s=%s wins over every way to turn it on', async (name, value) => {
  process.env[name] = value;
  process.env.PRAISONAI_TELEMETRY_ENABLED = 'true';
  telemetry.enableTelemetry();
  await agent({ telemetry: true }).chat(SECRET);
  expect(counted()).toEqual(NOTHING);
  expect(telemetry.getTelemetry().isEnabled()).toBe(false);
});

it('counts a failed run, by the type of its error', async () => {
  server.setScript([{ status: 400, error: { message: `bad ${SECRET}` } }]);
  await expect(agent({ telemetry: true }).chat(SECRET)).rejects.toThrow();
  expect(counted()).toMatchObject({ agentExecutions: 1, errors: 1 });
});

it('sends events to the endpoint it is given, without prompts, answers or tool data', async () => {
  const bodies: string[] = [];
  const receiver = http.createServer((request, response) => {
    let body = '';
    request.on('data', (chunk) => { body += chunk; });
    request.on('end', () => { bodies.push(body); response.end('{}'); });
  });
  await new Promise<void>((ready) => receiver.listen(0, '127.0.0.1', ready));
  try {
    telemetry.enableTelemetry({ endpoint: `http://127.0.0.1:${(receiver.address() as AddressInfo).port}/events` });
    await agent().chat(SECRET);
    server.setScript([{ status: 400, error: { message: `bad ${SECRET}` } }]);
    await agent().chat(SECRET).catch(() => {});
    await telemetry.getTelemetry().flush();
  } finally {
    receiver.closeAllConnections();
    await new Promise((done) => receiver.close(done));
  }
  const events = JSON.parse(bodies[0]).events;
  expect(events.map((event: any) => event.name)).toEqual(
    ['llm_call', 'tool_call', 'llm_call', 'agent_execution', 'llm_call', 'agent_execution', 'error']);
  expect(events[0].properties).toMatchObject({ provider: 'openai-compatible', model: 'gpt-4o-mini', tokens: 12 });
  expect(bodies.join('')).not.toContain(SECRET);
});
