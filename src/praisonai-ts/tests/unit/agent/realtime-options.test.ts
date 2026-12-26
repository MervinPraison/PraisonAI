/** RealtimeAgent settings and callbacks over a real local WebSocket. */
import { RealtimeAgent, type RealtimeAgentConfig } from '../../../src/agent/realtime';
import { startMinimalWsServer, type MinimalWsServer } from '../../helpers/minimal-ws-server';

let server: MinimalWsServer;
let agent: RealtimeAgent | undefined;
beforeEach(async () => { server = await startMinimalWsServer(); });
afterEach(async () => { await agent?.disconnect(); await server.close(); jest.restoreAllMocks(); });

const until = async (done: () => boolean) => {
  for (let i = 0; i < 200 && !done(); i++) await new Promise((resolve) => setTimeout(resolve, 10));
  expect(done()).toBe(true);
};
async function connect(config: RealtimeAgentConfig) {
  agent = new RealtimeAgent({ verbose: false, apiKey: 'k', url: server.url, ...config });
  await agent.connect();
  const connection = await server.nextConnection();
  await until(() => connection.received.length > 0);
  return { connection, session: connection.received[0].session };
}

it('writes instead of speaking when asked, with a limit', async () => {
  const { session } = await connect({ realtime: { modalities: ['text'], maxResponseOutputTokens: 200, voice: 'cedar' } });
  expect(session).toMatchObject({ output_modalities: ['text'], max_output_tokens: 200, audio: { output: { voice: 'cedar' } } });
  await agent!.disconnect();
  const old = await connect({ model: 'gpt-4o-realtime-preview', realtime: { modalities: ['text'], maxResponseOutputTokens: 200 } });
  expect(old.session).toMatchObject({ modalities: ['text'], max_response_output_tokens: 200 });
});

it('onMessage gets the words that are spoken, and onError a failed answer', async () => {
  const { connection } = await connect({});
  const texts: string[] = [];
  const errors: string[] = [];
  agent!.onMessage((text) => texts.push(text));
  agent!.onError((error) => errors.push(error.message));
  connection.send({ type: 'response.output_audio_transcript.delta', delta: 'Hello' });
  connection.send({ type: 'response.done', response: { status: 'failed', status_details: { error: { code: 'insufficient_quota' } } } });
  await until(() => errors.length > 0);
  expect(texts).toEqual(['Hello']);
  expect(errors).toEqual(['Realtime response failed: insufficient_quota']);
});

it('closes the session after the timeout and says so', async () => {
  await connect({ realtime: { timeout: 0.08 } });
  const errors: string[] = [];
  agent!.onError((error) => errors.push(error.message));
  await until(() => !agent!.isConnected());
  expect(errors[0]).toContain('closed after 0.08 s');
});

it('replaces a voice that realtime models do not have, and says so', () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  const settings = (new RealtimeAgent({ verbose: false, realtime: { voice: 'nova' } }) as any).sessionPayload();
  expect(settings.audio.output.voice).toBe('alloy');
  expect(warn.mock.calls.join()).toContain("do not have the voice 'nova'");
});
