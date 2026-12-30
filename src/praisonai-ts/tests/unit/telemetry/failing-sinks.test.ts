import { TelemetryIntegration, type TelemetryRecord } from '../../../src/telemetry/integration';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';

let logged: jest.SpyInstance;
beforeEach(() => { logged = jest.spyOn(console, 'error').mockImplementation(() => undefined); });
afterEach(() => { logged.mockRestore(); });

it('a sink that throws, or returns no promise, neither ends the program nor keeps records from the others', async () => {
  const received: TelemetryRecord[] = [];
  const sink = (send: (records: TelemetryRecord[]) => unknown) => ({ name: 'own', type: 'custom', send }) as any;
  const telemetry = new TelemetryIntegration({
    bufferSize: 1, flushInterval: 0,
    sinks: [sink(() => { throw new Error('no network'); }), sink((records) => { received.push(...records); })],
  });
  telemetry.event('started');
  await reportUnhandledRejections();
  expect(received.map(({ name }) => name)).toEqual(['started']);
  await expect(telemetry.close()).resolves.toBeUndefined();
});

it('a sink that fails is logged once, and again when it had worked in between', async () => {
  const send = jest.fn().mockRejectedValue(new Error('no network, api_key=hunter2'));
  const telemetry = new TelemetryIntegration({ flushInterval: 0, sinks: [{ name: 'own', type: 'custom', send }] });
  const flush = () => { telemetry.event('step'); return telemetry.flush(); };
  await flush();
  await flush();
  expect(logged).toHaveBeenCalledTimes(1);
  const line = logged.mock.calls[0].map(String).join(' ');
  expect(line).toMatch(/"own".*no network/);
  expect(line).not.toContain('hunter2');
  send.mockResolvedValueOnce(undefined);
  await flush();
  await flush();
  expect(logged).toHaveBeenCalledTimes(2);
});
