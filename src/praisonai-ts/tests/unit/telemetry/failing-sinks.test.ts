import { TelemetryIntegration, type TelemetryRecord } from '../../../src/telemetry/integration';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';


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
