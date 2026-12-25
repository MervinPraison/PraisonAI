/**
 * `toolsRunOn: 'local'` and `'docker'` name the compute places, also in a
 * program that never imported `praisonai/compute`: from `praisonai/core`,
 * `praisonai/mobile`, or a bundle that dropped the unused exports.
 */
import { Agent } from '../../../src/agent/simple';

type Place = {
  placeName: string;
  setCommand(tool: string, command: string): void;
  runTool(tool: string, args: Record<string, unknown>, local: () => Promise<unknown>): Promise<unknown>;
  shutdown(): Promise<void>;
};

const placeOf = (toolsRunOn: string) =>
  new Agent({ instructions: 'x', verbose: false, toolsRunOn }).getToolPlace() as unknown as Place;

describe('a place chosen by name, without importing compute', () => {
  it('runs the command a tool was given', async () => {
    const place = placeOf('local');
    place.setCommand('greet', 'echo hello-{{who}}');
    expect(String(await place.runTool('greet', { who: 'world' }, async () => 'HOST')).trim()).toBe('hello-world');
    await place.shutdown();
  });

  it('runs a tool without a command in this process', async () => {
    expect(await placeOf('local').runTool('greet', {}, async () => 'HOST')).toBe('HOST');
  });

  it('keeps one place, so the host warning comes once and a sandbox is started once', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const place = placeOf('docker');
      expect(place.placeName).toBe('docker');
      await place.runTool('greet', {}, async () => 'HOST');
      await place.runTool('greet', {}, async () => 'HOST');
      expect(warn.mock.calls.filter(([text]) => /HOST/.test(String(text)))).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
  });
});
