import { AudioAgent } from '../../../src/agent/audio';
import { allowModelRequests, ModelRequestBlocked } from '../../../src/model-harness/guard';

describe('allowModelRequests(false) and AudioAgent', () => {
  afterEach(() => {
    allowModelRequests(true);
    jest.restoreAllMocks();
  });

  it.each<[string, () => Promise<unknown>]>([
    ['speak', () => new AudioAgent({ verbose: false }).speak('hi')],
    ['transcribe', () => new AudioAgent({ verbose: false }).transcribe(Buffer.from('abcd'))],
  ])('blocks %s before the request', async (_name, call) => {
    const request = jest.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'));
    allowModelRequests(false);
    await expect(call()).rejects.toBeInstanceOf(ModelRequestBlocked);
    expect(request).not.toHaveBeenCalled();
  });
});
