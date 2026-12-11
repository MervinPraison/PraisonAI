import { describe, it, expect, jest, beforeEach } from '@jest/globals';
import { BaseProvider } from '../../../src/llm/providers/base';
import type {
  GenerateTextOptions,
  GenerateTextResult,
  StreamTextOptions,
  StreamChunk,
  GenerateObjectOptions,
  GenerateObjectResult,
  Message,
  ToolDefinition,
} from '../../../src/llm/providers/types';

class TestProvider extends BaseProvider {
  readonly providerId = 'test';

  async generateText(_options: GenerateTextOptions): Promise<GenerateTextResult> {
    return { text: '', usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 }, finishReason: 'stop' };
  }

  async streamText(_options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    return {
      async *[Symbol.asyncIterator]() {
        // empty
      },
    };
  }

  async generateObject<T = any>(_options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    return { object: {} as T, usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 } };
  }

  protected formatTools(tools: ToolDefinition[]): any[] {
    return tools;
  }

  protected formatMessages(messages: Message[]): any[] {
    return messages;
  }

  public runWithRetry<T>(fn: () => Promise<T>, maxRetries?: number): Promise<T> {
    return this.withRetry(fn, maxRetries);
  }
}

const mockGenerateText = jest.fn<any>();
const mockGenerateObject = jest.fn<any>();

jest.mock('ai', () => ({
  generateText: (...args: any[]) => mockGenerateText(...args),
  generateObject: (...args: any[]) => mockGenerateObject(...args),
}));

import { AISDKBackend } from '../../../src/llm/providers/ai-sdk/backend';

describe('maxRetries: 0 is respected (not overridden by || fallback)', () => {
  beforeEach(() => {
    mockGenerateText.mockReset();
    mockGenerateObject.mockReset();
  });

  it('BaseProvider.withRetry does not retry on 429/5xx when config.maxRetries is 0', async () => {
    const provider = new TestProvider('test-model', { maxRetries: 0 });
    const fn = jest.fn<() => Promise<string>>().mockRejectedValue(
      Object.assign(new Error('Rate limited'), { status: 429 })
    );

    await expect(provider.runWithRetry(fn)).rejects.toThrow('Rate limited');
    expect(fn).toHaveBeenCalledTimes(1);
  });

  it('AISDKBackend.generateText does not retry on retryable error when config.maxRetries is 0', async () => {
    const backend = new AISDKBackend('openai/gpt-4o', { maxRetries: 0 });
    (backend as any).model = { modelId: 'gpt-4o' };

    mockGenerateText.mockRejectedValue(
      new Error('503 Service unavailable')
    );

    await expect(
      backend.generateText({
        messages: [{ role: 'user', content: 'hello' }],
      })
    ).rejects.toThrow();

    expect(mockGenerateText).toHaveBeenCalledTimes(1);
  });

  it('AISDKBackend.generateObject forwards options.maxRetries: 0 instead of config.maxRetries', async () => {
    const backend = new AISDKBackend('openai/gpt-4o', { maxRetries: 3 });
    (backend as any).model = { modelId: 'gpt-4o' };

    mockGenerateObject.mockResolvedValue({
      object: { ok: true },
      usage: { promptTokens: 1, completionTokens: 1 },
    });

    await backend.generateObject({
      messages: [{ role: 'user', content: 'hello' }],
      schema: { type: 'object', properties: { ok: { type: 'boolean' } } },
      maxRetries: 0,
    });

    expect(mockGenerateObject).toHaveBeenCalledTimes(1);
    expect((mockGenerateObject.mock.calls[0][0] as any).maxRetries).toBe(0);
  });
});
