/**
 * Parity tests for src/ui/a2ui.ts against praisonaiagents/ui/a2ui/__init__.py.
 */

import { describe, it, expect, afterEach } from '@jest/globals';
import {
  A2UI,
  A2UI_MIME_TYPE,
  A2UINotInstalledError,
  createA2uiPart,
  isA2uiPart,
  parseA2uiResponse,
  getSchemaManager,
  generateA2uiSystemPrompt,
  sendA2uiMessages,
  type A2UIAdapter,
} from '../../../src/ui/a2ui';

function recordingAdapter() {
  const calls: Array<[string, unknown[]]> = [];
  const adapter: A2UIAdapter = {
    createA2uiPart: (...args) => {
      calls.push(['createA2uiPart', args]);
      return { part: args[0] };
    },
    isA2uiPart: (...args) => {
      calls.push(['isA2uiPart', args]);
      return true;
    },
    parseA2uiResponse: (...args) => {
      calls.push(['parseA2uiResponse', args]);
      return ['p1'];
    },
    getSchemaManager: (...args) => {
      calls.push(['getSchemaManager', args]);
      return { manager: true };
    },
    generateA2uiSystemPrompt: (...args) => {
      calls.push(['generateA2uiSystemPrompt', args]);
      return 'PROMPT';
    },
  };
  return { adapter, calls };
}

describe('A2UI facade', () => {
  afterEach(() => A2UI.useAdapter(null));

  it('exposes the Python MIME type', () => {
    expect(A2UI_MIME_TYPE).toBe('application/json+a2ui');
  });

  it('every method that needs the SDK says so without an adapter', () => {
    expect(A2UI.hasAdapter()).toBe(false);
    const calls: Array<() => unknown> = [
      () => A2UI.parseResponse('x'),
      () => A2UI.schemaManager(),
      () => A2UI.systemPrompt('role'),
      () => parseA2uiResponse('x'),
      () => getSchemaManager(),
      () => generateA2uiSystemPrompt('role'),
    ];
    for (const call of calls) {
      expect(call).toThrow(A2UINotInstalledError);
      expect(call).toThrow('no A2UI adapter installed');
    }
    expect(() => A2UI.systemPrompt('role')).toThrow('npm install @a2ui/agent @a2ui/web_core');
  });

  it('delegates to the installed adapter and applies the Python defaults', () => {
    const { adapter, calls } = recordingAdapter();
    A2UI.useAdapter(adapter);
    expect(A2UI.hasAdapter()).toBe(true);

    expect(A2UI.createPart({ createSurface: {} })).toEqual({ part: { createSurface: {} } });
    expect(A2UI.isPart('p')).toBe(true);
    expect(A2UI.parseResponse('text')).toEqual(['p1']);
    expect(A2UI.schemaManager()).toEqual({ manager: true });
    expect(A2UI.systemPrompt('You are helpful.')).toBe('PROMPT');
    A2UI.systemPrompt('r', 'w', 'u', { version: '1.0', includeSchema: false });

    expect(calls).toEqual([
      ['createA2uiPart', [{ createSurface: {} }]],
      ['isA2uiPart', ['p']],
      ['parseA2uiResponse', ['text']],
      ['getSchemaManager', ['0.9', null, false]],
      ['generateA2uiSystemPrompt', ['You are helpful.', '', '', { version: '0.9', includeSchema: true, includeExamples: true }]],
      ['generateA2uiSystemPrompt', ['r', 'w', 'u', { version: '1.0', includeSchema: false, includeExamples: true }]],
    ]);
  });

  it('module-level functions are twins of the static methods', () => {
    const { adapter, calls } = recordingAdapter();
    A2UI.useAdapter(adapter);
    getSchemaManager('0.8', ['cat'], true);
    generateA2uiSystemPrompt('r');
    expect(calls[0]).toEqual(['getSchemaManager', ['0.8', ['cat'], true]]);
    expect(calls[1][0]).toBe('generateA2uiSystemPrompt');
  });

  it('control: removing the adapter restores the throwing behaviour', () => {
    A2UI.useAdapter(recordingAdapter().adapter);
    A2UI.useAdapter(null);
    expect(() => A2UI.parseResponse('x')).toThrow(A2UINotInstalledError);
  });

  it('makes and recognises parts without any package', () => {
    const part = createA2uiPart({ messages: [] });
    expect(part).toEqual({ data: { messages: [] }, metadata: { mimeType: A2UI_MIME_TYPE } });
    expect([isA2uiPart(part), A2UI.isPart({ text: 'x' }), A2UI.isPart(null)]).toEqual([true, false, false]);
  });

  it('load() names the packages to install, and keeps an adapter that is there', async () => {
    await expect(A2UI.load()).rejects.toThrow('npm install @a2ui/agent @a2ui/web_core');
    const { adapter } = recordingAdapter();
    A2UI.useAdapter(adapter);
    await A2UI.load();
    expect(A2UI.systemPrompt('r')).toBe('PROMPT');
  });
});

describe('sendA2uiMessages', () => {
  const messages = [{ version: 'v0.9', createSurface: { surfaceId: 's' } }];

  it.each([
    ['a list', messages],
    ['JSON text', JSON.stringify(messages)],
  ])('takes %s', async (_name, input) => {
    expect(await sendA2uiMessages.execute({ messages: input })).toEqual({
      mime_type: A2UI_MIME_TYPE, messages, a2ui_part: { messages },
    });
  });

  it('refuses anything else', async () => {
    for (const input of ['[{', [1], 7]) {
      await expect((async () => sendA2uiMessages.execute({ messages: input }))()).rejects.toThrow('Invalid arguments');
    }
  });
});
