/** A timeout longer than one timer can wait must mean "wait long", not "give up after 1 ms". */
import { describe, expect, it, jest } from '@jest/globals';
import { EventEmitterPubSub } from '../../../src/events';
import { HooksManager } from '../../../src/hooks/manager';
import { createTimeoutMiddleware as aiSdkTimeout } from '../../../src/llm/providers/ai-sdk/middleware';
import { createTimeoutMiddleware as toolTimeout } from '../../../src/tools/registry/middleware';
import { MCPSession } from '../../../src/mcp/session';
import { SubagentTool } from '../../../src/tools/subagent';
import { TelemetryCollector } from '../../../src/telemetry';
import { executeWithToolConfig, resolveToolConfig } from '../../../src/agent/features/tool-config';
import { timerDelay } from '../../../src/utils/timers';

const DAYS_30 = 30 * 24 * 60 * 60 * 1000;
const slow = <T>(value: T) => new Promise<T>(resolve => setTimeout(() => resolve(value), 40));

describe('timeouts over 24.8 days', () => {
  it.each([DAYS_30, Infinity])('%d ms does not fire early', async ms => {
    const hooks = new HooksManager({ timeout: ms } as any);
    hooks.register('pre_run_command' as any, () => slow('changed') as any);
    expect((await hooks.execute('pre_run_command' as any, 'original')).modifiedContext).toBe('changed');

    const pubsub = new EventEmitterPubSub();
    const waiting = pubsub.waitFor('topic', ms);
    setTimeout(() => void pubsub.publish('topic', { type: 'x', data: 1 } as any), 40);
    await expect(waiting).resolves.toBeDefined();

    await expect(toolTimeout(ms)({}, {} as any, () => slow('tool') as any)).resolves.toBe('tool');

    const params = await aiSdkTimeout(ms).transformParams!({ params: {} } as any) as any;
    await slow(0);
    expect(params.abortSignal.aborted).toBe(false);
    clearTimeout(params.abortSignal.__timeoutId);

    const session = new MCPSession({ timeout: ms });
    await session.initialize();
    await slow(0);
    expect(session.getInfo().state).toBe('active');
    session.suspend();

    const subagent = new SubagentTool({ chat: () => slow('sub') } as any, { name: 's', timeout: ms } as any);
    await expect(subagent.execute({ input: 'x' })).resolves.toBe('sub');

    const config = resolveToolConfig({ timeout: DAYS_30 / 1000 } as any)!;
    await expect(executeWithToolConfig(config, 't', () => slow('cfg'))).resolves.toBe('cfg');

    const collector = new TelemetryCollector({ enabled: true, flushInterval: ms });
    const flush = jest.spyOn(collector, 'flush');
    await slow(0);
    expect(flush).not.toHaveBeenCalled();
    collector.disable();
  });

  it('leaves ordinary delays alone', () => {
    expect([0, 1.5, 1000, 2 ** 31 - 1].map(timerDelay)).toEqual([0, 1.5, 1000, 2 ** 31 - 1]);
    expect([2 ** 31, Infinity].map(timerDelay)).toEqual([2 ** 31 - 1, 2 ** 31 - 1]);
  });
});
