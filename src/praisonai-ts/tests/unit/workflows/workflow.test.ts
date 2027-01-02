/**
 * Workflow Unit Tests
 */

import { describe, it, expect, jest } from '@jest/globals';
import { AgentFlow, Workflow, Task, parallel, route, loop, repeat } from '../../../src/workflows';
import { Loop } from '../../../src/workflows/loop';
import { Repeat } from '../../../src/workflows/repeat';
import { Task as TeamTask } from '../../../src/agent/types';
import { together } from '../../helpers/wait';

describe('Workflow', () => {
  describe('Basic Workflow', () => {
    it('should create workflow with name', () => {
      const workflow = new Workflow('test-workflow');
      expect(workflow.name).toBe('test-workflow');
      expect(workflow.id).toBeDefined();
    });

    it('should add steps', () => {
      const workflow = new Workflow('test')
        .step('step1', async (input) => input + 1)
        .step('step2', async (input) => input * 2);
      expect(workflow.stepCount).toBe(2);
    });

    it('should run sequential steps', async () => {
      const workflow = new Workflow<number, number>('math')
        .step('add', async (input) => input + 10)
        .step('multiply', async (input) => input * 2);

      const { output, results } = await workflow.run(5);
      expect(output).toBe(30); // (5 + 10) * 2
      expect(results.length).toBe(2);
      expect(results[0].status).toBe('completed');
      expect(results[1].status).toBe('completed');
    });

    it('should pass context between steps', async () => {
      const workflow = new Workflow<string, string>('context-test')
        .addStep({
          name: 'set-context',
          execute: async (input, context) => {
            context.set('original', input);
            return input.toUpperCase();
          },
        })
        .addStep({
          name: 'use-context',
          execute: async (input, context) => {
            const original = context.metadata.original;
            return `${input} (was: ${original})`;
          },
        });

      const { output } = await workflow.run('hello');
      expect(output).toBe('HELLO (was: hello)');
    });

    it('should access previous step results', async () => {
      const workflow = new Workflow<number, number>('result-access')
        .step('first', async (input) => input * 2)
        .addStep({
          name: 'second',
          execute: async (input, context) => {
            const firstResult = context.get<number>('first');
            return input + (firstResult || 0);
          },
        });

      const { output } = await workflow.run(5);
      expect(output).toBe(20); // 10 + 10
    });
  });

  describe('Conditional Steps', () => {
    it('should skip step when condition is false', async () => {
      const workflow = new Workflow<number, number>('conditional')
        .step('always', async (input) => input + 1)
        .addStep({
          name: 'conditional',
          condition: () => false,
          execute: async (input) => input * 100,
        })
        .step('final', async (input) => input + 1);

      const { output, results } = await workflow.run(0);
      expect(output).toBe(2); // 0 + 1 + 1 (skipped *100)
      expect(results[1].status).toBe('skipped');
    });

    it('keeps the last output when the last step is skipped', async () => {
      const skipped = { name: 'skipped', condition: () => false, execute: async () => 'never' };
      const flow = new Workflow<string, string>('last').step('first', async (input) => `${input}!`).addStep(skipped);
      expect((await flow.run('hi')).output).toBe('hi!');
      expect((await new Workflow('all').addStep(skipped).run('hi')).output).toBeUndefined();
    });

    it('should run step when condition is true', async () => {
      const workflow = new Workflow<number, number>('conditional')
        .addStep({
          name: 'conditional',
          condition: () => true,
          execute: async (input) => input * 2,
        });

      const { output } = await workflow.run(5);
      expect(output).toBe(10);
    });
  });

  describe('Error Handling', () => {
    it.each(['success', 'failure', 'timeout'] as const)('clears the step deadline after %s', async outcome => {
      jest.useFakeTimers();
      try {
        const flow = new Workflow('deadline').addStep({
          name: 'bounded',
          timeout: 10_000,
          execute: async () => {
            if (outcome === 'failure') throw new Error('immediate');
            if (outcome === 'timeout') return new Promise<string>(() => {});
            return 'complete';
          },
        });
        const running = flow.run('input');
        if (outcome === 'timeout') await jest.advanceTimersByTimeAsync(10_000);
        const { results } = await running;
        expect(results[0].status).toBe(outcome === 'success' ? 'completed' : 'failed');
        if (outcome === 'timeout') expect(results[0].error?.message).toContain('timed out');
        expect(jest.getTimerCount()).toBe(0);
      } finally {
        jest.useRealTimers();
      }
    });

    it('should stop on error by default', async () => {
      const workflow = new Workflow<number, number>('error-test')
        .step('fail', async () => { throw new Error('Test error'); })
        .step('never-runs', async (input) => input + 1);

      const { output, results } = await workflow.run(0);
      expect(output).toBeUndefined();
      expect(results.length).toBe(1);
      expect(results[0].status).toBe('failed');
    });

    it('should skip on error when configured', async () => {
      const workflow = new Workflow<number, number>('skip-error')
        .addStep({
          name: 'fail',
          onError: 'skip',
          execute: async () => { throw new Error('Test error'); },
        })
        .step('continues', async (input) => input + 1);

      const { results } = await workflow.run(0);
      expect(results[0].status).toBe('skipped');
      expect(results[1].status).toBe('completed');
    });

    it('should retry on error when configured', async () => {
      let attempts = 0;
      const workflow = new Workflow<number, number>('retry-test')
        .addStep({
          name: 'retry',
          onError: 'retry',
          maxRetries: 2,
          execute: async (input) => {
            attempts++;
            if (attempts < 3) throw new Error('Retry');
            return input + 1;
          },
        });

      const { output } = await workflow.run(0);
      expect(output).toBe(1);
      expect(attempts).toBe(3);
    });
  });

  describe('Step Duration', () => {
    it('should track step duration', async () => {
      const workflow = new Workflow<void, void>('duration-test')
        .step('slow', async () => {
          await new Promise(resolve => setTimeout(resolve, 50));
        });

      const { results } = await workflow.run();
      // Allow a small tolerance below the 50ms sleep: timer scheduling and
      // Date rounding can report a duration a millisecond or two short.
      expect(results[0].duration).toBeGreaterThanOrEqual(45);
    });
  });
});

describe('Ids of flows, steps and tasks', () => {
  it('are made at the first use, as Cloudflare Workers have no random values while a module loads', () => {
    const random = jest.spyOn(globalThis.crypto, 'randomUUID');
    try {
      const flow = new AgentFlow('at-module-level').step('one', async (x: string) => x).step('two', async (x: string) => x);
      const made = [flow, new Task({ name: 'step', execute: async () => 1 }), new Loop('step'), new Repeat('step'),
        new TeamTask({ description: 'Say hi' })];
      expect(random).not.toHaveBeenCalled();
      const ids = made.map((one) => one.id);
      expect(new Set(ids).size).toBe(made.length);
      expect(made.map((one) => one.id)).toEqual(ids);
    } finally {
      random.mockRestore();
    }
  });

  it('can still be chosen for the task of a team', () => {
    const task = new TeamTask({ id: 7, description: 'Say hi' });
    expect(task.id).toBe(7);
    task.id = 'other';
    expect(task.id).toBe('other');
  });
});

describe('Parallel Helper', () => {
  it('should run tasks in parallel', async () => {
    const results = await parallel([
      async () => 1,
      async () => 2,
      async () => 3,
    ]);
    expect(results).toEqual([1, 2, 3]);
  });

  it('should run all tasks at the same time', async () => {
    // Each waits for the others: one after the other they would never end.
    const all = together(3);
    await expect(parallel([all, all, all])).resolves.toHaveLength(3);
  });
});

describe('Route Helper', () => {
  it('should execute matching condition', async () => {
    const result = await route([
      { condition: () => false, execute: async () => 'a' },
      { condition: () => true, execute: async () => 'b' },
      { condition: () => true, execute: async () => 'c' },
    ]);
    expect(result).toBe('b');
  });

  it('should execute default when no match', async () => {
    const result = await route(
      [{ condition: () => false, execute: async () => 'a' }],
      async () => 'default'
    );
    expect(result).toBe('default');
  });

  it('should return undefined when no match and no default', async () => {
    const result = await route([
      { condition: () => false, execute: async () => 'a' },
    ]);
    expect(result).toBeUndefined();
  });
});

describe('Loop Helper', () => {
  it('should loop until condition is false', async () => {
    const results = await loop(
      async (i) => i,
      (result, i) => i < 3
    );
    expect(results).toEqual([0, 1, 2, 3]);
  });

  it('should respect max iterations', async () => {
    const results = await loop(
      async (i) => i,
      () => true,
      5
    );
    expect(results.length).toBe(5);
  });
});

describe('Repeat Helper', () => {
  it('should repeat N times', async () => {
    const results = await repeat(async (i) => i * 2, 4);
    expect(results).toEqual([0, 2, 4, 6]);
  });
});

describe('Task with an async quality check', () => {
  const checked = (qualityCheck: (output: any) => Promise<boolean>, execute: () => number) =>
    new Task({ name: 'draft', execute, execution: { rerun: true, maxRerunAttempts: 3, qualityCheck } });

  it('reruns until the check resolves to true', async () => {
    let n = 0;
    const { output } = await new AgentFlow({ steps: [checked(async (draft) => draft >= 3, () => ++n)] }).run('x');
    expect([output, n]).toEqual([3, 3]);
  });

  it('fails the step when the check rejects', async () => {
    const task = checked(async () => { throw new Error('no judge'); }, () => 1);
    const ended = await task.run('x', { metadata: {} } as any);
    expect([ended.status, ended.error?.message]).toEqual(['failed', 'no judge']);
  });

  it('does not run the step again when the run is cancelled during the check', async () => {
    const stop = new AbortController();
    let n = 0;
    const task = checked(async () => { stop.abort(); return false; }, () => ++n);
    const context: any = { metadata: {}, signal: stop.signal };
    const ended = await task.run('x', context);
    expect([ended.status, n]).toEqual(['failed', 1]);
  });
});
