/**
 * Events System Unit Tests
 */

import { EventEmitter } from 'events';
import { EventEmitterPubSub, AgentEventBus, AgentEvents, createEventBus, createPubSub, type Event } from '../../../src/events';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';

describe('EventEmitterPubSub', () => {
  let pubsub: EventEmitterPubSub;

  beforeEach(() => {
    pubsub = new EventEmitterPubSub();
  });

  afterEach(async () => {
    await pubsub.close();
  });

  it('should publish and subscribe to events', async () => {
    const received: any[] = [];
    
    await pubsub.subscribe('test-topic', (event) => {
      received.push(event);
    });

    await pubsub.publish('test-topic', { message: 'hello' });
    
    expect(received.length).toBe(1);
    expect(received[0].data.message).toBe('hello');
    expect(received[0].topic).toBe('test-topic');
    expect(received[0].id).toBeDefined();
    expect(received[0].createdAt).toBeInstanceOf(Date);
  });

  it('should support multiple subscribers', async () => {
    let count = 0;
    
    await pubsub.subscribe('topic', () => { count++; });
    await pubsub.subscribe('topic', () => { count++; });
    
    await pubsub.publish('topic', {});
    
    expect(count).toBe(2);
  });

  it('should unsubscribe handlers', async () => {
    let count = 0;
    const handler = () => { count++; };
    
    await pubsub.subscribe('topic', handler);
    await pubsub.publish('topic', {});
    expect(count).toBe(1);
    
    await pubsub.unsubscribe('topic', handler);
    await pubsub.publish('topic', {});
    expect(count).toBe(1); // Should not increment
  });

  it('closes only listeners owned by one pubsub on a shared emitter', async () => {
    const emitter = new EventEmitter();
    const sibling = new EventEmitterPubSub(emitter);
    const owner = new EventEmitterPubSub(emitter);
    const listener = jest.fn();
    emitter.on('topic', listener);
    await sibling.subscribe('topic', listener);
    await owner.subscribe('topic', listener);
    await owner.close();
    await sibling.publish('topic', {});
    expect(listener).toHaveBeenCalledTimes(2);
    await sibling.close();
    expect(emitter.listeners('topic')).toEqual([listener]);
  });

  it('treats repeated subscriptions with the same handler as one registration', async () => {
    const listener = jest.fn();
    await pubsub.subscribe('topic', listener);
    await pubsub.subscribe('topic', listener);
    await pubsub.publish('topic', {});
    expect(listener).toHaveBeenCalledTimes(1);
    await pubsub.unsubscribe('topic', listener);
    await pubsub.publish('topic', {});
    expect(listener).toHaveBeenCalledTimes(1);
  });

  it('can retry a subscription after newListener throws', async () => {
    const emitter = new EventEmitter();
    const owner = new EventEmitterPubSub(emitter);
    const handler = jest.fn();
    emitter.once('newListener', () => { throw new Error('registration failed'); });

    await expect(owner.subscribe('topic', handler)).rejects.toThrow('registration failed');
    await owner.subscribe('topic', handler);
    await owner.publish('topic', {});

    expect(handler).toHaveBeenCalledTimes(1);
    await owner.close();
  });

  it('keeps a replacement subscribed by a removeListener hook', async () => {
    const emitter = new EventEmitter();
    const owner = new EventEmitterPubSub(emitter);
    const handler = jest.fn();
    await owner.subscribe('topic', handler);
    emitter.once('removeListener', () => { void owner.subscribe('topic', handler); });

    await owner.unsubscribe('topic', handler);
    await owner.publish('topic', {});

    expect(handler).toHaveBeenCalledTimes(1);
    await owner.close();
  });

  it('cleans up a subscription closed by newListener during registration', async () => {
    const emitter = new EventEmitter();
    const owner = new EventEmitterPubSub(emitter);
    emitter.once('newListener', () => { void owner.close(); });

    await owner.subscribe('topic', jest.fn());

    expect(emitter.listenerCount('topic')).toBe(0);
  });

  it('cleans up a wait closed by newListener without scheduling a timer', async () => {
    const emitter = new EventEmitter();
    const owner = new EventEmitterPubSub(emitter);
    emitter.once('newListener', () => { void owner.close(); });
    jest.useFakeTimers();
    try {
      await expect(owner.waitFor('topic', 1_000)).rejects.toThrow('closed');
      expect(emitter.listenerCount('topic')).toBe(0);
      expect(jest.getTimerCount()).toBe(0);
    } finally {
      jest.useRealTimers();
    }
  });

  it('preserves the emitter receiver and acknowledgement callback', async () => {
    const emitter = new EventEmitter();
    const owner = new EventEmitterPubSub(emitter);
    const ack = jest.fn(async () => {});
    const subscriber = jest.fn(function (this: EventEmitter, event: Event, acknowledge?: () => Promise<void>) {
      return acknowledge?.();
    });
    const event = { id: 'event-1', topic: 'next', data: {}, createdAt: new Date() };
    await owner.subscribe('next', subscriber);

    emitter.emit('next', event, ack);

    expect(subscriber.mock.contexts).toEqual([emitter]);
    expect(subscriber).toHaveBeenCalledWith(event, ack);
    expect(ack).toHaveBeenCalledTimes(1);
  });

  it('settles only its own waiters when closing a shared emitter', async () => {
    const emitter = new EventEmitter();
    const owner = new EventEmitterPubSub(emitter);
    const sibling = new EventEmitterPubSub(emitter);
    const abandoned = owner.waitFor('next', 1_000).catch((error: Error) => error.message);
    const pending = sibling.waitFor('next', 1_000);

    await owner.close();
    await expect(abandoned).resolves.toMatch('closed');

    await sibling.publish('next', 'ready');
    await expect(pending).resolves.toMatchObject({ data: 'ready' });
    expect(emitter.listenerCount('next')).toBe(0);
  });

  it('publishes to a topic named error like to any other', async () => {
    const pubsub = createPubSub();
    await expect(pubsub.publish('error', { reason: 'x' })).resolves.toBeUndefined();
    const seen: Event[] = [];
    await pubsub.subscribe('error', (event) => { seen.push(event); });
    await pubsub.publish('error', { reason: 'y' });
    expect(seen.map(({ data }) => data)).toEqual([{ reason: 'y' }]);
  });

  it('should include metadata in events', async () => {
    let receivedEvent: any;
    
    await pubsub.subscribe('topic', (event) => {
      receivedEvent = event;
    });

    await pubsub.publish('topic', { data: 'test' }, { source: 'unit-test' });
    
    expect(receivedEvent.metadata?.source).toBe('unit-test');
  });

  it('should wait for specific event with timeout', async () => {
    const promise = pubsub.waitFor('delayed-topic', 1000);
    
    setTimeout(() => {
      pubsub.publish('delayed-topic', { value: 42 });
    }, 50);

    const event = await promise;
    expect(event.data.value).toBe(42);
  });

  it('should timeout when waiting for event', async () => {
    await expect(pubsub.waitFor('never-topic', 50)).rejects.toThrow('Timeout');
  });

  it('should close and remove all listeners', async () => {
    let count = 0;
    await pubsub.subscribe('topic', () => { count++; });
    
    await pubsub.close();
    
    // After close, publishing should not trigger handlers
    const emitter = pubsub.getEmitter();
    expect(emitter.listenerCount('topic')).toBe(0);
  });
});

describe('AgentEventBus', () => {
  let bus: AgentEventBus;

  beforeEach(() => {
    bus = new AgentEventBus('agent-1');
  });

  afterEach(async () => {
    await bus.close();
  });

  it('should emit and receive agent events', async () => {
    let received: any;
    
    await bus.on('message', (data) => {
      received = data;
    });

    await bus.emit('message', { text: 'Hello' });
    
    expect(received.text).toBe('Hello');
  });

  it('should broadcast to all agents', async () => {
    const bus2 = new AgentEventBus('agent-2');
    let received: any;
    let sourceAgent: string | undefined;

    // Both buses share the same underlying pubsub for this test
    const sharedPubSub = createPubSub();
    const busA = new AgentEventBus('agent-A', sharedPubSub);
    const busB = new AgentEventBus('agent-B', sharedPubSub);

    await busB.onBroadcast('announcement', (data, source) => {
      received = data;
      sourceAgent = source;
    });

    await busA.broadcast('announcement', { info: 'Important!' });

    expect(received.info).toBe('Important!');
    expect(sourceAgent).toBe('agent-A');

    await busA.close();
    await busB.close();
    await bus2.close();
  });

  it('should send message to specific agent', async () => {
    const sharedPubSub = createPubSub();
    const busA = new AgentEventBus('agent-A', sharedPubSub);
    const busB = new AgentEventBus('agent-B', sharedPubSub);

    let receivedByB: any;

    await busB.on('direct', (data) => {
      receivedByB = data;
    });

    await busA.sendTo('agent-B', 'direct', { secret: 'message' });

    expect(receivedByB.secret).toBe('message');

    await busA.close();
    await busB.close();
  });
});

describe('AgentEvents constants', () => {
  it('should have standard event types', () => {
    expect(AgentEvents.STARTED).toBe('started');
    expect(AgentEvents.COMPLETED).toBe('completed');
    expect(AgentEvents.ERROR).toBe('error');
    expect(AgentEvents.TOOL_CALLED).toBe('tool_called');
    expect(AgentEvents.TOOL_RESULT).toBe('tool_result');
    expect(AgentEvents.MESSAGE_RECEIVED).toBe('message_received');
    expect(AgentEvents.MESSAGE_SENT).toBe('message_sent');
    expect(AgentEvents.HANDOFF_INITIATED).toBe('handoff_initiated');
    expect(AgentEvents.HANDOFF_COMPLETED).toBe('handoff_completed');
  });
});

describe('Factory functions', () => {
  it('should create EventBus', () => {
    const bus = createEventBus('test-agent');
    expect(bus).toBeInstanceOf(AgentEventBus);
  });

  it('should create PubSub', () => {
    const pubsub = createPubSub();
    expect(pubsub).toBeInstanceOf(EventEmitterPubSub);
  });
});

describe('An async handler that fails', () => {
  it('is logged, and neither ends the program nor keeps the event from others', async () => {
    const logged = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    const bus = createEventBus('writer');
    const pubsub = createPubSub();
    const heard: string[] = [];
    await bus.on('done', async () => { throw new Error('first'); });
    await bus.on('done', () => { heard.push('done'); });
    await bus.onBroadcast('all', async () => { throw new Error('second'); });
    await pubsub.subscribe('topic', async () => { throw new Error('third'); });
    await bus.emit('done', {});
    await bus.broadcast('all', {});
    await pubsub.publish('topic', {});
    await reportUnhandledRejections();
    expect(heard).toEqual(['done']);
    const lines = logged.mock.calls.flat().join('\n');
    for (const text of ['agent:writer:done', 'first', 'second', 'third']) expect(lines).toContain(text);
    logged.mockRestore();
  });
});
