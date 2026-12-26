/**
 * Event System - PubSub and Event Emitter for agent communication
 * Inspired by mastra's events module
 */

import { EventEmitter } from 'events';
import { ignoreResult } from '../utils/callback';
import { timerDelay } from '../utils/timers';
import { randomUUID } from '../utils/uuid';

export interface Event {
  id: string;
  topic: string;
  data: any;
  createdAt: Date;
  metadata?: Record<string, any>;
}

export type EventHandler = (event: Event, ack?: () => Promise<void>) => void | Promise<void>;

/**
 * Abstract PubSub base class
 */
export abstract class PubSub {
  abstract publish(topic: string, data: any, metadata?: Record<string, any>): Promise<void>;
  abstract subscribe(topic: string, handler: EventHandler): Promise<void>;
  abstract unsubscribe(topic: string, handler: EventHandler): Promise<void>;
  abstract close(): Promise<void>;
}

/**
 * In-memory EventEmitter-based PubSub implementation
 */
export class EventEmitterPubSub extends PubSub {
  private emitter: EventEmitter;
  private handlers = new Map<string, Map<EventHandler, (event: Event, ack?: () => Promise<void>) => void>>();
  private pendingWaits = new Set<() => void>();

  constructor(existingEmitter?: EventEmitter) {
    super();
    this.emitter = existingEmitter ?? new EventEmitter();
    this.emitter.setMaxListeners(100); // Allow many listeners
  }

  async publish(topic: string, data: any, metadata?: Record<string, any>): Promise<void> {
    const event: Event = {
      id: randomUUID(),
      topic,
      data,
      createdAt: new Date(),
      metadata
    };
    // An emitter throws an 'error' event that nobody listens to. Here it is a topic like any other.
    if (topic === 'error' && this.emitter.listenerCount(topic) === 0) return;
    this.emitter.emit(topic, event);
  }

  async subscribe(topic: string, handler: EventHandler): Promise<void> {
    let handlers = this.handlers.get(topic);
    if (!handlers) {
      handlers = new Map();
      this.handlers.set(topic, handlers);
    }
    if (handlers.has(handler)) return;
    // The emitter does not look at what a listener returns, so nobody would catch the failure of an async one.
    const listener = (event: Event, ack?: () => Promise<void>): void => ignoreResult(handler.call(this.emitter, event, ack), (error) => {
      console.error(`[PubSub] a handler of '${topic}' failed:`, error);
    });
    handlers.set(handler, listener);
    try {
      this.emitter.on(topic, listener);
    } catch (error) {
      if (this.handlers.get(topic)?.get(handler) === listener) {
        handlers.delete(handler);
        if (handlers.size === 0) this.handlers.delete(topic);
      }
      throw error;
    }
    // newListener can close or unsubscribe before the emitter inserts the listener.
    if (this.handlers.get(topic)?.get(handler) !== listener) {
      this.emitter.off(topic, listener);
    }
  }

  async unsubscribe(topic: string, handler: EventHandler): Promise<void> {
    const handlers = this.handlers.get(topic);
    const listener = handlers?.get(handler);
    if (!handlers || !listener) return;
    handlers.delete(handler);
    if (handlers.size === 0) this.handlers.delete(topic);
    this.emitter.off(topic, listener);
  }

  async close(): Promise<void> {
    for (const [topic, handlers] of this.handlers) {
      for (const listener of handlers.values()) this.emitter.off(topic, listener);
    }
    this.handlers.clear();
    for (const cancel of this.pendingWaits) cancel();
  }

  /**
   * Wait for a specific event with optional timeout
   */
  async waitFor(topic: string, timeout?: number): Promise<Event> {
    return new Promise((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      let settled = false;
      const finish = (complete: () => void) => {
        if (settled) return;
        settled = true;
        if (timer !== undefined) clearTimeout(timer);
        this.pendingWaits.delete(cancel);
        complete();
        this.emitter.off(topic, handler);
      };
      const handler = (event: Event) => finish(() => resolve(event));
      const cancel = () => finish(() => reject(new Error(`PubSub closed while waiting for event: ${topic}`)));

      this.pendingWaits.add(cancel);
      try {
        this.emitter.once(topic, handler);
      } catch (error) {
        finish(() => reject(error));
        return;
      }
      if (settled) {
        // A synchronous newListener hook can cancel before once registers.
        this.emitter.off(topic, handler);
        return;
      }
      if (timeout) {
        timer = setTimeout(
          () => finish(() => reject(new Error(`Timeout waiting for event: ${topic}`))),
          timerDelay(timeout),
        );
      }
    });
  }

  /**
   * Get the underlying EventEmitter
   */
  getEmitter(): EventEmitter {
    return this.emitter;
  }
}

/**
 * Agent Event Bus - named messages between parts of your own program.
 *
 * An Agent neither emits nor hears anything here, the names in `AgentEvents` included:
 * call `emit()` yourself, from the `hooks` of an Agent for example. Every bus has a
 * PubSub of its own unless you pass one; share it to let buses reach each other.
 */
export class AgentEventBus {
  private pubsub: PubSub;
  private agentId: string;

  constructor(agentId: string, pubsub?: PubSub) {
    this.agentId = agentId;
    this.pubsub = pubsub ?? new EventEmitterPubSub();
  }

  /**
   * Emit an agent event
   */
  async emit(eventType: string, data: any): Promise<void> {
    await this.pubsub.publish(`agent:${this.agentId}:${eventType}`, data, {
      agentId: this.agentId,
      eventType
    });
  }

  /**
   * Listen for agent events
   */
  async on(eventType: string, handler: (data: any) => void | Promise<void>): Promise<void> {
    await this.pubsub.subscribe(`agent:${this.agentId}:${eventType}`, (event) => handler(event.data));
  }

  /**
   * Broadcast to all agents
   */
  async broadcast(eventType: string, data: any): Promise<void> {
    await this.pubsub.publish(`broadcast:${eventType}`, data, {
      sourceAgentId: this.agentId,
      eventType
    });
  }

  /**
   * Listen for broadcast events
   */
  async onBroadcast(eventType: string, handler: (data: any, sourceAgentId: string) => void | Promise<void>): Promise<void> {
    await this.pubsub.subscribe(`broadcast:${eventType}`, (event) => handler(event.data, event.metadata?.sourceAgentId));
  }

  /**
   * Send message to specific agent
   */
  async sendTo(targetAgentId: string, eventType: string, data: any): Promise<void> {
    await this.pubsub.publish(`agent:${targetAgentId}:${eventType}`, data, {
      sourceAgentId: this.agentId,
      targetAgentId,
      eventType
    });
  }

  async close(): Promise<void> {
    await this.pubsub.close();
  }
}

/** Suggested event names. Nothing emits them for you. */
export const AgentEvents = {
  STARTED: 'started',
  COMPLETED: 'completed',
  ERROR: 'error',
  TOOL_CALLED: 'tool_called',
  TOOL_RESULT: 'tool_result',
  MESSAGE_RECEIVED: 'message_received',
  MESSAGE_SENT: 'message_sent',
  HANDOFF_INITIATED: 'handoff_initiated',
  HANDOFF_COMPLETED: 'handoff_completed'
} as const;

// Factory functions
export function createEventBus(agentId: string): AgentEventBus {
  return new AgentEventBus(agentId);
}

export function createPubSub(): EventEmitterPubSub {
  return new EventEmitterPubSub();
}
