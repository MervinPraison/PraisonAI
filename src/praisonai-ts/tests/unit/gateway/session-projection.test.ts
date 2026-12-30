import { describe, expect, it } from '@jest/globals';
import { SessionProjection } from '../../../src/gateway';

describe('SessionProjection request IDs', () => {
  const prompt = {
    messageId: 'prompt', senderId: 'client', content: 'question', metadata: { request_id: 'q' },
  };
  const answer = {
    messageId: 'answer', senderId: 'agent', content: 'reply', metadata: { request_id: 'q' },
  };

  it('restores both stored rows of a turn and de-duplicates repeated message IDs', () => {
    const projection = new SessionProjection();
    const state = projection.applySnapshot({ messages: [prompt, answer, answer] });
    expect(state.entries.map(row => [row.messageId, row.requestId])).toEqual([
      ['prompt', 'q'], ['answer', 'q'],
    ]);
    const reversed = projection.applySnapshot({ entries: [answer, prompt] });
    expect(reversed.entries.map(row => row.messageId)).toEqual(['answer', 'prompt']);
  });

  it('reconciles a live echo with its saved prompt even when the reply arrives between them', () => {
    const projection = new SessionProjection();
    projection.apply({
      type: 'message', timestamp: new Date(), data: { ...prompt, messageId: 'local' },
    });
    projection.apply({
      type: 'message_persisted', timestamp: new Date(),
      data: { message_id: 'answer', sender_id: 'agent', content: 'reply', request_id: 'q' },
    });
    const state = projection.apply({
      type: 'message', timestamp: new Date(), data: { message: prompt },
    });
    expect(state.entries.map(row => row.messageId)).toEqual(['prompt', 'answer']);
  });

  it('reconciles a prompt echo even if the answer arrived first', () => {
    const projection = new SessionProjection();
    for (const data of [answer, { ...prompt, messageId: 'local' }, prompt]) {
      projection.apply({ type: 'message', timestamp: new Date(), data });
    }
    expect(projection.state.entries.map(row => row.messageId)).toEqual(['answer', 'prompt']);
  });

  it('keeps the echo when a repeated answer omits its sender', () => {
    const projection = new SessionProjection();
    const replay = { ...answer, senderId: undefined, content: 'updated reply' };
    for (const data of [{ ...prompt, messageId: 'local' }, answer, replay, prompt]) {
      projection.apply({ type: 'message', timestamp: new Date(), data });
    }
    expect(projection.state.entries.map(row => [row.messageId, row.content])).toEqual([
      ['prompt', 'question'], ['answer', 'updated reply'],
    ]);
  });

  it('retains sender identity across consecutive senderless updates', () => {
    const projection = new SessionProjection();
    const echo = { ...prompt, messageId: 'local' };
    const replay = { ...echo, senderId: undefined, content: 'updated question' };
    for (const data of [echo, replay, { ...replay, content: 'latest question' }, { ...answer, senderId: undefined }]) {
      projection.apply({ type: 'message', timestamp: new Date(), data });
    }
    expect(projection.state.entries.map(row => [row.messageId, row.senderId, row.content])).toEqual([
      ['local', 'client', 'latest question'],
      ['answer', undefined, 'reply'],
    ]);
    const state = projection.apply({ type: 'message_persisted', timestamp: new Date(), data: prompt });
    expect(state.entries.map(row => [row.messageId, row.senderId])).toEqual([
      ['prompt', 'client'],
      ['answer', undefined],
    ]);
  });

  it('keeps an explicit reply that arrives before its prompt without sender IDs', () => {
    const projection = new SessionProjection();
    projection.apply({
      type: 'message', timestamp: new Date(),
      data: { message_id: 'answer', content: 'reply', reply_to: 'prompt', request_id: 'q' },
    });
    const state = projection.apply({
      type: 'message', timestamp: new Date(),
      data: { message_id: 'prompt', content: 'question', request_id: 'q' },
    });
    expect(state.entries.map(row => row.messageId)).toEqual(['answer', 'prompt']);
  });

  it('keeps a restored prompt when a distinct optimistic echo overlaps the replay', () => {
    const projection = new SessionProjection();
    projection.applySnapshot({ messages: [prompt, answer] });
    projection.apply({ type: 'message', timestamp: new Date(), data: { ...prompt, messageId: 'local' } });
    projection.apply({ type: 'message_persisted', timestamp: new Date(), data: prompt });
    expect(projection.state.entries.map(row => row.messageId)).toEqual(['prompt', 'answer']);
  });

  it('reconciles an optimistic row that learns its request ID on a replay', () => {
    const projection = new SessionProjection();
    const echo = { ...prompt, messageId: 'local' };
    projection.apply({ type: 'message', timestamp: new Date(), data: { ...echo, metadata: {} } });
    projection.apply({ type: 'message', timestamp: new Date(), data: echo });
    projection.apply({ type: 'message_persisted', timestamp: new Date(), data: prompt });
    expect(projection.state.entries.map(row => row.messageId)).toEqual(['prompt']);
  });

  it('preserves a persisted prompt when an old optimistic row is replayed', () => {
    const projection = new SessionProjection();
    const echo = { ...prompt, messageId: 'local' };
    projection.apply({ type: 'message', timestamp: new Date(), data: echo });
    projection.apply({ type: 'message_persisted', timestamp: new Date(), data: prompt });
    projection.apply({ type: 'message', timestamp: new Date(), data: echo });
    expect(projection.state.entries.map(row => row.messageId)).toEqual(['prompt']);
  });
});
