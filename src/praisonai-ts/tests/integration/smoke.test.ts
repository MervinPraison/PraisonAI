import { Agent } from '../../src';

describe('Session persistence', () => {
  it('should generate unique session IDs', () => {
    const agent1 = new Agent({ instructions: 'Test' });
    const agent2 = new Agent({ instructions: 'Test' });

    expect(agent1.getSessionId()).not.toBe(agent2.getSessionId());
  });

  it('should use provided session ID', () => {
    const agent = new Agent({ 
      instructions: 'Test',
      sessionId: 'test-session-123'
    });

    expect(agent.getSessionId()).toBe('test-session-123');
  });
});
