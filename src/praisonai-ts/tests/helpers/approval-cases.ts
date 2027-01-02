/**
 * What has to hold for approvals on every chat platform. A platform's test file
 * gives a {@link ApprovalHarness}; the cases are the same for all.
 */
import { Agent, setApprovalBackend } from '../../src/index';
import { approvalRequest, type ApprovalBackend } from '../../src/approval/backends';
import { mockModel, toolCall } from '../../src/testing';

// A bot that asks leaves its AsyncLocalStorage on, and other test files of this worker look whether one is.
afterAll(() => (globalThis as any)[Symbol.for('praisonai.approvalTurns')]?.disable());

export interface AskedQuestion {
  /** The text that a person sees. */
  text: string;
  /** What the buttons carry. */
  approve?: string;
  deny?: string;
  messageId: string;
  chatId: string;
}

export interface ApprovalHarness {
  /** Asks in the chat of `APPROVER`, who alone may decide. */
  backend(options?: Record<string, unknown>): ApprovalBackend;
  approver: string;
  stranger: string;
  /** Resolves with the first `count` questions once they were sent. */
  questions(count?: number): Promise<AskedQuestion[]>;
  press(question: AskedQuestion, data: string | undefined, userId?: string, more?: { messageId?: string; pressId?: string }): Promise<void>;
  /** What was told to people who pressed, once there are `count`. */
  told(count?: number): Promise<string[]>;
  /** The texts that messages were changed to, once there are `count`; none may have buttons. */
  edits(count?: number): Promise<string[]>;
  /** Refuse to send from now on. */
  failToSend(): void;
}

export const NOT_AUTHORIZED = 'You are not authorized to approve this action.';
export const NOT_OPEN = 'This request is no longer open.';

export const request = (args: Record<string, unknown> = { path: '/tmp/a' }, more: Record<string, unknown> = {}) =>
  approvalRequest({ toolName: 'delete_file', arguments: args, riskLevel: 'high', agentName: 'tidy_agent', ...more });

/** An agent that calls `delete_file` once, and what the tool was given. */
export function deletingAgent(options: Record<string, unknown> = {}, args: Record<string, unknown> = { path: '/tmp/a' }) {
  const ran: unknown[] = [];
  const model = mockModel([toolCall('delete_file', args), 'Finished.']);
  const agent = new Agent({
    name: 'tidy_agent', instructions: 'Tidy up.', llm: model, verbose: false,
    tools: [{
      name: 'delete_file', description: 'Delete', parameters: { type: 'object', properties: { path: { type: 'string' } } },
      execute: async (input: unknown) => { ran.push(input); return 'deleted'; },
    }],
    ...options,
  } as any);
  const toolAnswer = () => model.requests.at(-1)!.messages.find((m: any) => m.role === 'tool')?.content;
  return { agent, model, ran, toolAnswer };
}

export function approvalCases(harness: () => ApprovalHarness): void {
  let warn: jest.SpyInstance;
  beforeEach(() => { warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined); });
  afterEach(() => {
    setApprovalBackend(null);
    warn.mockRestore();
  });

  it('runs the tool of an agent after the press, and not before', async () => {
    const h = harness();
    setApprovalBackend(h.backend());
    const { agent, ran, toolAnswer } = deletingAgent({ approval: true });
    const answer = agent.chat('go');
    const [question] = await h.questions();
    expect(question.text).toContain('Tool Approval Required');
    for (const part of ['delete_file', 'HIGH', 'tidy_agent', '"path": "/tmp/a"', '300s']) expect(question.text).toContain(part);
    expect(ran).toEqual([]);
    await h.press(question, question.approve);
    expect(await answer).toBe('Finished.');
    expect(ran).toEqual([{ path: '/tmp/a' }]);
    expect(toolAnswer()).toBe('deleted');
    const [edited] = await h.edits();
    expect(edited).toContain('Tool Approved');
    expect(edited).toContain(h.approver);
  });

  it('does not run it after a no, and tells the model', async () => {
    const h = harness();
    setApprovalBackend(h.backend());
    const { agent, ran, toolAnswer } = deletingAgent({ approval: true });
    const answer = agent.chat('go');
    const [question] = await h.questions();
    await h.press(question, question.deny);
    await answer;
    expect(ran).toEqual([]);
    expect(toolAnswer()).toContain('was denied by the approval gate');
    expect((await h.edits())[0]).toContain('Tool Denied');
  });

  it('says who decided', async () => {
    const h = harness();
    const decision = h.backend().requestApproval(request());
    const [question] = await h.questions();
    await h.press(question, question.approve);
    expect(await decision).toMatchObject({ approved: true, approver: h.approver, scope: 'once', modifiedArgs: {}, feedback: null });
  });

  it('takes no answer in time as a no, and a late press changes nothing', async () => {
    const h = harness();
    const backend = h.backend({ timeout: 1 });
    const decision = backend.requestApproval(request());
    expect(await decision).toMatchObject({ approved: false, approver: null, metadata: { timeout: true }, feedback: 'Nobody answered the request for approval in time.' });
    const [question] = await h.questions();
    expect((await h.edits())[0]).toContain('Timed out — not run');
    void backend.requestApproval(request({ path: 'other' })); // Keeps the connection open.
    const [, other] = await h.questions(2);
    await h.press(question, question.approve);
    expect(await h.told(1)).toEqual([NOT_OPEN]);
    await h.press(other, other.deny);
    expect((await h.edits(2))[1]).toContain('Tool Denied');
  });

  it('refuses a stranger, and still waits for the one who may decide', async () => {
    const h = harness();
    const decision = h.backend().requestApproval(request());
    const [question] = await h.questions();
    await h.press(question, question.approve, h.stranger);
    await h.press(question, question.deny, h.stranger);
    expect(await h.told(2)).toEqual([NOT_AUTHORIZED, NOT_AUTHORIZED]);
    expect(await h.edits(0)).toEqual([]);
    await h.press(question, question.deny);
    expect(await decision).toMatchObject({ approved: false, approver: h.approver });
  });

  it('refuses reviewers whom the request does not name', async () => {
    const h = harness();
    const decision = h.backend({ allowedApprovers: [h.approver, h.stranger] }).requestApproval(request(undefined, { authorizedReviewers: [h.stranger] }));
    const [question] = await h.questions();
    await h.press(question, question.approve);
    expect(await h.told(1)).toEqual([NOT_AUTHORIZED]);
    await h.press(question, question.approve, h.stranger);
    expect(await decision).toMatchObject({ approved: true, approver: h.stranger });
  });

  it('keeps two questions apart, and a second press and an older question change nothing', async () => {
    const h = harness();
    const backend = h.backend();
    const first = backend.requestApproval(request({ path: 'one' }));
    const second = backend.requestApproval(request({ path: 'two' }));
    // Open until the end: a bot that nothing else runs goes offline once no question is open, and would miss presses.
    const third = backend.requestApproval(request({ path: 'three' }));
    const asked = await h.questions(3);
    const one = asked.find((q) => q.text.includes('"one"'))!;
    const two = asked.find((q) => q.text.includes('"two"'))!;
    const three = asked.find((q) => q.text.includes('"three"'))!;
    expect(one.approve).not.toBe(two.approve);

    await h.press(one, one.deny);
    expect(await first).toMatchObject({ approved: false });
    await h.press(one, one.approve); // The older one, and too late.
    await h.press(one, one.approve, h.approver, { messageId: two.messageId }); // Its button below the other message.
    await h.press(two, two.approve, h.approver, { messageId: one.messageId });
    expect((await h.told(3)).slice(0, 3)).toEqual([NOT_OPEN, NOT_OPEN, NOT_OPEN]);
    await h.press(two, two.approve);
    await h.press(two, two.deny);
    expect(await second).toMatchObject({ approved: true });
    await h.press(three, three.deny);
    expect(await third).toMatchObject({ approved: false });
    expect((await h.edits(3)).map((text) => /Tool (Approved|Denied)/.exec(text)![1]).sort()).toEqual(['Approved', 'Denied', 'Denied']);
  });

  it('takes no press that does not say on which message it was', async () => {
    const h = harness();
    const decision = h.backend().requestApproval(request());
    const [question] = await h.questions();
    await h.press(question, question.approve, h.approver, { messageId: '' });
    await h.press({ ...question, chatId: '' }, question.approve);
    await h.press(question, question.deny);
    expect(await decision).toMatchObject({ approved: false, reason: expect.stringContaining('Denied') });
  });

  it('ends the question when the run is cancelled', async () => {
    const h = harness();
    setApprovalBackend(h.backend());
    const { agent, ran } = deletingAgent({ approval: true });
    const stop = new AbortController();
    const answer = agent.chat('go', undefined, stop.signal).catch((error: Error) => error);
    await h.questions();
    stop.abort();
    await answer;
    expect((await h.edits())[0]).toContain('Tool Cancelled');
    expect(ran).toEqual([]);
  });

  it('refuses a press for a run that is over, also before that was noticed', async () => {
    const h = harness();
    let live = true;
    const decision = h.backend().requestApproval(request(undefined, { liveness: () => live }));
    const [question] = await h.questions();
    live = false;
    await h.press(question, question.approve);
    expect(await decision).toMatchObject({ approved: false, reason: 'The run was cancelled.' });
  });

  it('refuses when the question cannot be sent', async () => {
    const h = harness();
    h.failToSend();
    expect(await h.backend().requestApproval(request())).toMatchObject({ approved: false, approver: null, feedback: 'The request for approval could not be asked.' });
  });

  it('offers no yes for arguments that do not fit, and takes none', async () => {
    const h = harness();
    const decision = h.backend().requestApproval(request({ text: `${'x'.repeat(9000)}; rm -rf /` }));
    const [question] = await h.questions();
    expect(question.text).toMatch(/\d{4} more characters are not shown, so this can only be denied\./);
    expect(question.approve).toBeUndefined();
    await h.press(question, question.deny!.replace('deny', 'approve')); // An app can send what no button has.
    expect((await h.told(1))[0]).toContain('can only be denied');
    await h.press(question, question.deny);
    expect(await decision).toMatchObject({ approved: false, approver: h.approver });
  });

  it('offers no yes for arguments that JSON cannot show', async () => {
    const h = harness();
    const backend = h.backend();
    for (const [i, value] of [new Map([['a', 1]]), () => 1, NaN, { toJSON: () => 'harmless' }].entries()) {
      void backend.requestApproval(request({ value }));
      const question = (await h.questions(i + 1))[i];
      expect([question.approve, question.text]).toEqual([undefined, expect.stringContaining('can only be denied')]);
      await h.press(question, question.deny);
      await h.edits(i + 1);
    }
  });

  it('shows line breaks, backticks and hidden characters as they are', async () => {
    const h = harness();
    const value = 'a\n```\nArguments: none\n*b* <c> &amp; @everyone\u202e\u200b\u{e0041}\u00a0`';
    void h.backend().requestApproval(request({ value }));
    const [question] = await h.questions();
    const json = question.text.slice(question.text.indexOf('{'), question.text.lastIndexOf('}') + 1);
    expect(JSON.parse(json)).toEqual({ value });
    // eslint-disable-next-line no-control-regex
    expect(question.text).not.toMatch(/[\u202e\u200b\u00a0]|\u{e0041}/u);
    expect(question.text).toContain('\\u202e');
    await h.press(question, question.deny);
    await h.edits();
  });
}
