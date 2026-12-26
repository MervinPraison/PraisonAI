/**
 * A program with a `durable` team, which ends itself with SIGKILL at one of the points of its run: before and after each
 * write to the journal, each model call, each tool, handler and hook. What it does to the world is a line in a file.
 *
 *   KIND    which team
 *   DIR     where the journal and the world are
 *   CRASH   the number of the point, counted from 1; none: it runs to its end and prints how many there were
 *   RESUME  the id of the run to go on with
 */
export const TEAM_PROGRAM = `
const { appendFileSync } = require('fs');
const { join } = require('path');
const { Agent } = sdk('agent/simple');
const { AgentTeam } = sdk('agent/team');
const { Task } = sdk('agent/types');
const { RunJournal } = sdk('runtime/journal');
const { tool } = sdk('tools/decorator');
const { mockModel, toolCall } = sdk('testing');
const { DIR, KIND, CRASH = '0', RESUME } = process.env;
const say = (line) => process.stdout.write(line + '\\n');
const world = (...words) => appendFileSync(join(DIR, 'world'), words.join(' ') + '\\n');

let points = 0;
const point = () => { if (++points === Number(CRASH)) process.kill(process.pid, 'SIGKILL'); };
for (const name of ['claim', 'openRun', 'append', 'closeRun']) {
  const write = RunJournal.prototype[name];
  RunJournal.prototype[name] = async function (...args) { point(); const result = await write.apply(this, args); point(); return result; };
}

/** Pays twice, one after the other, and answers with what \`answer\` makes of the prompt. */
const member = (name, answer = (prompt) => 'did ' + prompt.split(/[\\n:]/)[0]) => new Agent({
  name, instructions: 'x', verbose: false, stream: false,
  tools: [tool({
    name: 'pay', description: 'x', parameters: { type: 'object', properties: { n: { type: 'number' } } },
    execute: async (_args, context) => { point(); world('pay', context.idempotencyKey); point(); team.appendToState('paid', context.idempotencyKey); return 'paid'; },
  })],
  llm: mockModel(Array.from({ length: 99 }, () => ({ messages }) => {
    point();
    world('asked', name);
    const prompt = messages.find((m) => m.role === 'user').content;
    const results = messages.filter((m) => m.role === 'tool');
    if (results.length < 2) return toolCall('pay', { n: results.length + 1 });
    world('prompt', JSON.stringify(prompt));
    results.forEach(({ content }, i) => { if (content.includes('NotSafelyResumable')) world('refused', name, i, JSON.stringify(prompt)); });
    return answer(prompt);
  })),
});
const [ann, bob, cat] = [member('Ann'), member('Bob'), member('Cat')];
const members = [ann, bob, cat];
/** The model of a manager or a planner. */
const chooser = (answer) => mockModel(Array.from({ length: 99 }, () => (request) => { point(); world('asked', 'chooser'); return answer(request.messages); }));
const last = (messages) => messages[messages.length - 1].content;

const KINDS = {
  sequential: () => ({
    agents: members,
    tasks: [
      new Task({ name: 'first', description: 'one', agent: ann }),
      new Task({ name: 'pick', description: 'pick', handler: () => { point(); world('handler'); point(); return { output: 'picked', variables: { colour: 'red' } }; } }),
      new Task({ name: 'paint', description: 'paint {{colour}}', agent: member('Dan', (prompt) => (prompt.includes('too short') ? 'did it at length' : 'did')),
        guardrails: (output) => { world('checked'); return output.raw.length > 5 ? [true, output] : [false, 'too short']; }, outputVariable: 'painted' }),
      new Task({ name: 'last', description: 'last {{painted}}', agent: member('Eve', () => '{"ok":true}'),
        outputJson: { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'], additionalProperties: false } }),
    ],
  }),
  shared: () => ({ agents: members, tasks: ['one', 'two', 'three'], context: true, memory: true }),
  parallel: () => ({
    process: 'parallel', agents: members,
    tasks: [new Task({ name: 'x', description: 'one', agent: ann }), new Task({ name: 'y', description: 'two', agent: bob }), new Task({ name: 'z', description: 'three', agent: cat })],
  }),
  async: () => {
    const [x, y] = ['one', 'two'].map((description, i) => new Task({ name: description, description, agent: members[i], asyncExecution: true }));
    return { agents: members, tasks: [x, y, new Task({ name: 'join', description: 'join', agent: cat, context: [x, y] })] };
  },
  workflow: () => {
    return {
      process: 'workflow', agents: members,
      tasks: [
        new Task({ name: 'write', description: 'write', isStart: true, agent: member('Wes', (prompt) => (prompt.includes('draft 1') ? 'draft 2' : 'draft 1')), nextTasks: ['review'] }),
        new Task({ name: 'review', description: 'review', taskType: 'decision', agent: member('Rae', (prompt) => (prompt.includes('draft 2') ? 'approve' : 'invalid')),
          condition: { invalid: ['write'], approve: ['count'] } }),
        // Goes round until a variable says that it is enough: the way depends on what it was at each step.
        new Task({ name: 'count', description: 'count', handler: ({ variables }) => { point(); world('handler'); return { output: 'n', variables: { n: (variables.n ?? 0) + 1 } }; },
          when: '{{n}} < 3', thenTask: 'count', elseTask: 'end' }),
        new Task({ name: 'end', description: 'end {{n}}', agent: ann }),
      ],
    };
  },
  hierarchical: () => ({
    process: 'hierarchical', agents: members, tasks: ['one', 'two', 'three'],
    managerLlm: chooser((messages) => {
      const text = last(messages);
      const left = JSON.parse(text.slice(text.indexOf('['), text.lastIndexOf(']') + 1)).filter(({ status }) => status !== 'completed');
      // Last to first, and never to the member whose turn it would be. The second question needs the first answer.
      const round = messages.filter(({ role }) => role === 'assistant').length;
      world('round', round);
      return JSON.stringify({ task_id: left[left.length - 1].task_id, agent_name: ['Bob', 'Cat', 'Ann'][round], action: 'execute' });
    }),
  }),
  planning: () => ({
    agents: members, tasks: ['one', 'two'],
    planning: {
      llm: chooser(() => JSON.stringify({ steps: [{ description: 'dig', agent: 'Cat', dependencies: [] }, { description: 'fill', agent: 'Bob', dependencies: ['step_0'] }] })),
      approveFn: () => { point(); world('approved'); return true; },
    },
  }),
};

const team = new AgentTeam({
  name: 'Shop', verbose: false, durable: !RESUME, journalPath: join(DIR, 'journal.db'), ...KINDS[KIND](),
  hooks: {
    onTaskStart: (task) => { point(); world('start', task.name); },
    onTaskComplete: (task) => { point(); world('done', task.name); point(); team.appendToState('done', task.name); },
  },
});
(async () => {
  const { status, tasks, error } = await team.start('Go', { returnResult: true, ...(RESUME && { resumeRunId: RESUME }) });
  say('points ' + points);
  say('problem ' + error); say('result ' + JSON.stringify({ status, tasks: tasks.map(({ name, agent, status, result, value }) => ({ name, agent, status, result, value })) }));
  say('state ' + JSON.stringify(team.getAllState()));
  say('memory ' + JSON.stringify(await team.getSharedMemory()?.search('did', 99).then((found) => found.length)));
})().catch((error) => { say('failed ' + error.message); process.exitCode = 1; });
`;
