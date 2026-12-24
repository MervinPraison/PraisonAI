/** Placeholders in the task of an agent step. */
import { AgentFlow, Loop, Parallel } from '../../../src/workflows';

const recorder = (name: string, answer: (prompt: string) => string = () => `${name} done`) => {
  const prompts: string[] = [];
  return { name, prompts, chat: async (prompt: string) => { prompts.push(prompt); return answer(prompt); } };
};

it('fills in variables, the input and the previous output', async () => {
  const first = recorder('First', () => 'use {{topic}} literally');
  const second = recorder('Second');
  const third = recorder('Third');
  await new AgentFlow({ name: 'f', variables: { topic: 'tea', author: { name: 'Kai' } } })
    .agent(first, 'Research {{topic}} for {{input}}')
    .agent(second, 'Edit as {{author.name}}: {{previous_output}}. Keep {{unknown}}')
    .agent(third, 'Finish {{topic}}')
    .run('a {{topic}} blog');
  expect(first.prompts).toEqual(['Research tea for a {{topic}} blog']);
  // What a model or the caller wrote is not a template.
  expect(second.prompts).toEqual(['Edit as Kai: use {{topic}} literally. Keep {{unknown}}']);
  expect(third.prompts).toEqual(['Finish tea\n\nInput: Second done']);
});

it('leaves a task without placeholders as it was', async () => {
  const agent = recorder('A');
  await new AgentFlow('f').agent(agent, 'Do it').run({ a: 1 } as any);
  expect(agent.prompts).toEqual(['Do it\n\nInput: {"a":1}']);
});
