/**
 * YAML Workflow Parser Unit Tests
 */

import { 
  parseYAMLWorkflow, 
  createWorkflowFromYAML, 
  validateWorkflowDefinition,
  YAMLWorkflowDefinition 
} from '../../../src/workflows/yaml-parser';

describe('parseYAMLWorkflow', () => {
  it('should parse basic workflow definition', () => {
    const yaml = `
name: test-workflow
description: A test workflow
version: 1.0.0
steps:
  - name: step1
    type: agent
    agent: researcher
  - name: step2
    type: tool
    tool: search
`;
    
    const result = parseYAMLWorkflow(yaml);
    
    expect(result.name).toBe('test-workflow');
    expect(result.description).toBe('A test workflow');
    expect(result.version).toBe('1.0.0');
    expect(result.steps.length).toBe(2);
  });

  it('should parse step properties', () => {
    const yaml = `
name: workflow
steps:
  - name: process
    type: agent
    agent: processor
    onError: retry
    maxRetries: 3
    timeout: 5000
`;
    
    const result = parseYAMLWorkflow(yaml);
    const step = result.steps[0];
    
    expect(step.name).toBe('process');
    expect(step.type).toBe('agent');
    expect(step.agent).toBe('processor');
    expect(step.onError).toBe('retry');
    expect(step.maxRetries).toBe(3);
    expect(step.timeout).toBe(5000);
  });

  it('should handle condition steps', () => {
    const yaml = `
name: conditional
steps:
  - name: check
    type: condition
    condition: result.success === true
`;
    
    const result = parseYAMLWorkflow(yaml);
    
    expect(result.steps[0].type).toBe('condition');
    expect(result.steps[0].condition).toBe('result.success === true');
  });

  it('should ignore comments', () => {
    const yaml = `
# This is a comment
name: workflow
# Another comment
steps:
  - name: step1
    type: agent
    agent: test
`;
    
    const result = parseYAMLWorkflow(yaml);
    expect(result.name).toBe('workflow');
    expect(result.steps.length).toBe(1);
  });
});

describe('validateWorkflowDefinition', () => {
  it('should pass for valid workflow', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'valid-workflow',
      steps: [
        { name: 'step1', type: 'agent', agent: 'test' }
      ]
    };
    
    const errors = validateWorkflowDefinition(definition);
    expect(errors.length).toBe(0);
  });

  it('should fail for missing name', () => {
    const definition: YAMLWorkflowDefinition = {
      name: '',
      steps: [{ name: 'step1', type: 'agent', agent: 'test' }]
    };
    
    const errors = validateWorkflowDefinition(definition);
    expect(errors).toContain('Workflow must have a name');
  });

  it('should fail for empty steps', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'workflow',
      steps: []
    };
    
    const errors = validateWorkflowDefinition(definition);
    expect(errors).toContain('Workflow must have at least one step');
  });

  it('should fail for duplicate step names', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'workflow',
      steps: [
        { name: 'step1', type: 'agent', agent: 'a' },
        { name: 'step1', type: 'agent', agent: 'b' }
      ]
    };
    
    const errors = validateWorkflowDefinition(definition);
    expect(errors).toContain('Duplicate step name: step1');
  });

  it('should fail for agent type without agent field', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'workflow',
      steps: [
        { name: 'step1', type: 'agent' }
      ]
    };
    
    const errors = validateWorkflowDefinition(definition);
    expect(errors.some(e => e.includes('agent type requires'))).toBe(true);
  });

  it('should fail for tool type without tool field', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'workflow',
      steps: [
        { name: 'step1', type: 'tool' }
      ]
    };
    
    const errors = validateWorkflowDefinition(definition);
    expect(errors.some(e => e.includes('tool type requires'))).toBe(true);
  });
});

describe('createWorkflowFromYAML', () => {
  it('should create executable workflow', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'test-workflow',
      steps: [
        { name: 'greet', type: 'agent', agent: 'greeter' }
      ]
    };

    const mockAgent = {
      chat: async (input: string) => `Hello, ${input}!`
    };

    const { workflow, errors } = createWorkflowFromYAML(
      definition,
      { greeter: mockAgent },
      {}
    );

    expect(errors.length).toBe(0);
    expect(workflow.name).toBe('test-workflow');
    expect(workflow.stepCount).toBe(1);
  });

  it('should report errors for missing agents', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'workflow',
      steps: [
        { name: 'step1', type: 'agent', agent: 'nonexistent' }
      ]
    };

    const { errors } = createWorkflowFromYAML(definition, {}, {});

    expect(errors.some(e => e.includes('not found'))).toBe(true);
  });

  it('should report errors for missing tools', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'workflow',
      steps: [
        { name: 'step1', type: 'tool', tool: 'nonexistent' }
      ]
    };

    const { errors } = createWorkflowFromYAML(definition, {}, {});

    expect(errors.some(e => e.includes('not found'))).toBe(true);
  });

  it('should create workflow with tool steps', async () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'tool-workflow',
      steps: [
        { name: 'search', type: 'tool', tool: 'searcher' }
      ]
    };

    const mockTool = {
      execute: async (input: any) => `Found: ${input}`
    };

    const { workflow, errors } = createWorkflowFromYAML(
      definition,
      {},
      { searcher: mockTool }
    );

    expect(errors.length).toBe(0);
    expect(workflow.stepCount).toBe(1);
  });

  it.each([
    ['score > 80', 'completed'],
    ['score > 90', 'skipped'],
    ['score >= 80', 'completed'],
    ['score >= 90', 'completed'],
    ['score >= 91', 'skipped'],
    ['score < 95', 'completed'],
    ['score < 90', 'skipped'],
    ['score <= 95', 'completed'],
    ['score <= 90', 'completed'],
    ['score <= 89', 'skipped'],
    ['score == 90', 'completed'],
    ['score == "90"', 'completed'],
    ['score == 80', 'skipped'],
    ['score != 80', 'completed'],
    ['score != 90', 'skipped'],
    ['score === 90', 'completed'],
    ['score !== 90', 'skipped'],
    ['missing == null', 'completed'],
    ['missing == 90', 'skipped'],
    ['true', 'completed'],
    ['off', 'skipped'],
    ['"{{score}} >= 90"', 'completed'],
  ])('should run a step conditioned on "%s" as %s when score is 90', async (condition, status) => {
    const definition = parseYAMLWorkflow(`
name: conditional
steps:
  - name: publish
    type: agent
    agent: writer
    condition: ${condition}
`);
    const writer = { chat: jest.fn().mockResolvedValue('published') };
    const { workflow } = createWorkflowFromYAML(definition, { writer });

    const { results } = await workflow.run('draft', { variables: { score: 90 } });

    expect(results[0].status).toBe(status);
    expect(writer.chat).toHaveBeenCalledTimes(status === 'completed' ? 1 : 0);
  });

  it('says that a condition cannot be read', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const { workflow } = createWorkflowFromYAML(
      parseYAMLWorkflow('name: c\nsteps:\n  - name: a\n    type: tool\n    tool: t\n    condition: text is tea\n'), {}, { t: () => 1 });
    const { results } = await workflow.run('x', { variables: { text: 'tea' } });
    expect(results[0].status).toBe('skipped');
    expect(JSON.stringify(warn.mock.calls)).toContain("Condition 'text is tea' cannot be read");
    warn.mockRestore();
  });

  it('should handle condition steps', () => {
    const definition: YAMLWorkflowDefinition = {
      name: 'conditional-workflow',
      steps: [
        { name: 'check', type: 'condition', condition: 'input.valid === true' }
      ]
    };

    const { workflow, errors } = createWorkflowFromYAML(definition, {}, {});

    expect(errors.length).toBe(0);
    expect(workflow.stepCount).toBe(1);
  });

  // The first step always outputs a long string, so these also check that
  // `input` means the workflow's input and not the previous step's output.
  it.each([
    ['draft', 'completed', 'published'],
    ['', 'skipped', 'search results'],
  ])('should evaluate step conditions on the workflow input %p', async (input, status, published) => {
    const definition = parseYAMLWorkflow(`
name: conditional
steps:
  - name: research
    type: tool
    tool: search
  - name: check
    type: condition
    condition: input.length > 0
  - name: publish
    type: agent
    agent: writer
    condition: input.length > 0
`);
    const { workflow } = createWorkflowFromYAML(
      definition,
      { writer: { chat: async () => 'published' } },
      { search: () => 'search results' }
    );

    const { results, output } = await workflow.run(input);

    expect(results.map(r => r.status)).toEqual(['completed', status, status]);
    expect(output).toBe(published);
  });

  it('should not let a variable named input replace the workflow input', async () => {
    const definition = parseYAMLWorkflow(`
name: shadowed
steps:
  - name: publish
    type: agent
    agent: writer
    condition: input.length > 0
`);
    const { workflow } = createWorkflowFromYAML(definition, { writer: { chat: async () => 'published' } }, {});

    const { output } = await workflow.run('draft', { variables: { input: '' } });

    expect(output).toBe('published');
  });

  it.each([
    ['result === "approved"', 'completed'],
    ['result === "rejected"', 'skipped'],
    ['result !== "rejected"', 'completed'],
    ['result.length > 5', 'completed'],
    ['result.length > 50', 'skipped'],
    ['result', 'completed'],
  ])('should evaluate "%s" on the output of the previous step', async (condition, status) => {
    const definition = parseYAMLWorkflow(`
name: gated
steps:
  - name: review
    type: agent
    agent: reviewer
  - name: check
    type: condition
    condition: ${condition}
  - name: publish
    type: agent
    agent: writer
    condition: ${condition}
`);
    const writer = { chat: jest.fn().mockResolvedValue('published') };
    const { workflow } = createWorkflowFromYAML(definition, { reviewer: { chat: async () => 'approved' }, writer });

    const { results } = await workflow.run('draft');

    expect(results.map(r => r.status)).toEqual(['completed', status, status]);
    expect(writer.chat.mock.calls).toEqual(status === 'completed' ? [['approved']] : []);
  });

  it('keeps the previous output when workflow variables contain result', async () => {
    const definition = parseYAMLWorkflow(`
name: gated
steps:
  - name: review
    type: agent
    agent: reviewer
  - name: publish
    type: agent
    agent: writer
    condition: result === "approved"
`);
    const { workflow } = createWorkflowFromYAML(definition, {
      reviewer: { chat: async () => 'approved' },
      writer: { chat: async () => 'published' },
    });

    const { results } = await workflow.run('draft', { variables: { result: 'rejected' } });

    expect(results.map(r => r.status)).toEqual(['completed', 'completed']);
  });

  it('uses a `result` workflow variable until a step has completed', async () => {
    const definition = parseYAMLWorkflow(`
name: gated
steps:
  - name: publish
    type: agent
    agent: writer
    condition: result !== "rejected"
`);
    const { workflow } = createWorkflowFromYAML(definition, { writer: { chat: async () => 'published' } });

    const { results } = await workflow.run('draft', { variables: { result: 'rejected' } });

    expect(results.map(r => r.status)).toEqual(['skipped']);
  });

  it('should read `result` from the last step that ran, like the step input', async () => {
    const definition = parseYAMLWorkflow(`
name: chained
steps:
  - name: first
    type: agent
    agent: writer
    condition: result
  - name: test
    type: tool
    tool: tests
  - name: rework
    type: agent
    agent: writer
    condition: result.score < 80
  - name: publish
    type: agent
    agent: writer
    condition: result.success
  - name: announce
    type: agent
    agent: writer
    condition: result.success
`);
    const { workflow } = createWorkflowFromYAML(
      definition,
      { writer: { chat: async () => 'published' } },
      { tests: () => ({ success: true, score: 90 }) }
    );

    const { results } = await workflow.run('draft');

    // No step has run before `first`; `publish` replaces the test result with its own text.
    expect(results.map(r => r.status)).toEqual(['skipped', 'completed', 'skipped', 'completed', 'skipped']);
  });
});
