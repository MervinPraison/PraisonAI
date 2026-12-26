/**
 * Python-parity features, each called once and checked.
 *
 * All but the last part works without a key, a model or a network. With
 * OPENAI_API_KEY set, the last part asks a real model, which costs a little.
 *
 * Run with: npx ts-node examples/parity-test.ts
 */

import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  // Core Agent
  Agent,
  // P0: Specialized Agents
  CodeAgent,
  createSubprocessExecutor,
  OCRAgent,
  VisionAgent,
  VideoAgent,
  RealtimeAgent,
  EmbeddingAgent,
  // P0: Handoff Functions
  create_context_agent,
  handoff,
  handoff_filters,
  prompt_with_handoff_instructions,
  // P1: Workflow Patterns
  AgentFlow,
  Knowledge,
  Parallel,
  Route,
  Session,
  Chunking,
  If,
  when,
  // P2: Context & Telemetry
  ContextManager,
  createMCPServer,
  MCP,
  enable_telemetry,
  disable_telemetry,
  get_telemetry,
  enable_performance_mode,
  disable_performance_mode,
  cleanup_telemetry_resources,
  // P3: Display Callbacks
  register_display_callback,
  sync_display_callbacks,
  async_display_callbacks,
  display_error,
  display_generating,
  display_instruction,
  display_interaction,
  display_self_reflection,
  display_tool_call,
  error_logs,
  logError,
  // P3: Plugin Functions
  get_plugin_manager,
  get_default_plugin_dirs,
  ensure_plugin_dir,
  get_plugin_template,
  load_plugin,
  parse_plugin_header,
  discover_plugins,
  discover_and_load_plugins,
  // P3: Trace Functions
  evaluate_condition,
  get_dimensions,
  track_workflow,
  resolve_guardrail_policies,
  trace_context,
  ContextTraceEmitter,
  ContextListSink,
} from 'praisonai';
import { mockModel } from 'praisonai/testing';

const results: { feature: string; passed: boolean; details: string }[] = [];

/** Run one check. It returns what to print, and throws when something is not as expected. */
async function check(feature: string, run: () => string | Promise<string>) {
  let passed = true;
  let details: string;
  try {
    details = await run();
  } catch (error) {
    passed = false;
    details = error instanceof Error ? error.message : String(error);
  }
  results.push({ feature, passed, details });
  console.log(`${passed ? '✅' : '❌'} ${feature}: ${details}`);
}

function section(title: string) {
  console.log(`\n${'='.repeat(40)}\n${title}\n${'='.repeat(40)}\n`);
}

async function testP0SpecializedAgents() {
  section('P0: SPECIALIZED AGENTS');

  await check('CodeAgent', async () => {
    // Code runs only with an executor that you name.
    const agent = new CodeAgent({
      name: 'TestCodeAgent',
      code: { executor: createSubprocessExecutor(), allowedLanguages: ['javascript'] },
    });
    const executed = await agent.execute('console.log("Hello")', 'javascript');
    assert.equal(executed.error || '', '');
    assert.equal(executed.output.trim(), 'Hello');
    return `name=${agent.name}, executed=${executed.output.trim()}`;
  });

  await check('OCRAgent', async () => {
    // Without an `extractor` it asks Mistral, which needs MISTRAL_API_KEY.
    const agent = new OCRAgent({
      name: 'TestOCRAgent',
      verbose: false,
      extractor: async ({ source, model }) => {
        const markdown = `Text of ${source}`;
        return { text: markdown, pages: [{ index: 0, markdown }], model };
      },
    });
    const result = await agent.extract('https://example.com/image.png');
    assert.equal(result.text, 'Text of https://example.com/image.png');
    return `name=${agent.name}, extracted=${result.text}`;
  });

  await check('VisionAgent', () => {
    const agent = new VisionAgent({ name: 'TestVisionAgent' });
    assert.equal(agent.name, 'TestVisionAgent');
    return `name=${agent.name}`;
  });

  await check('VideoAgent', () => {
    const agent = new VideoAgent({ name: 'TestVideoAgent' });
    assert.equal(agent.name, 'TestVideoAgent');
    return `name=${agent.name}`;
  });

  await check('RealtimeAgent', () => {
    const agent = new RealtimeAgent({ name: 'TestRealtimeAgent' });
    assert.ok(agent.llm);
    assert.equal(agent.isConnected(), false);
    return `name=${agent.name}, llm=${agent.llm}`;
  });

  await check('EmbeddingAgent', () => {
    const agent = new EmbeddingAgent({ name: 'TestEmbeddingAgent' });
    assert.equal(agent.cosineSimilarity([1, 0], [1, 0]), 1);
    assert.equal(agent.cosineSimilarity([1, 0], [0, 1]), 0);
    return `name=${agent.name}, cosineSimilarity works`;
  });
}

async function testP0HandoffFunctions() {
  section('P0: HANDOFF FUNCTIONS');

  await check('create_context_agent', () => {
    const agent = create_context_agent({
      name: 'ContextAgent',
      instructions: 'You are a helpful assistant',
    });
    assert.equal(agent.name, 'ContextAgent');
    return `Created agent: ${agent.name}`;
  });

  await check('handoff_filters', () => {
    // Here these say *when* to hand off. What the next agent gets to see is up to
    // `transformContext`, see the next check.
    const context = { messages: [], lastMessage: 'I need help with billing' };
    assert.equal(handoff_filters.topic('billing')(context), true);
    assert.equal(handoff_filters.topic('refund')(context), false);
    assert.equal(handoff_filters.or(handoff_filters.never(), handoff_filters.always())(context), true);
    return 'topic, never, always and or work';
  });

  await check('handoff without tool calls', async () => {
    const model = mockModel(['Your bill is paid.']);
    const billing = new Agent({ name: 'Billing', instructions: 'You answer questions about bills.', llm: model, verbose: false });
    // Python: input_filter=handoff_filters.remove_all_tools
    const removeToolCalls = (messages: any[]) => messages.filter((m) => !m.tool_calls && m.role !== 'tool');
    let kept: any[] = [];
    const toBilling = handoff({
      agent: billing,
      contextPolicy: 'full',
      transformContext: (messages) => (kept = removeToolCalls(messages)),
    });
    const result = await toBilling.execute({
      messages: [
        { role: 'user', content: 'Is my bill paid?' },
        { role: 'assistant', content: null, tool_calls: [{ id: '1', type: 'function', function: { name: 'find_bill', arguments: '{}' } }] },
        { role: 'tool', tool_call_id: '1', content: 'paid' },
        { role: 'user', content: 'Well?' },
      ],
      lastMessage: 'Well?',
    });
    assert.equal(result.response, 'Your bill is paid.');
    assert.deepEqual(kept.filter((m) => m.role === 'tool' || m.tool_calls), []);
    return `4 messages, handed on without the tool call: ${result.response}`;
  });

  await check('prompt_with_handoff_instructions', () => {
    const first = new Agent({ name: 'agent1', instructions: 'First agent' });
    const second = new Agent({ name: 'agent2', instructions: 'Second agent' });
    const prompt = prompt_with_handoff_instructions('Original prompt', [
      handoff({ agent: first, description: 'First agent' }),
      handoff({ agent: second, description: 'Second agent' }),
    ]);
    for (const part of ['Original prompt', 'agent1', 'Second agent']) assert.ok(prompt.includes(part), `no "${part}"`);
    return `Generated prompt with ${prompt.length} chars`;
  });
}

async function testP1WorkflowPatterns() {
  section('P1: WORKFLOW PATTERNS');

  await check('Knowledge', async () => {
    const kb = new Knowledge();
    // `store` takes text. `add` takes files, folders and addresses.
    await kb.store('test document', { userId: 'user-1' });
    const found = await kb.search('test', { userId: 'user-1' });
    assert.deepEqual(found.results.map((r) => r.text), ['test document']);
    return `Added document, search returned ${found.results.length} result`;
  });

  // `Parallel`, `Route` and `If` are steps of a flow. They do not run by themselves.
  await check('Parallel', async () => {
    const flow = new AgentFlow({
      steps: [new Parallel([(input: string) => `Agent1: ${input}`, (input: string) => `Agent2: ${input}`])],
    });
    const { output, results: steps } = await flow.run('test input');
    assert.deepEqual(steps.map((step) => step.output), ['Agent1: test input', 'Agent2: test input']);
    return `Ran ${steps.length} steps in parallel: ${JSON.stringify(output)}`;
  });

  await check('Route', async () => {
    const flow = new AgentFlow({
      steps: [
        (input: string) => (input.includes('1') ? 'route1' : 'route2'),
        new Route({ route1: [() => 'Took route 1'], route2: [() => 'Took route 2'] }),
      ],
    });
    assert.equal((await flow.run('test 1')).output, 'Took route 1');
    assert.equal((await flow.run('test 2')).output, 'Took route 2');
    return 'Routed both inputs to the right step';
  });

  await check('Session', () => {
    const session = new Session();
    session.addMessage({ role: 'user', content: 'Hello' });
    session.set('key', 'value');
    assert.equal(session.getMessages().length, 1);
    assert.equal(session.get('key'), 'value');
    return `Session ID: ${session.id}, messages: ${session.getMessages().length}, state: ${session.get('key')}`;
  });

  await check('Chunking', () => {
    const chunking = new Chunking({ chunkSize: 25, overlap: 0 });
    const chunks = chunking.chunk('This is a test. This is another test. And one more test.');
    assert.ok(chunks.length > 1);
    return `Split into ${chunks.length} chunks`;
  });

  await check('If', async () => {
    const step = new If('{{value}} > 5', [() => 'then result'], [() => 'else result']);
    assert.equal((await new AgentFlow({ steps: [step], variables: { value: 10 } }).run('go')).output, 'then result');
    assert.equal((await new AgentFlow({ steps: [step], variables: { value: 3 } }).run('go')).output, 'else result');
    return 'Both branches work';
  });

  await check('when', async () => {
    const step = when('{{value}} > 5', [() => 'then result'], [() => 'else result']);
    assert.ok(step instanceof If);
    assert.equal((await new AgentFlow({ steps: [step], variables: { value: 10 } }).run('go')).output, 'then result');
    return 'when() makes an If step';
  });
}

async function testP2ContextTelemetry() {
  section('P2: CONTEXT & TELEMETRY');

  await check('ContextManager', () => {
    const manager = new ContextManager();
    manager.add('Hello', 'user');
    const messages = manager.buildMessages();
    assert.deepEqual(messages, [{ role: 'user', content: 'Hello' }]);
    return `Added message, the model gets ${messages.length} message`;
  });

  await check('MCP', async () => {
    const server = createMCPServer({
      name: 'test-server',
      tools: [{
        name: 'greet',
        description: 'Greet someone',
        inputSchema: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] },
        handler: async ({ name }: { name: string }) => `Hello, ${name}!`,
      }],
    });
    await server.startHttp(0); // 0 = any free port
    const mcp = new MCP(server.url!);
    try {
      await mcp.initialize();
      const names = [...mcp].map((tool) => tool.name);
      assert.deepEqual(names, ['greet']);
      return `Connected to ${server.url}, tools: ${names.join(', ')}`;
    } finally {
      await mcp.close();
      await server.stop();
    }
  });

  await check('Telemetry Functions', () => {
    enable_telemetry();
    assert.ok(get_telemetry());
    disable_telemetry();
    enable_performance_mode();
    disable_performance_mode();
    cleanup_telemetry_resources();
    return 'Functions executed successfully';
  });
}

async function testP3DisplayCallbacks() {
  section('P3: DISPLAY CALLBACKS');

  const seen: string[] = [];
  const shows = (part: string) => {
    const last = seen[seen.length - 1] ?? '';
    assert.ok(last.includes(part), `the callback got "${last}"`);
    return `Callback got ${JSON.stringify(last)}`;
  };

  await check('register_display_callback', () => {
    register_display_callback((message: string) => { seen.push(message); });
    assert.equal(sync_display_callbacks().length, 1);
    return `Registered callback, total: ${sync_display_callbacks().length}`;
  });

  await check('async_display_callbacks', () => {
    register_display_callback(async () => {}, true);
    assert.equal(async_display_callbacks().length, 1);
    return `Async callbacks: ${async_display_callbacks().length}`;
  });

  await check('display_error', () => {
    display_error('Test error message');
    return shows('Test error message');
  });

  await check('error_logs', () => {
    // `display_error` only shows an error. `logError` also keeps it.
    logError('Kept error message');
    assert.deepEqual(error_logs().map((entry) => entry.message), ['Kept error message']);
    return `Error logged, total errors: ${error_logs().length}`;
  });

  await check('display_generating', () => {
    display_generating('TestAgent', { metadata: { task: 'Test task' } });
    return shows('TestAgent');
  });

  await check('display_instruction', () => {
    display_instruction('Test instruction');
    return shows('Test instruction');
  });

  await check('display_interaction', () => {
    display_interaction('Agent1', 'Hello', 'Hello, how can I help?');
    return shows('how can I help');
  });

  await check('display_self_reflection', () => {
    display_self_reflection('TestAgent', 'Thinking...');
    return shows('Thinking...');
  });

  await check('display_tool_call', () => {
    display_tool_call('search', { query: 'test' }, 'results');
    return shows('search');
  });
}

async function testP3PluginFunctions() {
  section('P3: PLUGIN FUNCTIONS');

  const dir = mkdtempSync(join(tmpdir(), 'praisonai-plugins-'));
  const plugins = join(dir, 'plugins');

  await check('get_default_plugin_dirs', () => {
    const dirs = get_default_plugin_dirs();
    assert.ok(dirs.length > 0);
    return `Default dirs: ${dirs.join(', ')}`;
  });

  await check('ensure_plugin_dir', () => {
    const made = ensure_plugin_dir(plugins);
    assert.ok(made && existsSync(plugins));
    return `Result: ${made}`;
  });

  await check('get_plugin_template', () => {
    const template = get_plugin_template('my-plugin');
    assert.ok(template.includes('Plugin Name: my-plugin'));
    writeFileSync(join(plugins, 'my-plugin.js'), template);
    writeFileSync(join(plugins, 'other-plugin.js'), get_plugin_template('other-plugin'));
    return `Template length: ${template.length} chars`;
  });

  await check('load_plugin', () => {
    const plugin = load_plugin(join(plugins, 'my-plugin.js'));
    assert.equal(plugin?.name, 'my-plugin');
    return `Plugin loaded: ${plugin?.name}`;
  });

  await check('parse_plugin_header', () => {
    const header = parse_plugin_header(`
      /**
       * Plugin Name: test-plugin
       * Version: 1.0.0
       * Description: A test plugin
       */
    `);
    assert.equal(header?.name, 'test-plugin');
    assert.equal(header?.version, '1.0.0');
    return `Parsed: name=${header?.name}, version=${header?.version}`;
  });

  await check('discover_plugins', () => {
    const found = discover_plugins(plugins).map((plugin) => plugin.name).sort();
    assert.deepEqual(found, ['my-plugin', 'other-plugin']);
    return `Discovered: ${found.join(', ')}`;
  });

  await check('discover_and_load_plugins', () => {
    const loaded = discover_and_load_plugins([plugins]).map((plugin) => plugin.name);
    assert.ok(loaded.includes('other-plugin'));
    return `Loaded: ${loaded.join(', ')}`;
  });

  await check('get_plugin_manager', () => {
    const manager = get_plugin_manager();
    const names = manager.listPlugins().map((plugin) => plugin.name).sort();
    assert.deepEqual(names, ['my-plugin', 'other-plugin']);
    return `Plugins: ${names.join(', ')}`;
  });

  rmSync(dir, { recursive: true, force: true });
}

async function testP3TraceFunctions() {
  section('P3: TRACE & CONDITION FUNCTIONS');

  await check('evaluate_condition (boolean)', async () => {
    assert.equal(await evaluate_condition('true', {}), true);
    assert.equal(await evaluate_condition('false', {}), false);
    return 'true and false work';
  });

  await check('evaluate_condition (function)', async () => {
    const condition = (ctx: Record<string, any>) => ctx.value > 5;
    assert.equal(await evaluate_condition(condition, { value: 10 }), true);
    assert.equal(await evaluate_condition(condition, { value: 3 }), false);
    return 'value=10: true, value=3: false';
  });

  await check('evaluate_condition (expression)', async () => {
    assert.equal(await evaluate_condition('value > 5', { value: 10 }), true);
    assert.equal(await evaluate_condition('value > 5', { value: 3 }), false);
    return 'value > 5 works';
  });

  await check('get_dimensions', () => {
    assert.equal(get_dimensions('text-embedding-ada-002'), 1536);
    assert.equal(get_dimensions('text-embedding-3-large'), 3072);
    return `ada-002=1536, 3-large=3072, unknown=${get_dimensions('unknown-model')}`;
  });

  await check('track_workflow', async () => {
    const sink = new ContextListSink();
    const emitter = new ContextTraceEmitter();
    emitter.addSink(sink);
    const tracker = track_workflow('test-workflow', emitter);
    await tracker.start();
    await tracker.end('done');
    const events = sink.getEvents();
    assert.deepEqual(events.map((event) => event.data?.workflowName), ['test-workflow', 'test-workflow']);
    return `${events.length} events: ${events.map((event) => event.type).join(', ')}`;
  });

  await check('resolve_guardrail_policies', () => {
    const policies = resolve_guardrail_policies(['block-pii', { name: 'policy2', action: 'block' }]);
    assert.deepEqual(policies.map((policy) => policy.action), ['block', 'block']);
    return `Resolved ${policies.length} policies`;
  });

  await check('trace_context', () => {
    const context = trace_context({ name: 'test-trace' });
    assert.ok(context.traceId && context.spanId);
    return `Trace context created: ${context.metadata?.name}`;
  });
}

async function testRealAgentExecution() {
  section('REAL AGENT EXECUTION (with API)');

  await check('Agent (real API)', async () => {
    const agent = new Agent({
      name: 'TestAgent',
      instructions: 'You are a helpful assistant. Respond briefly.',
      llm: 'gpt-6-luna',
      verbose: false,
    });
    const response = await agent.start('Say "Hello from PraisonAI TypeScript!" and nothing else.');
    assert.ok(response);
    return response;
  });

  await check('CodeAgent (real API)', async () => {
    const agent = new CodeAgent({ name: 'TestCodeAgent', llm: 'gpt-6-luna', verbose: false });
    const code = await agent.generate('print hello world');
    assert.ok(code);
    return `generated=${code.substring(0, 30)}...`;
  });

  await check('VisionAgent (real API)', async () => {
    const agent = new VisionAgent({ name: 'TestVisionAgent', llm: 'gpt-6-luna', verbose: false });
    const description = await agent.describe(RED_SQUARE);
    assert.ok(description);
    return `description=${description.substring(0, 30)}...`;
  });
}

/** A red square of 64 x 64 pixels, so that no image has to be fetched. */
const RED_SQUARE = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAS0lEQVR42u3PQQkAAAgAsetfWiP4FgYrsKZeS0BAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEDgsqnc8OJg6Ln3AAAAAElFTkSuQmCC';

async function main() {
  console.log('PRAISONAI TYPESCRIPT - PARITY FEATURES');

  await testP0SpecializedAgents();
  await testP0HandoffFunctions();
  await testP1WorkflowPatterns();
  await testP2ContextTelemetry();
  await testP3DisplayCallbacks();
  await testP3PluginFunctions();
  await testP3TraceFunctions();

  // Only ask a real model if OPENAI_API_KEY is set
  if (process.env.OPENAI_API_KEY) {
    await testRealAgentExecution();
  } else {
    console.log('\n⚠️  Skipping real API test (OPENAI_API_KEY not set)');
  }

  section('SUMMARY');
  const failed = results.filter((result) => !result.passed);
  console.log(`Total: ${results.length}, passed: ${results.length - failed.length}, failed: ${failed.length}`);
  for (const { feature, details } of failed) console.log(`  - ${feature}: ${details}`);
  process.exitCode = failed.length > 0 ? 1 : 0;
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
