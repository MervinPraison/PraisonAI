/**
 * Plugins work in agents: their hooks fire around a real run against a scripted
 * HTTP model server, their tools are offered, and plugin files are found on disk.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';
import { sharedHooks } from '../../../src/hooks/manager';
import { pluginTools } from '../../../src/tools/agent-tools';
import {
  FunctionPlugin, Plugin, PluginHook, PluginManager, PluginType, disable, discoverAndLoadPlugins, discoverPlugins, enable,
  ensurePluginDir, getPluginManager, getPluginTemplate, isEnabled, loadPlugin, parsePluginHeader, parsePluginHeaderFromFile,
  type AgentPluginProtocol, type HookPluginProtocol, type LLMPluginProtocol, type ToolPluginProtocol,
} from '../../../src/plugins';

let mockHome = '/nonexistent';
jest.mock('os', () => ({ ...jest.requireActual('os'), homedir: () => mockHome }));

let server: ModelServer;
let manager: PluginManager;
beforeEach(async () => {
  server = await startModelServer([{ text: 'an answer', usage: { prompt: 5, completion: 2 } }]);
  manager = new PluginManager();
});
afterEach(async () => {
  jest.restoreAllMocks();
  await manager.shutdownAll();
  await getPluginManager().shutdownAll();
  for (const { name } of getPluginManager().listPlugins()) getPluginManager().unregister(name);
  await server.close();
  // Nothing stays behind for the next agent.
  expect(sharedHooks).toEqual([]);
  expect(pluginTools).toEqual([]);
});

const agent = (options: Record<string, unknown> = {}) =>
  new Agent({ name: 'Bot', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, ...options } as any);
const add = async (plugin: any, to = manager) => {
  to.register(plugin);
  expect(to.enable(plugin.name)).toBe(true);
  await to.initializeAll();
};

describe('plugins in agents', () => {
  it('the documented quick start: the hooks of an enabled plugin fire', async () => {
    const seen: unknown[] = [];
    const plugin = new Plugin({
      name: 'my-plugin', version: '1.0.0', description: 'Custom logging plugin',
      type: PluginType.HOOK, hooks: [PluginHook.BEFORE_AGENT, PluginHook.AFTER_AGENT],
    });
    plugin.onHook = (hook, ...args) => { seen.push([hook, args[0].response ?? args[0].prompt]); };
    manager.register(plugin);
    await agent().chat('one');
    expect(seen).toEqual([]);

    server.setScript([{ text: 'two' }, { text: 'three' }]);
    const bot = agent();
    manager.enable('my-plugin');
    await bot.chat('q');
    expect(seen).toEqual([['before_agent', 'q'], ['after_agent', 'two']]);

    manager.disable('my-plugin');
    await bot.chat('q');
    expect(seen).toHaveLength(2);
  });

  it('agent, LLM, hook and tool plugins of the documentation', async () => {
    const log: string[] = [];
    const agentPlugin: AgentPluginProtocol = {
      name: 'prompt-enhancer', version: '1.0.0', type: 'agent',
      beforeAgent: (_name, input) => `[Enhanced] ${input}`,
      afterAgent: (name, output) => `${name}: ${output.toUpperCase()}`,
    };
    const llmPlugin: LLMPluginProtocol = {
      name: 'token-counter', version: '1.0.0', type: 'llm',
      beforeLLM: (messages, options) => { log.push(`${options.model} ${messages.length}`); return { messages: [...messages, { role: 'user', content: 'P.S.' }], options }; },
      afterLLM: (response) => { log.push(`${response.usage?.total_tokens} tokens`); return response; },
    };
    const hookPlugin: HookPluginProtocol = {
      name: 'logger', version: '1.0.0', type: 'hook', hooks: [PluginHook.BEFORE_TOOL, PluginHook.AFTER_TOOL],
      handle(hook, context) { log.push(hook === PluginHook.BEFORE_TOOL ? `call ${context.toolName}` : `result ${context.result}`); },
    };
    const toolPlugin: ToolPluginProtocol = {
      name: 'calculator', version: '1.0.0', type: 'tool',
      execute: (input: { a: number; b: number }) => input.a * input.b,
      getSchema: () => ({
        name: 'multiply', description: 'Multiply two numbers',
        parameters: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] },
      }),
    };
    for (const plugin of [agentPlugin, llmPlugin, hookPlugin, toolPlugin]) await add(plugin);
    server.setScript([
      { tools: [{ name: 'multiply', args: { a: 6, b: 7 } }], usage: { prompt: 5, completion: 2 } },
      { text: 'it is 42', usage: { prompt: 9, completion: 1 } },
    ]);
    await expect(agent().chat('6 x 7?')).resolves.toBe('Bot: IT IS 42');
    expect(server.requests[0].toolNames).toEqual(['multiply']);
    expect(server.requests[0].messages.slice(1).map((m) => m.content)).toEqual(['[Enhanced] 6 x 7?', 'P.S.']);
    expect(server.requests[1].toolMessages[0].content).toBe('42');
    expect(log).toEqual(['gpt-4o-mini 2', '7 tokens', 'call multiply', 'result 42', 'gpt-4o-mini 4', '10 tokens']);
  });

  it('ON_START, ON_STOP and ON_ERROR, with initialize and shutdown', async () => {
    const log: string[] = [];
    class Watcher extends Plugin {
      initialize() { log.push('initialize'); }
      shutdown() { log.push('shutdown'); }
      onHook(hook: PluginHook, context: any) { log.push(`${hook} ${context.error ?? context.plugin}`); }
    }
    await add(new Watcher({ name: 'w', hooks: [PluginHook.ON_START, PluginHook.ON_STOP, PluginHook.ON_ERROR] }));
    await agent().chat('fine');
    server.setScript([{ status: 400, error: { message: 'bad' } }]);
    await expect(agent().chat('hi')).rejects.toThrow('bad');
    await manager.shutdownAll();
    expect(manager.isEnabled('w')).toBe(false);
    expect(log).toEqual(['initialize', 'on_start w', expect.stringMatching(/^on_error .*bad/), 'on_stop w', 'shutdown']);
  });

  it('null blocks, and a plugin that cannot start is disabled', async () => {
    await add(new FunctionPlugin({ name: 'gate', hooks: [PluginHook.BEFORE_AGENT], handler: () => null }));
    await expect(agent().chat('hi')).rejects.toThrow('blocked by an agent_start hook');
    manager.unregister('gate');

    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    manager.register({ name: 'bad', version: '1', hooks: [PluginHook.BEFORE_AGENT], initialize: async () => { throw new Error('no database'); }, onHook: () => null });
    manager.enable('bad');
    await expect(manager.initializeAll()).rejects.toThrow('no database');
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('no database'));
    expect(manager.isEnabled('bad')).toBe(false);
    await expect(agent().chat('hi')).resolves.toBe('an answer');
  });

  it("an agent's own tool wins over a plugin's of the same name", async () => {
    await add({ name: 'p', version: '1', type: 'tool', execute: () => 'plugin', getSchema: () => ({ name: 'lookup', parameters: { type: 'object', properties: {} } }) });
    server.setScript([{ tools: [{ name: 'lookup', args: {} }] }, { text: 'ok' }]);
    await agent({ tools: { lookup: { description: 'mine', parameters: { type: 'object', properties: {} }, execute: async () => 'mine' } } }).chat('hi');
    expect(server.requests[0].toolNames).toEqual(['lookup']);
    expect(server.requests[1].toolMessages[0].content).toBe('mine');
  });
});

describe('PluginManager', () => {
  it('fireHook passes the arguments through every enabled plugin', async () => {
    const plugin = (name: string) => new FunctionPlugin({ name, hooks: [PluginHook.BEFORE_TOOL], handler: (_hook, value, extra) => `${value}${name}${extra}` });
    for (const name of ['a', 'b', 'c']) manager.register(plugin(name));
    manager.enable('a');
    manager.enable('c');
    await expect(manager.fireHook(PluginHook.BEFORE_TOOL, 'x', '!')).resolves.toBe('xa!c!');
    expect(manager.fireHookSync(PluginHook.BEFORE_TOOL, 'x', '!')).toBe('xa!c!');
    manager.unregister('a');
    expect(manager.fireHookSync(PluginHook.BEFORE_TOOL, 'x', '!')).toBe('xc!');
  });

  it('FunctionPlugin takes fn, and runs it with execute()', () => {
    const greeter = new FunctionPlugin({ name: 'greeter', version: '1.0.0', fn: (name: string) => `Hello, ${name}!` });
    expect(greeter.execute('World')).toBe('Hello, World!');
    expect(() => new FunctionPlugin({ name: 'empty' })).toThrow('needs a `fn`');
    expect(() => manager.register({ name: 'nothing', version: '1' })).toThrow('at least one method');
  });
});

describe('plugin files', () => {
  let dir: string;
  const saved = { ...process.env };
  const cwd = process.cwd();
  const header = `/**\n * Plugin Name: weather-tools\n * Description: Weather: now and later\n * Version: 1.2.0\n * Author: Jo\n * Hooks: before_tool, after_tool\n * Dependencies: undici\n */\n`;
  const write = (file: string, name: string, head = '') => {
    fs.mkdirSync(path.dirname(path.join(dir, file)), { recursive: true });
    fs.writeFileSync(path.join(dir, file), `${head}globalThis.__ran = [...(globalThis.__ran ?? []), '${name}'];\n` +
      `module.exports = { name: '${name}', version: '1.0.0', hooks: ['before_agent'], onHook: (hook, context) => ({ ...context, prompt: context.prompt + ' [${name}]' }) };\n`);
    return path.join(dir, file);
  };
  beforeEach(() => {
    dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-plugins-')));
    process.chdir(dir);
    mockHome = path.join(dir, 'home');
    delete process.env.PRAISONAI_ALLOW_PROJECT_PLUGINS;
    delete process.env.PRAISONAI_ALLOW_PLUGIN_DISCOVERY;
    delete (globalThis as any).__ran;
  });
  afterEach(() => {
    process.env = { ...saved };
    process.chdir(cwd);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('discoverPlugins reads the headers and runs nothing', () => {
    const file = write('p/weather.js', 'weather-tools', header);
    write('p/plain.js', 'plain');
    write('p/_hidden.js', 'hidden', header);
    const expected = {
      name: 'weather-tools', version: '1.2.0', description: 'Weather: now and later', author: 'Jo',
      hooks: ['before_tool', 'after_tool'], dependencies: ['undici'], path: file,
    };
    expect(discoverPlugins(path.join(dir, 'p'))).toEqual([expected]);
    expect(parsePluginHeaderFromFile(file)).toEqual(expected);
    expect((globalThis as any).__ran).toBeUndefined();
  });

  it('parsePluginHeader reads front matter and leaves other files alone', () => {
    expect(parsePluginHeader('---\nname: "x-y"\nversion: 2\nhooks: [before_llm]\n---\n')).toEqual({ name: 'x-y', version: '2', hooks: ['before_llm'] });
    expect(parsePluginHeader('const text = "Plugin Name: no";')).toBeNull();
    expect(parsePluginHeader('/** @plugin my-tool */')?.name).toBe('my-tool');
  });

  it('loadPlugin and discoverAndLoadPlugins run them in agents', async () => {
    write('p/one.js', 'one');
    write('p/two.cjs', 'two');
    fs.writeFileSync(path.join(dir, 'p', 'broken.js'), 'throw new Error("kaput")');
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    expect(loadPlugin(path.join(dir, 'p', 'one.js'))?.name).toBe('one');
    expect(isEnabled('one')).toBe(true);
    expect(discoverAndLoadPlugins([path.join(dir, 'p')]).map((p) => p.name)).toEqual(['one', 'two']);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('kaput'));
    await agent().chat('hi');
    expect(server.requests[0].messages[1].content).toBe('hi [one] [two]');
  });

  it('a file that only exports tools is a plugin with those tools', async () => {
    fs.mkdirSync(path.join(dir, 'p'));
    fs.writeFileSync(path.join(dir, 'p', 'my-tools.js'), `${header}const { tool } = require(${JSON.stringify(path.join(__dirname, '../../../src/tools/decorator'))});
      const make = (name) => tool({ name, description: name, parameters: { type: 'object', properties: { city: { type: 'string' } } }, execute: async ({ city }) => 'Sunny in ' + city });
      exports.getWeather = make('get_weather');
      exports.getForecast = make('get_forecast');\n`);
    expect(discoverAndLoadPlugins([path.join(dir, 'p')]).map((p) => p.name)).toEqual(['weather-tools']);
    await agent().chat('hi');
    const { tools } = server.requests[0].body as any;
    expect(tools.map((one: any) => one.function.name)).toEqual(['get_weather', 'get_forecast']);
    expect(tools[0].function.parameters.properties).toEqual({ city: { type: 'string' } });
    getPluginManager().disable('weather-tools');
    expect(pluginTools).toEqual([]);
  });

  it('a Plugin class gives its tools with getTools()', async () => {
    class Tools extends Plugin {
      getTools() { return [{ name: 'now', description: 'time', parameters: { type: 'object', properties: {} }, execute: async () => '12:00' }]; }
    }
    getPluginManager().register(new Tools({ name: 'clock' }));
    getPluginManager().enable('clock');
    await agent().chat('hi');
    expect((server.requests[0].body as any).tools.map((one: any) => one.function.name)).toEqual(['now']);
  });

  it('a plugin of the project needs permission; one of the user does not', () => {
    const file = write('.praisonai/plugins/project.js', 'project');
    write('home/.praisonai/plugins/user.js', 'user');
    fs.mkdirSync(path.join(dir, 'elsewhere'));
    fs.symlinkSync(path.join(dir, '.praisonai', 'plugins'), path.join(dir, 'elsewhere', 'linked'));
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    expect(loadPlugin(file)).toBeNull();
    expect(loadPlugin(path.join(dir, 'elsewhere', 'linked', 'project.js'))).toBeNull();
    expect(discoverAndLoadPlugins().map((p) => p.name)).toEqual(['user']);
    expect((globalThis as any).__ran).toEqual(['user']);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('PRAISONAI_ALLOW_PROJECT_PLUGINS'));
    process.env.PRAISONAI_ALLOW_PROJECT_PLUGINS = 'true';
    expect(loadPlugin(file)?.name).toBe('project');
  });

  it('enable() discovers when allowed, and a list picks', async () => {
    write('.praisonai/plugins/a.js', 'a');
    write('home/.praisonai/plugins/b.js', 'b');
    enable();
    expect(getPluginManager().listPlugins()).toEqual([]);
    process.env.PRAISONAI_ALLOW_PLUGIN_DISCOVERY = 'true';
    enable();
    expect([isEnabled(), isEnabled('a'), isEnabled('b')]).toEqual([true, true, true]);
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    enable(['b', 'c']);
    expect([isEnabled('a'), isEnabled('b')]).toEqual([false, true]);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('"c"'));
    // Each file ran once, however often plugins are enabled.
    expect((globalThis as any).__ran.sort()).toEqual(['a', 'b']);
    disable();
    expect([isEnabled(), isEnabled('b')]).toEqual([false, false]);
  });

  it('the template is a plugin that loads', async () => {
    const target = path.join(dir, 'new', 'plugins');
    expect(ensurePluginDir(target)).toBe(true);
    const file = path.join(target, 'my-first.js');
    // The package itself is not installed here.
    fs.writeFileSync(file, getPluginTemplate('My-first').replace("'praisonai'", JSON.stringify(path.join(cwd, 'src', 'plugins', 'index.ts'))));
    expect(discoverPlugins(target)).toMatchObject([{ name: 'my-first', version: '1.0.0', hooks: ['before_agent'] }]);
    const log = jest.spyOn(console, 'log').mockImplementation(() => undefined);
    expect(loadPlugin(file)?.name).toBe('my-first');
    await agent().chat('hi');
    expect(log).toHaveBeenCalledWith('Before Bot:', 'hi');
  });
});
