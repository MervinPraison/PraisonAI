/**
 * MCP command - Model Context Protocol management
 */

import { connectMcp, findMcpServer, isRemote, listMcpServers, openMcpTools, removeMcpServer, saveMcpServer, type SavedMcpServer } from '../runtime/mcp-servers';
import { isRunning, runInForeground, stopRunning } from '../runtime/foreground';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { ERROR_CODES, exitMissingArg, exitWithError, handleCommandError } from '../output/errors';
import { EXIT_CODES } from '../spec/cli-spec';

export interface MCPOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  /** A server that is not saved: the program with its arguments, or an address. */
  command?: string;
  url?: string;
  /** Name of a saved server. */
  server?: string;
  tool?: string;
  /** JSON object for the tool. */
  args?: string;
  transport?: string;
}

export async function execute(args: string[], options: MCPOptions): Promise<void> {
  const action = args[0] || 'list';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'list':
        if (options.command || options.url) await listServerTools(await chooseServer(options, undefined, outputFormat), options, outputFormat);
        else await listServers(outputFormat);
        break;
      case 'add':
        await addServer(actionArgs, outputFormat);
        break;
      case 'remove':
        await removeServer(actionArgs, outputFormat);
        break;
      case 'tools':
        await listServerTools(await chooseServer(options, actionArgs[0], outputFormat), options, outputFormat);
        break;
      case 'run':
        await runTool(actionArgs, options, outputFormat);
        break;
      case 'resources':
      case 'prompts':
        await listOffered(action, await chooseServer(options, actionArgs[0], outputFormat), options, outputFormat);
        break;
      case 'test':
      case 'info':
        await showServer(await chooseServer(options, actionArgs[0], outputFormat), options, outputFormat);
        break;
      case 'start':
        await startServer(actionArgs, outputFormat);
        break;
      case 'stop':
        await stopServer(actionArgs, outputFormat);
        break;
      case 'help':
      default:
        await showHelp(outputFormat);
        break;
    }
  } catch (error) {
    await handleCommandError(outputFormat, error);
  }
}

async function listServers(outputFormat: string): Promise<void> {
  const servers = listMcpServers().map((server) =>
    ({ name: server.name, command: server.command, args: server.args, ...headerNames(server), status: isRemote(server) ? 'remote' : isRunning(server.name) ? 'running' : 'stopped' }));

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      servers,
      count: servers.length
    }));
  } else {
    await pretty.heading('MCP Servers');
    if (servers.length === 0) {
      await pretty.info('No MCP servers registered');
      await pretty.dim('Run "praisonai-ts mcp add <name> <command>" to add a server');
    } else {
      for (const server of servers) {
        const statusIcon = server.status === 'running' ? '🟢' : server.status === 'remote' ? '🌐' : '⚪';
        await pretty.plain(`  ${statusIcon} ${server.name}`);
        await pretty.dim(`    Command: ${server.command} ${(server.args || []).join(' ')}`);
        if (server.headers) await pretty.dim(`    Headers: ${server.headers.join(', ')}`);
      }
    }
    await pretty.newline();
    await pretty.info(`Total: ${servers.length} servers`);
  }
}

/** What may be shown of the headers: their names. */
const headerNames = ({ headers }: SavedMcpServer): { headers?: string[] } => (headers ? { headers: Object.keys(headers) } : {});

/** `--header KEY=VALUE` (or `KEY: VALUE`), as often as needed: all that can follow the address of a remote server. */
async function readHeaders(args: string[], outputFormat: string): Promise<Record<string, string> | undefined> {
  const refuse = (message: string) =>
    exitWithError(outputFormat, message, { code: ERROR_CODES.INVALID_ARGS, exitCode: EXIT_CODES.INVALID_ARGUMENTS });
  const headers: Record<string, string> = {};
  for (let i = 0; i < args.length; i += 2) {
    if (args[i] !== '--header' && args[i] !== '-H') return refuse(`A remote server does not take ${args[i]}. After the address only --header KEY=VALUE is possible.`);
    const [, name, value] = /^([^=:]+)[=:]([^]*)$/.exec(args[i + 1] ?? '') ?? [];
    try {
      new Headers([[name.trim(), value.trim()]]);
    } catch {
      return refuse(`${args[i]} needs KEY=VALUE, such as "Authorization=Bearer ...".`);
    }
    headers[name.trim()] = value.trim();
  }
  return args.length > 0 ? headers : undefined;
}

async function addServer(args: string[], outputFormat: string): Promise<void> {
  const name = args[0];
  const command = args[1];
  const serverArgs = args.slice(2);

  if (!name || !command) {
    await exitMissingArg(outputFormat, 'Please provide server name and command: praisonai-ts mcp add <name> <command> [args...]');
  }

  const remote = isRemote({ command });
  const headers = remote ? await readHeaders(serverArgs, outputFormat) : undefined;
  const server = {
    name,
    command,
    args: !remote && serverArgs.length > 0 ? serverArgs : undefined
  };
  await saveMcpServer({ ...server, headers });
  const shown = headerNames({ ...server, headers });

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ added: true, server: { ...server, ...shown } }));
  } else {
    await pretty.success(`MCP server added: ${name}`);
    await pretty.dim(`Command: ${[command, ...(server.args ?? [])].join(' ')}`);
    if (shown.headers) await pretty.dim(`Headers: ${shown.headers.join(', ')}`);
  }
}

async function removeServer(args: string[], outputFormat: string): Promise<void> {
  const name = args[0];
  if (!name) {
    return exitMissingArg(outputFormat, 'Please provide server name');
  }

  const removed = await removeMcpServer(name);
  if (!removed) return exitWithError(outputFormat, `Server not found: ${name}`);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ removed, name }));
  } else {
    await pretty.success(`MCP server removed: ${name}`);
  }
}

/** The server that `--command`, `--url`, `--server` or the name says. */
async function chooseServer(options: MCPOptions, name: string | undefined, outputFormat: string): Promise<SavedMcpServer> {
  for (const flag of ['command', 'url', 'server'] as const) {
    if (options[flag] !== undefined && typeof options[flag] !== 'string') await exitMissingArg(outputFormat, `--${flag} needs a value`);
  }
  if (options.url) {
    if (!isRemote({ command: options.url })) await exitWithError(outputFormat, `--url needs an http or https address: ${options.url}`);
    return { name: options.url, command: options.url };
  }
  if (options.command) {
    const { parseCommandParts } = await import('../features/sandbox-executor');
    const { cmd: command, args } = parseCommandParts(options.command);
    return { name: command, command, args };
  }
  const wanted = options.server ?? name;
  if (!wanted) return exitMissingArg(outputFormat, 'Please provide a server: a name from "mcp add", --command "<program>" or --url <address>');
  return findMcpServer(wanted) ?? exitWithError(outputFormat, `Server not found: ${wanted}`);
}

/** Connect as an agent would, and show what the server offers. */
async function listServerTools(server: SavedMcpServer, options: MCPOptions, outputFormat: string): Promise<void> {
  const { tools, close } = await openMcpTools(server, options.transport);
  await close();
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ server: server.name, tools: tools.map((tool) => ({ name: tool.name, description: tool.description })), count: tools.length }));
  } else {
    await pretty.heading(`Tools of ${server.name}`);
    for (const tool of tools) await pretty.plain(`  • ${tool.name}: ${tool.description}`);
    await pretty.newline();
    await pretty.info(`Total: ${tools.length} tools`);
  }
}

async function runTool(args: string[], options: MCPOptions, outputFormat: string): Promise<void> {
  const name = options.tool ?? args[0];
  if (!name || typeof name !== 'string') return exitMissingArg(outputFormat, 'Please provide a tool: praisonai-ts mcp run <tool> --server <name> --args \'{"path": "."}\'');
  let input: Record<string, unknown> = {};
  if (options.args !== undefined) {
    try {
      input = JSON.parse(options.args);
    } catch {
      return exitMissingArg(outputFormat, `--args is not valid JSON: ${options.args}`);
    }
  }
  const server = await chooseServer(options, undefined, outputFormat);
  const { client, close } = await connectMcp(server, options.transport);
  const result = await client.callTool({ name, arguments: input }).finally(close);
  const content = (result.content ?? []) as Array<{ type: string; text?: string }>;
  const said = content.map((part) => (part.type === 'text' ? part.text : `[${part.type}]`)).join('\n');
  if (result.isError) return exitWithError(outputFormat, said || `${name} failed`);
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ server: server.name, tool: name, content, ...(result.structuredContent ? { structuredContent: result.structuredContent } : {}) }));
  } else {
    console.log(said);
  }
}

/** `resources` or `prompts` of a server. */
async function listOffered(what: 'resources' | 'prompts', server: SavedMcpServer, options: MCPOptions, outputFormat: string): Promise<void> {
  const { client, close } = await connectMcp(server, options.transport);
  const items: Array<{ name: string; uri?: string; description?: string }> = [];
  try {
    if (client.getServerCapabilities()?.[what]) {
      const seen = new Set<string>();
      for (let cursor: string | undefined; ;) {
        const page = what === 'resources' ? await client.listResources({ cursor }) : await client.listPrompts({ cursor });
        items.push(...((page as Record<string, unknown>)[what] as typeof items));
        cursor = page.nextCursor;
        if (!cursor || seen.has(cursor)) break;
        seen.add(cursor);
      }
    }
  } finally {
    await close();
  }
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ server: server.name, [what]: items, count: items.length }));
  } else {
    await pretty.heading(`${what === 'resources' ? 'Resources' : 'Prompts'} of ${server.name}`);
    for (const { name, uri, description } of items) await pretty.plain(`  • ${uri ? `${uri} (${name})` : name}${description ? `: ${description}` : ''}`);
    await pretty.newline();
    await pretty.info(`Total: ${items.length} ${what}`);
  }
}

/** Connect, and say what answered. */
async function showServer(server: SavedMcpServer, options: MCPOptions, outputFormat: string): Promise<void> {
  const { client, close } = await connectMcp(server, options.transport);
  const about = client.getServerVersion();
  const offers = Object.keys(client.getServerCapabilities() ?? {});
  await close();
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ server: server.name, connected: true, name: about?.name, version: about?.version, offers }));
  } else {
    await pretty.success(`Connected to ${server.name}`);
    await pretty.plain(`  Name: ${about?.name} ${about?.version}`);
    await pretty.plain(`  Offers: ${offers.join(', ') || 'nothing'}`);
  }
}

async function startServer(args: string[], outputFormat: string): Promise<void> {
  const name = args[0];
  if (!name) {
    return exitMissingArg(outputFormat, 'Please provide server name');
  }

  const server = findMcpServer(name);
  if (!server) return exitWithError(outputFormat, `Server not found: ${name}`);

  if (isRemote(server)) return exitWithError(outputFormat, `${name} is a remote server: there is nothing to start here`);

  // The server speaks MCP on stdin and stdout, so what is said here goes to stderr.
  process.exitCode = await runInForeground(name, server.command, server.args ?? [], () => {
    if (outputFormat === 'json') console.error(JSON.stringify(formatSuccess({ started: true, server })));
    else console.error(`MCP server running: ${name} (Ctrl+C or "praisonai-ts mcp stop ${name}" ends it).\nVariables such as API keys are passed on when PRAISONAI_SHELL_ENV_ALLOWLIST names them.`);
  });
}

async function stopServer(args: string[], outputFormat: string): Promise<void> {
  const name = args[0];
  if (!name) {
    return exitMissingArg(outputFormat, 'Please provide server name');
  }

  const server = findMcpServer(name);
  if (!server) return exitWithError(outputFormat, `Server not found: ${name}`);

  if (!(await stopRunning(name))) return exitWithError(outputFormat, `Server is not running: ${name}`);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ stopped: true, server }));
  } else {
    await pretty.success(`MCP server stopped: ${name}`);
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'mcp',
    description: 'Model Context Protocol server management',
    subcommands: [
      { name: 'list', description: 'List registered MCP servers' },
      { name: 'add <name> <cmd> [args]', description: 'Add an MCP server: a program, or the address of a remote server with --header KEY=VALUE' },
      { name: 'remove <name>', description: 'Remove an MCP server' },
      { name: 'tools <name>', description: 'Connect to an MCP server and list its tools' },
      { name: 'run <tool>', description: 'Run one tool: --server <name>, --args <json>' },
      { name: 'resources <name>', description: 'List the resources of a server' },
      { name: 'prompts <name>', description: 'List the prompts of a server' },
      { name: 'test <name>', description: 'Connect to a server and show what it offers (also: info)' },
      { name: 'start <name>', description: 'Run an MCP server here until it is stopped' },
      { name: 'stop <name>', description: 'Stop an MCP server' },
      { name: 'help', description: 'Show this help' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('MCP Command');
    await pretty.plain('Model Context Protocol server management\n');
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(25)} ${cmd.description}`);
    }
    await pretty.newline();
    await pretty.plain('list, run, resources, prompts and test also take a server that is not saved:');
    await pretty.plain('  --command "npx -y @modelcontextprotocol/server-filesystem ."   or   --url https://example.com/mcp');
  }
}
