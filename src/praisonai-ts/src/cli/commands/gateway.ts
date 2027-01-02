/**
 * CLI command: gateway
 * Run the agents and chat bots of a gateway.yaml, or check that it can run.
 */

import type { GatewayConfig } from '../../gateway/config';
import { isOwnFile } from '../../utils/data-dir';
import { fail } from '../output/errors';
import { printPlainHelp } from '../output/help';
import { exitInvalidArgs } from '../runtime/exit';

export async function execute(args: string[], options: Record<string, unknown>): Promise<void> {
  const isJson = Boolean(options.output === 'json' || options.json);
  const [subcommand = 'help', ...rest] = args;
  if (subcommand === 'help') return showHelp(isJson);
  if (!['start', 'stop', 'status', 'doctor'].includes(subcommand)) exitInvalidArgs(`Unknown subcommand '${subcommand}'. Use: gateway start, gateway stop, gateway status, gateway doctor`);
  if (rest.length) exitInvalidArgs(`Unexpected '${rest[0]}'. ${['stop', 'status'].includes(subcommand) ? 'Name the gateway with --host and --port, or with --config' : `Name the file with --config ${rest[0]}`}`);
  try {
    if (subcommand === 'start') await start(options, isJson);
    else if (subcommand === 'stop' || subcommand === 'status') {
      const target = options.config === undefined ? options : { ...options, ...await addressIn(options) };
      if (subcommand === 'stop') await (await import('../features/gateway-process')).stopGateway(target, isJson);
      else await (await import('../features/gateway-status')).gatewayStatus(target, isJson);
    } else await doctor(options, isJson);
  } catch (error) {
    fail((error as Error).message, isJson);
  }
}

function addressOverrides(options: Record<string, unknown>): { host?: string; port?: number } {
  const port = options.port === undefined ? undefined : Number(options.port);
  if (port !== undefined && !(Number.isInteger(port) && port >= 0 && port <= 65535)) throw new Error('--port must be a number from 0 to 65535');
  return { host: options.host === undefined ? undefined : String(options.host), port };
}

async function read(options: Record<string, unknown>, onFile?: (path: string) => void): Promise<GatewayConfig & { file: string }> {
  const { findGatewayConfig, readGatewayConfig } = await import('../../gateway/config');
  const file = options.config === undefined ? findGatewayConfig() : String(options.config);
  if (!file) throw new Error('There is no gateway.yaml here. Name the file with --config');
  const config = await readGatewayConfig(file, {
    ...addressOverrides(options),
    onFile,
    findTool: async (name) => {
      const { isPath, loadTools, savedTools } = await import('../runtime/tools');
      // A saved tool goes before a built-in one of the same name, as in `run --tools`.
      if (savedTools().some((tool) => tool.name === name)) return (await loadTools(name))[0];
      const { loadTools: loadSdkTools } = await import('../../agent/features/toolsets');
      const known = await loadSdkTools([name]).catch(() => undefined);
      if (known?.[name]) return known[name];
      if (!isOwnFile(file) && name.split(',').some((one) => isPath(one.trim()))) {
        throw new Error('only the name of a tool works in this file. If you trust the tool, run "praisonai-ts tools add <file>" and write its name in place of the path.');
      }
      return (await loadTools(name))[0];
    },
  });
  return Object.assign(config, { file });
}

/** Where the gateway of `--config` listens. */
async function addressIn(options: Record<string, unknown>): Promise<{ host?: string; port?: number }> {
  const { readGatewayAddress } = await import('../../gateway/config');
  return readGatewayAddress(String(options.config), addressOverrides(options));
}

async function start(options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const readAt = Date.now();
  const config = await read(options);
  const { file, notes } = config;
  const { makeGateway } = await import('../../gateway/config');
  const gateway = makeGateway(config);
  if (config.options.approvalStore) {
    // Without this the tools ask on the terminal, and the store stays empty.
    const { setApprovalBackend } = await import('../../approval');
    setApprovalBackend(gateway.approvals);
    console.error('Note: Tools that need approval ask the operators connected to this gateway, not this terminal, because approval_store is set.');
  }
  for (const note of notes) console.error(`Note: ${note}`);

  // Log lines are short here (`shortLogLines`). What fails while the gateway runs is said nowhere else, so it keeps its reason.
  const { Logger } = await import('../../utils/logger');
  const { redactText } = await import('../../observability/redact');
  const short = Logger.getFormatter();
  if (short) {
    Logger.setFormatter({
      format: (record) => [short.format(record), record.context instanceof Error && redactText(record.context.message)].filter(Boolean).join(' '),
    });
  }

  let onHangUp = () => {};
  const stopped = new Promise<void>((resolve) => {
    process.once('SIGINT', resolve);
    process.once('SIGTERM', resolve);
    onHangUp = resolve;
  });
  const { startAlone } = await import('../features/gateway-process');
  const { followConfig } = await import('../runtime/gateway-reload');
  const unfollow = await followConfig({
    gateway, file, config, readAt, isJson, onHangUp, watch: !options['no-watch'], read: (onFile) => read({ ...options, config: file }, onFile),
  });
  const ended = stopped.then(() => {
    unfollow();
    return gateway.stop();
  });
  let release: (() => void) | void;
  try {
    // Ctrl+C counts as well while a platform does not answer.
    release = await Promise.race([startAlone(gateway), ended]);
  } catch (error) {
    unfollow();
    throw error;
  }
  if (!gateway.isRunning) {
    await ended;
    process.exit(0); // The question to the platform would hold up the end.
  }
  const url = `http://${gateway.host.includes(':') ? `[${gateway.host}]` : gateway.host}:${gateway.port}`;
  const channels = Object.fromEntries(Object.entries(gateway.health().channels as Record<string, { running: boolean }>).map(([name, { running }]) => [name, running]));
  if (isJson) {
    console.log(JSON.stringify({ success: true, file, url, agents: gateway.listAgents(), channels, hooks: gateway.listHooks() }));
  } else {
    console.log(`Gateway of ${file} is running at ${url}`);
    console.log(`  Agents: ${gateway.listAgents().join(', ')}`);
    for (const [name, running] of Object.entries(channels)) console.log(`  ${running ? '✓' : '✗'} ${name}${running ? '' : ' did not start'}`);
    for (const path of gateway.listHooks()) console.log(`  Hook: POST ${url}/hooks/${path}`);
    console.log('Press Ctrl+C to stop.');
  }
  await ended.finally(() => release?.());
}

/** Everything `start` would trip over, without running anything: the file, the packages, the address, and each token. */
async function doctor(options: Record<string, unknown>, isJson: boolean): Promise<void> {
  const { file, notes: all, problems: unusable, ...config } = await read(options);
  const notes = all.filter((note) => !unusable.includes(note));
  const { makeGateway } = await import('../../gateway/config');
  const { requireBindToken } = await import('../../utils/bind-guard');
  const { optionalImport } = await import('../../utils/optional-import');
  const gateway = makeGateway(config);
  const problems = [...unusable];
  const check = async (run: () => unknown): Promise<string | undefined> => {
    try {
      await run();
      return undefined;
    } catch (error) {
      return (error as Error).message;
    }
  };
  for (const problem of [
    // @ts-ignore - optional dependency
    await check(() => optionalImport('ws', () => import('ws'), { neededBy: 'The gateway' })),
    await check(() => config.options.authScopes || requireBindToken(gateway.host, config.options.authToken || process.env.GATEWAY_AUTH_TOKEN, {
      server: 'The gateway', hint: 'Set gateway.auth_token or gateway.auth_scopes in the file, or GATEWAY_AUTH_TOKEN',
    })),
  ]) if (problem) problems.push(problem);

  const channels = await Promise.all(Object.entries(config.channels).map(async ([name, bot]) => {
    let account = '';
    const error = await check(async () => {
      const adapter = await bot.adapter();
      await adapter['ready']();
      account = adapter.botName;
    });
    return { name, platform: bot.platform, ok: !error, error, account: account || undefined };
  }));
  const ok = !problems.length && channels.every((channel) => channel.ok);

  if (isJson) {
    console.log(JSON.stringify({ success: ok, file, agents: gateway.listAgents(), channels, hooks: gateway.listHooks(), problems, notes }, null, 2));
  } else {
    console.log(`Checked ${file}`);
    console.log(`  ✓ ${gateway.listAgents().length} agents: ${gateway.listAgents().join(', ')}`);
    for (const { name, platform, error, account } of channels) console.log(`  ${error ? '✗' : '✓'} ${name} (${platform}): ${error ?? `the token works${account ? `, for ${account}` : ''}`}`);
    for (const path of gateway.listHooks()) console.log(`  ✓ Hook /hooks/${path}`);
    for (const problem of problems) console.log(`  ✗ ${problem}`);
    for (const note of notes) console.log(`  Note: ${note}`);
    console.log(ok ? 'The gateway can start.' : 'Not everything will work.');
  }
  if (!ok) process.exitCode = 1;
}

function showHelp(isJson: boolean): void {
  const help = {
    command: 'gateway',
    description: 'Run the agents and chat bots of a gateway.yaml',
    subcommands: {
      start: 'Run the gateway until Ctrl+C or `gateway stop`, and use the file again when it changes or on SIGHUP',
      stop: 'End the gateway of --host (default: 127.0.0.1) and --port, or of the file in --config. On Windows it ends at once, without finishing its answers',
      status: 'Say whether the gateway of --host and --port, or of the file in --config, answers, since when, and which bots run. Exit code 0 when it is healthy',
      doctor: 'Check the file, the address and the token of each bot, without starting',
    },
    flags: {
      '--config': 'The file. Default: ./bot.yaml, ~/.praisonai/bot.yaml (PRAISONAI_BOT_CONFIG), ./gateway.yaml',
      '--host': 'Address to listen on, in place of the one in the file (default: 127.0.0.1)',
      '--port': 'Port, in place of the one in the file (default: GATEWAY_PORT, else 8765)',
      '--no-watch': 'With start: do not look for changes of the file. SIGHUP still works',
      '--force': 'With stop: end a gateway that does not end by itself within 10 seconds',
      '--json': 'Output in JSON format',
    },
    examples: ['praisonai-ts gateway doctor --config gateway.yaml', 'praisonai-ts gateway start --config gateway.yaml', 'praisonai-ts gateway stop --port 9000'],
  };
  printPlainHelp(isJson, help, 'Gateway - agents and chat bots of one file', [
    { label: 'Subcommands:', entries: help.subcommands },
    { label: 'Flags:', entries: help.flags },
    { label: 'Examples:', items: help.examples },
  ]);
}
