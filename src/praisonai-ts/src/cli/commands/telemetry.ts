/**
 * Telemetry command - Usage monitoring and analytics
 */

import { countsUsage, telemetryOptedOut } from '../../telemetry/switch';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitWithError, handleCommandError } from '../output/errors';


export interface TelemetryOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

export async function execute(args: string[], options: TelemetryOptions): Promise<void> {
  const action = args[0] || 'status';
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'enable':
        await reportSwitch(true, outputFormat);
        break;
      case 'disable':
        await reportSwitch(false, outputFormat);
        break;
      case 'status':
        await showStatus(outputFormat);
        break;
      case 'clear':
        if (outputFormat === 'json') {
          outputJson(formatSuccess({ cleared: true, removed: 0 }));
        } else {
          await pretty.info('Nothing to clear: telemetry is not saved on this computer');
        }
        break;
      case 'export':
        await exportTelemetry(outputFormat);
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

/**
 * Telemetry is read from the environment by every program that uses the SDK, so
 * a command cannot switch it for the others. Say what it is, and how to change it.
 */
async function reportSwitch(wanted: boolean, outputFormat: string): Promise<void> {
  if (countsUsage() !== wanted) {
    await exitWithError(outputFormat, wanted
      ? telemetryOptedOut()
        ? 'Telemetry is turned off by the environment. Remove PRAISONAI_TELEMETRY_DISABLED, PRAISONAI_DISABLE_TELEMETRY, PRAISONAI_PERFORMANCE_DISABLED and DO_NOT_TRACK to turn it on.'
        : 'This command cannot turn telemetry on for other programs. Set PRAISONAI_TELEMETRY_ENABLED=true in your environment, or use new Agent({ telemetry: true }).'
      : 'This command cannot turn telemetry off for other programs. Set PRAISONAI_TELEMETRY_DISABLED=true in your environment.');
  }
  if (outputFormat === 'json') outputJson(formatSuccess({ enabled: wanted }));
  else await pretty.success(`Telemetry is ${wanted ? 'on' : 'off'}`);
}

async function showStatus(outputFormat: string): Promise<void> {
  const enabled = countsUsage();

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      enabled
    }));
  } else {
    await pretty.heading('Telemetry Status');
    await pretty.plain(`Enabled: ${enabled ? 'Yes' : 'No'}`);
    await pretty.plain('Counts stay in the program that runs the agents, unless it gives an endpoint.');
  }
}

async function exportTelemetry(outputFormat: string): Promise<void> {
  const enabled = countsUsage();

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      enabled,
      exportedAt: new Date().toISOString()
    }));
  } else {
    await pretty.plain(`Telemetry enabled: ${enabled}`);
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'telemetry',
    subcommands: [
      { name: 'status', description: 'Show telemetry status' },
      { name: 'enable', description: 'Check that telemetry is on, or say how to turn it on' },
      { name: 'disable', description: 'Check that telemetry is off, or say how to turn it off' },
      { name: 'clear', description: 'Clear collected telemetry data' },
      { name: 'export', description: 'Export telemetry data' },
      { name: 'help', description: 'Show this help' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Telemetry Command');
    await pretty.plain('Usage monitoring and analytics\n');
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(15)} ${cmd.description}`);
    }
  }
}
