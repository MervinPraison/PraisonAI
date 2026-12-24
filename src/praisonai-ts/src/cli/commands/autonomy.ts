/**
 * CLI command: autonomy
 * Autonomy mode management for agent actions
 */

import { AutonomyManager, createAutonomyManager, MODE_POLICIES, type AutonomyMode } from '../features/autonomy-mode';
import { cliPath, readJson, writeJson } from '../runtime/local-store';
import { printPlainHelp } from '../output/help';

const file = () => cliPath('autonomy.json');

/** A manager in the saved mode. */
function getManager(): AutonomyManager {
  const { mode } = readJson<{ mode?: AutonomyMode }>(file(), {});
  return createAutonomyManager(mode && MODE_POLICIES[mode] ? { mode } : {});
}

export async function execute(args: string[], options: Record<string, unknown>): Promise<void> {
  const subcommand = args[0] || 'help';
  const isJson = Boolean(options.output === 'json' || options.json);

  switch (subcommand) {
    case 'status':
      await handleStatus(isJson);
      break;
    case 'set':
      await handleSet(args.slice(1), isJson);
      break;
    case 'policies':
      await handlePolicies(args.slice(1), isJson);
      break;
    case 'reset':
      await handleReset(isJson);
      break;
    case 'help':
    default:
      showHelp(isJson);
  }
}

async function handleStatus(isJson: boolean): Promise<void> {
  const mgr = getManager();
  const summary = mgr.getSummary();
  const mode = mgr.getMode();
  const actionCount = mgr.getActionCount();

  if (isJson) {
    console.log(JSON.stringify({
      success: true,
      mode,
      actionCount,
      policies: MODE_POLICIES[mode]
    }, null, 2));
  } else {
    console.log(summary);
  }
}

async function handleSet(args: string[], isJson: boolean): Promise<void> {
  const mode = args[0] as AutonomyMode;
  
  if (!mode || !['suggest', 'auto_edit', 'full_auto'].includes(mode)) {
    console.error('Error: Valid mode required (suggest, auto_edit, full_auto)');
    process.exit(1);
  }

  writeJson(file(), { mode });

  if (isJson) {
    console.log(JSON.stringify({ success: true, mode }));
  } else {
    console.log(`✓ Autonomy mode set to: ${mode}`);
    console.log('\nPolicies for this mode:');
    for (const policy of MODE_POLICIES[mode]) {
      const status = policy.requiresApproval ? '⚠️ requires approval' : '✓ auto-approved';
      console.log(`  ${policy.action}: ${status}`);
    }
  }
}

async function handlePolicies(args: string[], isJson: boolean): Promise<void> {
  const mode = (args[0] as AutonomyMode) || 'suggest';
  
  if (!['suggest', 'auto_edit', 'full_auto'].includes(mode)) {
    console.error('Error: Valid mode required (suggest, auto_edit, full_auto)');
    process.exit(1);
  }

  const policies = MODE_POLICIES[mode];

  if (isJson) {
    console.log(JSON.stringify({ success: true, mode, policies }, null, 2));
  } else {
    console.log(`Policies for mode: ${mode}\n`);
    for (const policy of policies) {
      const status = policy.requiresApproval ? '⚠️ requires approval' : '✓ auto-approved';
      console.log(`  ${policy.action.padEnd(20)} ${status}`);
    }
  }
}

async function handleReset(isJson: boolean): Promise<void> {
  writeJson(file(), { mode: 'suggest' });

  if (isJson) {
    console.log(JSON.stringify({ success: true, message: 'Autonomy state reset' }));
  } else {
    console.log('✓ Autonomy state reset');
    console.log('  Mode: suggest');
  }
}

function showHelp(isJson: boolean): void {
  const help = {
    command: 'autonomy',
    description: 'Autonomy mode management for agent actions',
    subcommands: {
      status: 'Show current autonomy status',
      set: 'Set autonomy mode',
      policies: 'Show policies for a mode',
      reset: 'Reset autonomy state'
    },
    modes: {
      suggest: 'Requires approval for most actions (default)',
      auto_edit: 'Auto-approves file edits, requires approval for others',
      full_auto: 'Auto-approves most actions (use with caution)'
    },
    flags: {
      '--json': 'Output in JSON format'
    },
    examples: [
      'praisonai-ts autonomy status',
      'praisonai-ts autonomy set suggest',
      'praisonai-ts autonomy set auto_edit',
      'praisonai-ts autonomy set full_auto',
      'praisonai-ts autonomy policies suggest',
      'praisonai-ts autonomy reset'
    ]
  };

  printPlainHelp(isJson, help, 'Autonomy - Agent action approval management', [
    { label: 'Subcommands:', entries: help.subcommands },
    { label: 'Modes:', entries: help.modes },
    { label: 'Examples:', items: help.examples }
  ]);
}
