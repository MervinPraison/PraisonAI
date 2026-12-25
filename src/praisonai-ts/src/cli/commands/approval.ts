/**
 * Approval command - Tool approval management for AI SDK v6 parity
 */

import { getApprovalManager } from '../../ai/tool-approval';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { handleCommandError } from '../output/errors';


export interface ApprovalOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  timeout?: number;
}

/** Requests and rules live in the memory of the program that asks; no other command can reach them. */
const ELSEWHERE = 'Approvals are answered by the program that runs the agent, not by another command.';

export async function execute(args: string[], options: ApprovalOptions): Promise<void> {
  const action = args[0] || 'status';
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'status':
        await showStatus(outputFormat);
        break;
      case 'pending':
        await showPending(outputFormat);
        break;
      case 'approve':
        await approveRequest(args[1], outputFormat);
        break;
      case 'deny':
        await denyRequest(args[1], outputFormat);
        break;
      case 'cancel':
        await cancelRequest(args[1], outputFormat);
        break;
      case 'cancel-all':
        await cancelAll(outputFormat);
        break;
      case 'auto-approve':
        await addAutoApprove(args.slice(1));
        break;
      case 'auto-deny':
        await addAutoDeny(args.slice(1));
        break;
      case 'interactive':
        await startInteractive();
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

async function showStatus(outputFormat: string): Promise<void> {
  const manager = getApprovalManager();
  const pending = manager.getPendingRequests();
  
  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      pendingCount: pending.length,
      pending: pending.map(r => ({
        requestId: r.requestId,
        toolName: r.toolName,
        timestamp: r.timestamp,
      })),
    }));
  } else {
    await pretty.heading('Approval Status');
    await pretty.plain(`Pending requests: ${pending.length}`);
    if (pending.length > 0) {
      await pretty.plain('\nPending:');
      for (const req of pending) {
        await pretty.plain(`  - ${req.toolName} (${req.requestId})`);
      }
    }
  }
}

async function showPending(outputFormat: string): Promise<void> {
  const manager = getApprovalManager();
  const pending = manager.getPendingRequests();
  
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ pending }));
  } else {
    if (pending.length === 0) {
      await pretty.plain('No pending approval requests');
      return;
    }
    
    await pretty.heading('Pending Approval Requests');
    for (const req of pending) {
      await pretty.plain(`\n🔐 ${req.toolName}`);
      await pretty.plain(`   ID: ${req.requestId}`);
      await pretty.plain(`   Input: ${JSON.stringify(req.input)}`);
      await pretty.plain(`   Time: ${new Date(req.timestamp).toISOString()}`);
      if (req.reason) {
        await pretty.plain(`   Reason: ${req.reason}`);
      }
    }
  }
}

async function approveRequest(requestId: string, outputFormat: string): Promise<void> {
  if (!requestId) {
    throw new Error('Request ID required. Usage: praisonai approval approve <requestId>');
  }
  
  const manager = getApprovalManager();
  manager.respond({
    requestId,
    approved: true,
    timestamp: Date.now(),
  });
  
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ requestId, approved: true }));
  } else {
    await pretty.success(`Approved request: ${requestId}`);
  }
}

async function denyRequest(requestId: string, outputFormat: string): Promise<void> {
  if (!requestId) {
    throw new Error('Request ID required. Usage: praisonai approval deny <requestId>');
  }
  
  const manager = getApprovalManager();
  manager.respond({
    requestId,
    approved: false,
    timestamp: Date.now(),
  });
  
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ requestId, approved: false }));
  } else {
    await pretty.success(`Denied request: ${requestId}`);
  }
}

async function cancelRequest(requestId: string, outputFormat: string): Promise<void> {
  if (!requestId) {
    throw new Error('Request ID required. Usage: praisonai approval cancel <requestId>');
  }
  
  const manager = getApprovalManager();
  if (!manager.getPendingRequests().some((request) => request.requestId === requestId)) {
    throw new Error(`No pending request with ID: ${requestId}. ${ELSEWHERE}`);
  }
  manager.cancel(requestId);
  
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ requestId, cancelled: true }));
  } else {
    await pretty.success(`Cancelled request: ${requestId}`);
  }
}

async function cancelAll(outputFormat: string): Promise<void> {
  const manager = getApprovalManager();
  const pending = manager.getPendingRequests();
  const count = pending.length;
  
  manager.cancelAll();
  
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ cancelled: count }));
  } else {
    await pretty.success(`Cancelled ${count} pending requests`);
  }
}

async function addAutoApprove(args: string[]): Promise<void> {
  const toolName = args[0];
  if (!toolName) {
    throw new Error('Tool name required. Usage: praisonai approval auto-approve <toolName>');
  }
  
  throw new Error(
    `No rule was added. ${ELSEWHERE} In that program, call getApprovalManager().addAutoApprove(${JSON.stringify(toolName)}).`
  );
}

async function addAutoDeny(args: string[]): Promise<void> {
  const toolName = args[0];
  if (!toolName) {
    throw new Error('Tool name required. Usage: praisonai approval auto-deny <toolName>');
  }
  
  throw new Error(
    `No rule was added. ${ELSEWHERE} In that program, call getApprovalManager().addAutoDeny(${JSON.stringify(toolName)}).`
  );
}

async function startInteractive(): Promise<void> {
  throw new Error(`There is nothing to wait for here. ${ELSEWHERE} With \`new Agent({ approval: true })\` it asks on its own terminal.`);
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'approval',
    description: 'Manage tool approval requests (AI SDK v6 parity)',
    subcommands: [
      { name: 'status', description: 'Show approval status' },
      { name: 'pending', description: 'List pending approval requests' },
      { name: 'approve <id>', description: 'Approve a pending request' },
      { name: 'deny <id>', description: 'Deny a pending request' },
      { name: 'cancel <id>', description: 'Cancel a pending request' },
      { name: 'cancel-all', description: 'Cancel all pending requests' },
      { name: 'auto-approve <tool>', description: 'How to auto-approve a tool in your program' },
      { name: 'auto-deny <tool>', description: 'How to auto-deny a tool in your program' },
      { name: 'interactive', description: 'How to be asked on the terminal' },
    ],
    examples: [
      'praisonai approval status',
      'praisonai approval pending',
      'praisonai approval approve abc123',
      'praisonai approval auto-approve readFile',
      'praisonai approval interactive',
    ],
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Approval Command');
    await pretty.plain('Manage tool approval requests for safe AI agent execution.\n');
    
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(20)} ${cmd.description}`);
    }
    
    await pretty.plain('\nExamples:');
    for (const ex of help.examples) {
      await pretty.plain(`  ${ex}`);
    }
  }
}
