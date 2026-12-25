/**
 * Session command - Conversations that later commands can read and continue
 */

import { isConversation, openStore, type CliStore } from '../runtime/local-store';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitMissingArg, exitWithError, handleCommandError } from '../output/errors';
import { randomUUID } from '../../utils/uuid';

export interface SessionOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  db?: string;
}

export async function execute(args: string[], options: SessionOptions): Promise<void> {
  const action = args[0] || 'list';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    const { store, place } = await openStore(options);

    switch (action) {
      case 'list':
        await listSessions(store, outputFormat, place);
        break;
      case 'create':
        await createSession(store, actionArgs, outputFormat, place, options.db);
        break;
      case 'get':
        await getSession(store, actionArgs, outputFormat);
        break;
      case 'delete':
        await deleteSession(store, actionArgs, outputFormat);
        break;
      case 'export':
        await exportSession(store, actionArgs, outputFormat);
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

async function listSessions(store: CliStore, outputFormat: string, place: string): Promise<void> {
  const sessions = [];
  for (const { id, createdAt } of (await store.listSessions(Number.MAX_SAFE_INTEGER)).filter(isConversation)) {
    sessions.push({ id, createdAt, messageCount: (await store.getMessages(id)).length });
  }

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      sessions,
      count: sessions.length,
      persistent: true
    }));
  } else {
    await pretty.heading('Sessions');
    await pretty.dim(`(${place})`);
    if (sessions.length === 0) {
      await pretty.info('No sessions found');
    } else {
      for (const session of sessions) {
        await pretty.plain(`  • ${session.id}`);
        await pretty.dim(`    Messages: ${session.messageCount}`);
      }
    }
    await pretty.newline();
    await pretty.info(`Total: ${sessions.length} sessions`);
  }
}

async function createSession(store: CliStore, args: string[], outputFormat: string, place: string, db?: string): Promise<void> {
  const sessionId = args[0] || `session_${randomUUID()}`;
  if (await store.getSession(sessionId)) {
    await exitWithError(outputFormat, `Session already exists: ${sessionId}`);
  }
  const now = Date.now();
  await store.createSession({ id: sessionId, createdAt: now, updatedAt: now });

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      created: true,
      sessionId,
      persistent: true
    }));
  } else {
    await pretty.success(`Session created: ${sessionId}`);
    await pretty.dim(`Saved in ${place}. Use it with: praisonai-ts chat "..." --session ${sessionId}${db ? ` --db ${place}` : ''}`);
  }
}

async function getSession(store: CliStore, args: string[], outputFormat: string): Promise<void> {
  const sessionId = args[0];
  if (!sessionId) {
    await exitMissingArg(outputFormat, 'Please provide a session ID');
  }

  const session = await store.getSession(sessionId);
  if (!session) return exitWithError(outputFormat, `Session not found: ${sessionId}`);

  const messages = await store.getMessages(sessionId);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      id: session.id,
      messages: messages.map((m) => ({
        role: m.role,
        content: m.content
      })),
      messageCount: messages.length,
      createdAt: session.createdAt
    }));
  } else {
    await pretty.heading(`Session: ${session.id}`);
    await pretty.plain(`Messages: ${messages.length}`);
    await pretty.newline();
    for (const msg of messages.slice(-10)) {
      const role = msg.role.toUpperCase();
      const text = msg.content ?? '';
      await pretty.plain(`  [${role}] ${text.substring(0, 100)}${text.length > 100 ? '...' : ''}`);
    }
  }
}

async function deleteSession(store: CliStore, args: string[], outputFormat: string): Promise<void> {
  const sessionId = args[0];
  if (!sessionId) {
    await exitMissingArg(outputFormat, 'Please provide a session ID');
  }

  if (!(await store.getSession(sessionId))) {
    await exitWithError(outputFormat, `Session not found: ${sessionId}`);
  }
  await store.deleteSession(sessionId);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ deleted: true, sessionId }));
  } else {
    await pretty.success(`Session deleted: ${sessionId}`);
  }
}

async function exportSession(store: CliStore, args: string[], outputFormat: string): Promise<void> {
  const sessionId = args[0];
  if (!sessionId) {
    await exitMissingArg(outputFormat, 'Please provide a session ID');
  }

  const session = await store.getSession(sessionId);
  if (!session) return exitWithError(outputFormat, `Session not found: ${sessionId}`);

  // Output as JSON regardless of format
  outputJson(formatSuccess({
    id: session.id,
    messages: await store.getMessages(sessionId),
    createdAt: session.createdAt
  }));
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'session',
    subcommands: [
      { name: 'list', description: 'List all sessions' },
      { name: 'create [id]', description: 'Create a new session' },
      { name: 'get <id>', description: 'Get session details' },
      { name: 'delete <id>', description: 'Delete a session' },
      { name: 'export <id>', description: 'Export session as JSON' },
      { name: 'help', description: 'Show this help' }
    ],
    options: [
      { name: '--db <url>', description: 'Use the sessions in this database (sqlite:./data.db) instead of the PraisonAI folder' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Session Command');
    await pretty.plain('Manage agent sessions\n');
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(20)} ${cmd.description}`);
    }
    await pretty.newline();
    await pretty.plain('Options:');
    for (const opt of help.options) {
      await pretty.plain(`  ${opt.name.padEnd(20)} ${opt.description}`);
    }
    await pretty.newline();
    await pretty.dim('Examples:');
    await pretty.dim('  praisonai-ts session create my-session');
    await pretty.dim('  praisonai-ts session list --db sqlite:./data.db');
  }
}
