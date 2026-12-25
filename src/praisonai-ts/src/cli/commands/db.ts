/**
 * DB command - Database adapter management with full operations
 */

import { outputJson, formatSuccess, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { EXIT_CODES } from '../spec/cli-spec';
import { ERROR_CODES, handleCommandError } from '../output/errors';
import { randomUUID } from '../../utils/uuid';
import { redactText } from '../../observability/redact';

export interface DbOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

export async function execute(args: string[], options: DbOptions): Promise<void> {
  const action = args[0] || 'help';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'connect':
        await connectDb(actionArgs, options, outputFormat);
        break;
      case 'test':
        await testDb(actionArgs, options, outputFormat);
        break;
      case 'info':
        await showInfo(outputFormat);
        break;
      case 'adapters':
        await listAdapters(outputFormat);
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

async function connectDb(args: string[], options: DbOptions, outputFormat: string): Promise<void> {
  const dbUrl = args[0];

  if (!dbUrl) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.MISSING_ARG, 'Usage: db connect <url> (e.g., sqlite:./data.db)'));
    } else {
      await pretty.error('Usage: db connect <url>');
      await pretty.dim('Examples:');
      await pretty.dim('  db connect sqlite:./data.db');
      await pretty.dim('  db connect postgres://user:pass@host:5432/db');
      await pretty.dim('  db connect redis://localhost:6379');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  if (outputFormat !== 'json') {
    await pretty.info(`Connecting to: ${redactText(dbUrl)}`);
  }

  try {
    const { db } = await import('../../db');
    const adapter = db(dbUrl);

    const startTime = Date.now();
    // Support both initialize() and connect() for different adapters
    if (typeof (adapter as any).initialize === 'function') {
      await (adapter as any).initialize();
    } else if (typeof adapter.connect === 'function') {
      await adapter.connect();
    }
    const latency = Date.now() - startTime;

    if (outputFormat === 'json') {
      outputJson(formatSuccess({
        url: redactText(dbUrl),
        connected: true,
        latency_ms: latency
      }));
    } else {
      await pretty.success(`Connected successfully (${latency}ms)`);
      await pretty.dim(`URL: ${redactText(dbUrl)}`);
    }
  } catch (error: any) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.UNKNOWN, `Connection failed: ${error.message}`));
    } else {
      await pretty.error(`Connection failed: ${error.message}`);
    }
    process.exit(EXIT_CODES.RUNTIME_ERROR);
  }
}

async function testDb(args: string[], options: DbOptions, outputFormat: string): Promise<void> {
  const dbUrl = args[0] || 'sqlite::memory:';

  if (outputFormat !== 'json') {
    await pretty.info(`Testing database: ${redactText(dbUrl)}`);
  }

  try {
    const { db } = await import('../../db');
    const adapter = db(dbUrl);

    const startTime = Date.now();
    // Support both initialize() and connect() for different adapters
    if (typeof (adapter as any).initialize === 'function') {
      await (adapter as any).initialize();
    } else if (typeof adapter.connect === 'function') {
      await adapter.connect();
    }

    // Every step must work, and the message must come back as it was saved.
    const sessionId = `test_${randomUUID()}`;
    const now = Date.now();
    await adapter.createSession({ id: sessionId, createdAt: now, updatedAt: now, metadata: { test: true } });
    let messages;
    try {
      await adapter.saveMessage({ id: `msg_${randomUUID()}`, sessionId, role: 'user', content: 'Test message', createdAt: now });
      messages = await adapter.getMessages(sessionId);
      if (messages.length !== 1 || messages[0].content !== 'Test message') {
        throw new Error('the saved message did not come back');
      }
    } finally {
      await adapter.deleteSession(sessionId);
    }
    if (await adapter.getSession(sessionId)) throw new Error('the deleted session is still there');

    const latency = Date.now() - startTime;

    if (outputFormat === 'json') {
      outputJson(formatSuccess({
        url: redactText(dbUrl),
        status: 'passed',
        operations: ['initialize', 'createSession', 'addMessage', 'getMessages', 'deleteSession'],
        messageCount: messages.length,
        latency_ms: latency
      }));
    } else {
      await pretty.success(`All tests passed (${latency}ms)`);
      await pretty.plain('  ✓ Initialize');
      await pretty.plain('  ✓ Create session');
      await pretty.plain('  ✓ Add message');
      await pretty.plain(`  ✓ Get messages (${messages.length} retrieved)`);
      await pretty.plain('  ✓ Delete session');
    }
  } catch (error: any) {
    if (outputFormat === 'json') {
      outputJson(formatError(ERROR_CODES.UNKNOWN, `Test failed: ${error.message}`));
    } else {
      await pretty.error(`Test failed: ${error.message}`);
    }
    process.exit(EXIT_CODES.RUNTIME_ERROR);
  }
}

async function showInfo(outputFormat: string): Promise<void> {
  const info = {
    feature: 'Database Adapters',
    description: 'Database adapters for persistence and session storage',
    supported: [
      { protocol: 'sqlite:', description: 'SQLite database', example: 'sqlite:./data.db' },
      { protocol: 'postgres:', description: 'PostgreSQL, Neon, Supabase (needs pg)', example: 'postgres://user:pass@host:5432/db' },
      { protocol: 'mysql:', description: 'MySQL, MariaDB (needs mysql2)', example: 'mysql://user:pass@host:3306/db' },
      { protocol: 'libsql:', description: 'Turso', example: 'libsql://mydb.turso.io' },
      { protocol: 'redis:', description: 'Redis, Valkey, Upstash (needs redis)', example: 'redis://localhost:6379' }
    ],
    capabilities: [
      'Store conversation history',
      'Persist agent state',
      'Session management',
      'Message storage and retrieval'
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(info));
  } else {
    await pretty.heading('Database Adapters');
    await pretty.plain(info.description);
    await pretty.newline();
    await pretty.plain('Supported Databases:');
    for (const s of info.supported) {
      await pretty.plain(`  • ${s.protocol.padEnd(12)} ${s.description}`);
      await pretty.dim(`                   Example: ${s.example}`);
    }
  }
}

async function listAdapters(outputFormat: string): Promise<void> {
  const adapters = [
    { name: 'sqlite', description: 'SQLite database', available: true },
    { name: 'postgres', description: 'PostgreSQL, Neon, Supabase: npm install pg', available: true },
    { name: 'mysql', description: 'MySQL, MariaDB: npm install mysql2', available: true },
    { name: 'turso', description: 'Turso (libSQL)', available: true },
    { name: 'redis', description: 'Redis, Valkey, Upstash: npm install redis', available: true }
  ];

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ adapters }));
  } else {
    await pretty.heading('Database Adapters');
    for (const a of adapters) {
      await pretty.plain(`  ${a.available ? '✓' : '✗'} ${a.name.padEnd(15)} ${a.description}`);
    }
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'db',
    description: 'Database adapter management and testing',
    subcommands: [
      { name: 'connect <url>', description: 'Connect to a database' },
      { name: 'test [url]', description: 'Test database operations' },
      { name: 'adapters', description: 'List available adapters' },
      { name: 'info', description: 'Show database information' },
      { name: 'help', description: 'Show this help' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Database Command');
    await pretty.plain(help.description);
    await pretty.newline();
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(20)} ${cmd.description}`);
    }
    await pretty.newline();
    await pretty.dim('Examples:');
    await pretty.dim('  praisonai-ts db connect sqlite:./data.db');
    await pretty.dim('  praisonai-ts db test');
    await pretty.dim('  praisonai-ts db test postgres://user:pass@host:5432/db');
  }
}
