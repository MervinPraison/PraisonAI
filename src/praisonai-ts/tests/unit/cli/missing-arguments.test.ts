/** What a command says and how it ends when an argument is missing or names nothing: text, JSON and exit code. */
import fs from 'fs';
import os from 'os';
import path from 'path';
import { runCli } from '../../helpers/run-cli';

const saved = { ...process.env };
let dir: string;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-missing-'));
  process.env.PRAISONAI_HOME = dir;
  process.env.NO_COLOR = '1';
});
afterEach(() => {
  process.env = { ...saved };
  fs.rmSync(dir, { recursive: true, force: true });
});

type Row = [line: string, exit: number, code: string, message: string, hint?: string];
it.each<Row>([
  ['cache set', 2, 'MISSING_ARGUMENT', 'Usage: cache set <key> <value>'],
  ['cache set key', 2, 'MISSING_ARGUMENT', 'Usage: cache set <key> <value>'],
  ['cache get', 2, 'MISSING_ARGUMENT', 'Usage: cache get <key>'],
  ['cache delete', 2, 'MISSING_ARGUMENT', 'Usage: cache delete <key>'],
  ['guardrail check', 2, 'MISSING_ARGUMENT', 'Please provide content to check'],
  ['image generate', 2, 'MISSING_ARGUMENT', 'Please provide a prompt for image generation'],
  ['image analyze', 2, 'MISSING_ARGUMENT', 'Please provide an image URL'],
  ['planning create', 2, 'MISSING_ARGUMENT', 'Please provide a name for the plan'],
  ['planning todo add', 2, 'MISSING_ARGUMENT', 'Please provide todo content'],
  ['router analyze', 2, 'MISSING_ARGUMENT', 'Please provide input to analyze'],
  ['skills validate', 2, 'MISSING_ARGUMENT', 'Please provide a skill path'],
  ['skills info', 2, 'MISSING_ARGUMENT', 'Please provide a skill name'],
  ['skills info nosuch', 1, 'UNKNOWN_ERROR', 'Skill not found: nosuch'],
  ['voice speak', 2, 'MISSING_ARGUMENT', 'Usage: voice speak <text>'],
  ['voice transcribe', 2, 'MISSING_ARGUMENT', 'Usage: voice transcribe <audio-file>'],
  ['voice transcribe nosuch.mp3', 1, 'UNKNOWN_ERROR', 'File not found: nosuch.mp3'],
  ['tools info nosuch', 1, 'TOOL_NOT_FOUND', 'Tool not found: nosuch', 'Use "praisonai-ts tools list" to see available tools\n'],
  ['tools add', 2, 'MISSING_ARGUMENT', 'Please provide a package name or path',
    'Usage: praisonai-ts tools add <package-name>\n       praisonai-ts tools add ./path/to/tool.js\n'],
  ['research', 2, 'MISSING_ARGUMENT', 'Please provide a research query', 'Usage: praisonai-ts research "What are the latest AI trends?"\n'],
  ['prompt-expand', 2, 'MISSING_ARGUMENT', 'Please provide a prompt to expand', 'Usage: praisonai-ts prompt-expand "your prompt"\n'],
  ['query-rewrite', 2, 'MISSING_ARGUMENT', 'Please provide a query to rewrite', 'Usage: praisonai-ts query-rewrite "your search query"\n'],
  ['auto', 2, 'MISSING_ARGUMENT', 'Please provide a topic for auto-generation', 'Usage: praisonai-ts auto "Create a research team"\n'],
  ['help nosuch', 2, 'INVALID_ARGUMENTS', 'Unknown command: nosuch', 'ℹ Run "praisonai-ts help" to see available commands\n'],
  ['embed text', 2, 'MISSING_ARGUMENT', 'Please provide text to embed', 'ℹ Usage: praisonai-ts embed text "Hello world"\n'],
  ['embed file', 2, 'MISSING_ARGUMENT', 'Please provide a file path', 'ℹ Usage: praisonai-ts embed file ./document.txt\n'],
  ['embed query', 2, 'MISSING_ARGUMENT', 'Please provide a query', 'ℹ Usage: praisonai-ts embed query "search text" --file embeddings.json\n'],
])('%s', async (line, exit, code, message, hint = '') => {
  expect(await runCli(...line.split(' '))).toMatchObject({ code: exit, out: hint, err: `✗ ${message}\n` });
  const asJson = await runCli(...line.split(' '), '--json');
  expect(asJson).toMatchObject({ code: exit, err: '' });
  expect(asJson.json).toEqual({ success: false, error: { code, message } });
});
