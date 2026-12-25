import { runCli } from '../../helpers/run-cli';

it('knows every flag that the help of a command names', async () => {
  const { COMMANDS, getAllFlags } = await import('../../../src/cli/spec/cli-spec');
  for (const command of ['flow', 'git', 'n8n', 'scheduler', 'jobs', 'checkpoints', 'cost', 'autonomy', 'sandbox', 'external-agents', 'fast-context', 'repo-map']) {
    const { json } = await runCli(command, 'help', '--json');
    const known = [...getAllFlags(command), ...Object.values(COMMANDS[command].subcommands ?? {}).flatMap(({ flags = [] }) => flags)];
    const named = Object.keys(json.flags).map((flag) => flag.replace(/^--/, '').split(' ')[0]);
    expect({ command, unknown: named.filter((name) => !known.some((flag) => flag.name === name)) }).toEqual({ command, unknown: [] });
  }
});

it('a flag without a value does not take the next word', async () => {
  const { out } = await runCli('flow', 'show', '--status', 'Read,Write');
  expect(out).toContain('Write');
  expect(out).not.toContain('Validate');
});

it('an on/off option takes true or false, with = or as the next word', async () => {
  const { parseArgs } = await import('../../../src/cli');
  const read = (...argv: string[]) => {
    const { args, options } = parseArgs(argv);
    return { args, options };
  };
  for (const written of [['--json=true'], ['--json', 'true'], ['--json']]) {
    expect(read('chat', 'hi', ...written)).toEqual({ args: ['hi'], options: { json: true, output: 'json' } });
  }
  for (const written of [['--stream=false'], ['--stream', 'false'], ['-s', 'false']]) {
    expect(read('chat', ...written, 'hi')).toEqual({ args: ['hi'], options: { stream: false } });
  }
  expect(read('chat', 'hi', '--json=false')).toEqual({ args: ['hi'], options: { json: false } });
  // The only word that is left is the argument: `true` is a program too.
  expect(read('sandbox', 'check', '--json', 'true').args).toEqual(['true']);
  expect(read('chat', '--stream', '--', 'false', 'hi').args).toEqual(['false', 'hi']);
  expect(read('mcp', 'add', 'x', 'server', '--verbose', 'true').args).toEqual(['x', 'server', 'true']);
});

it.each([
  [['chat', 'hi', '--json=yes'], '--json=yes. The nearest is --json. '],
  [['chat', 'hi', '--no-stream'], '--no-stream. The nearest is --stream'],
  [['chat', 'hi', '--quiet'], '--quiet. The options are --verbose, --config'],
  [['chat', 'hi', '--agent-id', 'a'], '--agent-id. The options are'],
  [['cost', 'summary', '--jsn'], '--jsn. The nearest is --json'],
  [['chat', 'hi', '--output=json'], '--output=json. The nearest is --output <value>'],
  [['eval', 'accuracy', '--criteria', 'x'], '--criteria. The options are'],
  [['sandbox', 'exec', 'ls', '-l'], '-l. The options are'],
  [['--quiet', 'chat', 'hi'], '--quiet. "praisonai-ts help" shows'],
])('%j ends with exit code 2 and says what to write', async (argv, message) => {
  expect(await runCli(...argv)).toMatchObject({ code: 2, out: '', err: expect.stringContaining(`Error: Unknown option: ${message}`) });
  const { code, json } = await runCli(...argv, '--json');
  expect({ code, json }).toMatchObject({ code: 2, json: { success: false, error: { code: 'INVALID_FLAG' } } });
});

it.each([
  [['chat', 'hi', '--output', 'xml'], 'Unknown output format: xml. Use one of: json, text, pretty'],
  [['knowledge', 'list', '--output'], '--output requires a value: json, text, pretty'],
  [['chat', 'hi', '--model'], '--model requires a value'],
  [['chat', 'hi', '--db', '--memory'], '--db requires a value'],
  [['eval', 'judge', '--input'], '--input requires a value'],
])('%j ends with exit code 2 before anything is asked', async (argv, message) => {
  expect(await runCli(...argv)).toEqual(expect.objectContaining({ code: 2, out: '', err: `Error: ${message}\n` }));
});

it('knows every option that a command reads or its documentation names', async () => {
  const { unknownOption } = await import('../../../src/cli/runtime/run-command');
  const { parseArgs } = await import('../../../src/cli');
  for (const line of [
    'query-rewrite q --strategy multi_query --count 3 -m x', 'prompt-expand p --model x', 'guardrail check t --model x',
    'image analyze u --model x', 'research q --model x', 'auto t --model x', 'eval judge --input t --model x',
    'eval performance --prompt p --model x', 'eval reliability --prompt p -m x', 'vector list --store memory',
    'observability test --tool console', 'providers test --provider openai', 'agent hi --stream --session-id s',
    'jobs remote list --status running --session-id s --page 2', 'chat hi --db sqlite:./a.db --user-id u', 'chat hi -h',
    'mcp add fs npx -y server --root /tmp', 'sandbox exec -- ls -l',
  ]) {
    expect({ line, wrong: await unknownOption(parseArgs(line.split(' '))) }).toEqual({ line, wrong: undefined });
  }
});

it('takes only the first word for the subcommand', async () => {
  const { code, out, err } = await runCli('eval', 'results', 'list');
  expect({ code, out }).toEqual({ code: 2, out: '' });
  expect(err).toContain('Unknown subcommand: eval results');
});
