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
