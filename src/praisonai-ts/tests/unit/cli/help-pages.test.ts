/** The help and info pages of the commands: the same data as JSON and as text, with the layout of each command. */
import { runCli } from '../../helpers/run-cli';

const { FORCE_COLOR } = process.env;
beforeEach(() => { process.env.FORCE_COLOR = '1'; });
afterEach(() => {
  if (FORCE_COLOR === undefined) delete process.env.FORCE_COLOR;
  else process.env.FORCE_COLOR = FORCE_COLOR;
});

const bold = (text: string) => `\x1b[1m${text}\x1b[22m`;
const dim = (text: string) => `\x1b[90m${text}\x1b[39m`;
const table = (entries: { name: string; description: string }[], width: number) =>
  entries.map(({ name, description }) => `  ${name.padEnd(width)} ${description}`);

it.each<[string, number, string, string | undefined, string[]?]>([
  ['approval', 20, 'Approval Command', 'Manage tool approval requests for safe AI agent execution.', [
    '', 'Examples:', '  praisonai approval status', '  praisonai approval pending', '  praisonai approval approve abc123',
    '  praisonai approval auto-approve readFile', '  praisonai approval interactive']],
  ['context', 25, 'Context Command', 'Manage Agent context windows'],
  ['db', 20, 'Database Command', undefined, [
    '', dim('Examples:'), dim('  praisonai-ts db connect sqlite:./data.db'), dim('  praisonai-ts db test'),
    dim('  praisonai-ts db test postgres://user:pass@host:5432/db')]],
  ['graph-rag', 24, 'Graph RAG Command', undefined],
  ['handoff', 20, 'Handoff Command', undefined, [
    '', dim('Handoff is primarily a programmatic SDK feature. Use the SDK for full functionality.')]],
  ['hooks', 20, 'Hooks Command', 'Manage hooks and callbacks for agent operations', [
    '', 'Examples:', '  praisonai-ts hooks list', '  praisonai-ts hooks display-types --json', '  praisonai-ts hooks stats']],
  ['image', 30, 'Image Command', 'Generate and analyze images'],
  ['knowledge', 25, 'Knowledge Command', 'Manage knowledge base for RAG', [
    '', dim('Examples:'), dim('  praisonai-ts knowledge add "Important fact"'), dim('  praisonai-ts knowledge add ./docs'),
    dim('  praisonai-ts chat "What do the docs say?" --knowledge'), dim('  praisonai-ts knowledge list --db sqlite:./data.db')]],
  ['mcp', 25, 'MCP Command', 'Model Context Protocol server management', [
    '', 'list, run, resources, prompts and test also take a server that is not saved:',
    '  --command "npx -y @modelcontextprotocol/server-filesystem ."   or   --url https://example.com/mcp']],
  ['memory', 20, 'Memory Command', 'Manage agent memory storage', [
    '', dim('Examples:'), dim('  praisonai-ts memory add "Remember this"'), dim('  praisonai-ts memory list --db sqlite:./data.db')]],
  ['observability', 20, 'Observability Command', undefined, [
    '', dim('Examples:'), dim('  praisonai-ts observability list'), dim('  praisonai-ts observability doctor langfuse'),
    dim('  praisonai-ts observability test memory')]],
  ['planning', 25, 'Planning Command', 'Task planning and todo management'],
  ['reranker', 20, 'Reranker Command', undefined],
  ['router', 25, 'Router Command', 'Route requests to appropriate agents', [
    '', dim('Note: For full routing with agents, use the RouterAgent SDK class')]],
  ['session', 20, 'Session Command', 'Manage agent sessions', [
    '', dim('Examples:'), dim('  praisonai-ts session create my-session'), dim('  praisonai-ts session list --db sqlite:./data.db')]],
  ['skills', 20, 'Skills Command', 'Manage agent skills'],
  ['telemetry', 15, 'Telemetry Command', 'Usage monitoring and analytics'],
])('%s help', async (command, width, heading, description, end = []) => {
  const { data } = (await runCli(command, 'help', '--json')).json;
  expect((await runCli(command, 'help')).out.split('\n')).toEqual([
    '', bold(heading), '', description ?? data.description, '',
    'Subcommands:', ...table(data.subcommands, width),
    ...(data.flags ? ['', 'Flags:', ...table(data.flags, 20)] : []),
    ...(data.options ? ['', 'Options:', ...table(data.options, 20)] : []),
    ...end, '',
  ]);
});

it.each<[string, string, string, string[]?]>([
  ['observability', 'Observability', 'Providers:'],
  ['reranker', 'Reranker', 'Providers:'],
  ['vector', 'Vector Stores', 'Available Providers:'],
  ['graph-rag', 'Graph RAG', '', ['', dim('In a program:')]],
  ['handoff', 'Handoff Feature', '', ['', dim('Use the SDK for programmatic handoff configuration')]],
])('%s info', async (command, heading, label, end = []) => {
  const { data } = (await runCli(command, 'info', '--json')).json;
  const { out } = await runCli(command, 'info');
  const list = (title: string, items: string[]) => ['', title, ...items.map((item) => `  • ${item}`)];
  const expected = [
    '', bold(heading), '', data.description,
    ...(data.providers ? list(label, data.providers.map((one: any) => `${one.name}: ${one.description}`)) : []),
    ...(data.capabilities ? list('Capabilities:', data.capabilities) : []),
    ...end, ...(command === 'graph-rag' ? data.sdkUsage.split('\n') : []), '',
  ];
  expect(out.split('\n')).toEqual(expected);
});
