/** The search tool behind an Agent's `web` option. Its module loads with the first turn that needs it. */
import { getEnv } from '../../llm/openaiClientOptions';
import { loadToolFactory, type ToolsetTool } from './toolsets';

const VENDOR_TOOLS: Record<string, { module: string; entry: string }> = {
  tavily: { module: 'tavily', entry: 'tavilySearch' },
  exa: { module: 'exa', entry: 'exaSearch' },
  perplexity: { module: 'perplexity', entry: 'perplexitySearch' },
  parallel: { module: 'parallel', entry: 'parallelSearch' },
};
/** Plain HTTP, no package. `auto` tries every provider that is set up, down to the keyless ones. */
const BUILT_IN = ['auto', 'duckduckgo', 'searxng', 'brave'];

export const WEB_SEARCH_PROVIDERS: readonly string[] = [...Object.keys(VENDOR_TOOLS), ...BUILT_IN];

export type WebOption = true | string | { provider?: string; searchProvider?: string; [option: string]: unknown };

/** The tool for `web`, or undefined for a provider that is not known. */
export async function loadWebSearchTool(web: WebOption): Promise<ToolsetTool | undefined> {
  // searchProvider, search and fetch: the names of Python's WebConfig.
  const { provider: given, searchProvider, search: _search, fetch: _fetch, ...options }: Exclude<WebOption, true | string> =
    typeof web === 'object' ? web : { provider: web === true ? undefined : web };
  const provider = given ?? searchProvider ?? (getEnv('TAVILY_API_KEY') ? 'tavily' : 'auto');
  if (BUILT_IN.includes(provider)) {
    const webSearch = await loadToolFactory('local', 'web-search', 'webSearch');
    return webSearch({ ...options, ...(provider !== 'auto' && { providers: provider }) }) as ToolsetTool;
  }
  if (!Object.keys(VENDOR_TOOLS).includes(provider)) return undefined;
  const { module, entry } = VENDOR_TOOLS[provider];
  return (await loadToolFactory('builtins', module, entry))(typeof web === 'object' ? options : undefined) as ToolsetTool;
}
