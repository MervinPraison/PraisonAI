/** {@link A2UI} on Google's A2UI SDK for JavaScript. Loaded by `A2UI.load()`. */
import { optionalImport } from '../utils/optional-import';
import { a2uiPart, A2UI_MIME_TYPE, type A2UIAdapter } from './a2ui';

const PACKAGES = { neededBy: 'A2UI', install: ['@a2ui/agent', '@a2ui/web_core'] };

/** One surface with a line of text and a button, for the prompt. */
const example = (version: string, catalogId: string) => [
  { version, createSurface: { surfaceId: 'greeting', catalogId } },
  {
    version,
    updateComponents: {
      surfaceId: 'greeting',
      components: [
        { id: 'root', component: 'Column', children: ['hello', 'go'] },
        { id: 'hello', component: 'Text', text: 'Welcome!' },
        { id: 'go', component: 'Button', child: 'go_text', action: { event: { name: 'start' } } },
        { id: 'go_text', component: 'Text', text: 'Start' },
      ],
    },
  },
];

export async function loadSdkAdapter(): Promise<A2UIAdapter> {
  const [sdk, v09, v10]: any[] = await Promise.all([
    // @ts-ignore - optional dependency
    optionalImport('@a2ui/agent', () => import('@a2ui/agent'), PACKAGES),
    // @ts-ignore - optional dependency
    optionalImport('@a2ui/web_core', () => import('@a2ui/web_core/v0_9/basic_catalog'), PACKAGES),
    // @ts-ignore - optional dependency
    optionalImport('@a2ui/web_core', () => import('@a2ui/web_core/catalogs/basic/v1'), PACKAGES),
  ]);
  const basic: Record<string, any> = { '0.9': v09.basicCatalog, '1.0': v10.basicCatalog };

  /** Knows the components, writes the prompt and checks answers. `catalogs` replace the basic one. */
  const processor = (version: string, catalogs?: unknown[] | null, examples?: object) => {
    const catalog = basic[version.replace(/^v/, '')];
    if (!catalog && !catalogs?.length) throw new Error(`A2UI ${version} is not supported; use ${Object.keys(basic).join(' or ')}.`);
    return new sdk.A2uiRequestProcessor(catalogs?.length ? catalogs : [catalog], examples, new sdk.DirectJsonFormatFactory());
  };

  return {
    createA2uiPart: a2uiPart,
    isA2uiPart: (part: any) => part?.metadata?.mimeType === A2UI_MIME_TYPE,
    parseA2uiResponse: (text) => {
      const version = /"version"\s*:\s*"v?1\./.test(text) ? '1.0' : '0.9';
      return processor(version).parseResponse(text)
        .map((part: any) => (part.type === 'a2ui' ? a2uiPart({ messages: part.a2ui }) : { text: part.text }));
    },
    getSchemaManager: (version = '0.9', catalogs, acceptsInlineCatalogs) => {
      if (acceptsInlineCatalogs) {
        throw new Error("A2UI.schemaManager: acceptsInlineCatalogs needs the renderer's capabilities; use resolveCatalogs() of @a2ui/agent.");
      }
      return processor(version, catalogs);
    },
    generateA2uiSystemPrompt: (role, workflow, ui, { version = '0.9', includeSchema = true, includeExamples = true } = {}) => {
      const { id, protocolVersion } = basic[version.replace(/^v/, '')] ?? {};
      const stated = protocolVersion === '0.9' ? 'v0.9' : protocolVersion;
      const examples = includeExamples && id ? { greeting: example(stated, id) } : undefined;
      let rules: string = processor(version, null, examples).promptSnippet;
      if (!includeSchema) rules = rules.replace(/---BEGIN A2UI JSON SCHEMA---[\s\S]*---END A2UI JSON SCHEMA---/, '');
      return [
        role,
        workflow && `## Workflow Description:\n${workflow}`,
        ui && `## UI Description:\n${ui}`,
        rules.trim(),
      ].filter(Boolean).join('\n\n');
    },
  };
}
