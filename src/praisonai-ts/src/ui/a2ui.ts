/**
 * A2UI integration facade.
 *
 * Python parity: praisonaiagents/ui/a2ui/__init__.py (and the adapter
 * signatures in praisonaiagents/ui/a2ui/adapter.py; `A2UI_MIME_TYPE` and
 * `A2UIToolResultProtocol` from praisonaiagents/ui/protocols.py).
 *
 * A2UI lets an agent answer with a user interface: messages that a renderer in
 * the browser or an app turns into cards, buttons and forms.
 *
 * - {@link sendA2uiMessages} is the tool an agent sends such messages with. The
 *   {@link A2A} and {@link AGUI} servers pass them on to their client.
 * - `createPart` and `isPart` wrap messages for A2A. Neither needs a package.
 * - `systemPrompt`, `parseResponse` and `schemaManager` use Google's A2UI SDK,
 *   as in Python: `npm install @a2ui/agent @a2ui/web_core`, then call
 *   {@link A2UI.load} once. An {@link A2UIAdapter} of your own can take its
 *   place with {@link A2UI.useAdapter}.
 *
 * @example
 * ```typescript
 * import { Agent, AGUI, sendA2uiMessages } from 'praisonai';
 *
 * // With the tool: the server passes the messages on.
 * const agent = new Agent({
 *   instructions: 'You book tables. Show the form with send_a2ui_messages: A2UI 0.9, first createSurface, then updateComponents.',
 *   tools: [sendA2uiMessages],
 * });
 * await new AGUI({ agent }).serve();
 * ```
 *
 * @example
 * ```typescript
 * import { A2UI, Agent } from 'praisonai';
 *
 * // With the A2UI SDK: the prompt makes the model write the messages into its
 * // answer, between <a2ui-json> tags, and parseResponse() takes them out.
 * await A2UI.load();
 * const agent = new Agent({ instructions: A2UI.systemPrompt('You book tables.', 'Answer with a form.') });
 * const parts = A2UI.parseResponse(await agent.chat('A table for two, please'));
 * const surfaces = parts.filter((part) => A2UI.isPart(part));
 * ```
 */
import { tool } from '../tools/decorator';

/** MIME type of an A2UI part on the A2A transport. Python parity: `A2UI_MIME_TYPE`. */
export const A2UI_MIME_TYPE = 'application/json+a2ui';

/**
 * Output shape from `send_a2ui_messages`, the integrator contract for any UI.
 * Python parity: `A2UIToolResultProtocol` (TypedDict, total=False); keys are
 * the wire keys, so they stay snake_case.
 */
export interface A2UIToolResultProtocol {
  mime_type?: string;
  messages?: Array<Record<string, unknown>>;
  a2ui_part?: Record<string, unknown> | unknown[];
}

/** Keyword arguments of {@link A2UI.systemPrompt}. Python parity: `generate_a2ui_system_prompt(*, ...)`. */
export interface A2UISystemPromptOptions {
  version?: string;
  includeSchema?: boolean;
  includeExamples?: boolean;
}

/**
 * The A2UI SDK surface the facade delegates to. Method names and parameters
 * mirror praisonaiagents/ui/a2ui/adapter.py.
 */
export interface A2UIAdapter {
  /** Wrap an A2UI payload for A2A transport (MIME: application/json+a2ui). */
  createA2uiPart(a2uiData: Record<string, unknown>): unknown;
  /** True if an A2A part contains A2UI data. */
  isA2uiPart(part: unknown): boolean;
  /** Parse and split LLM text into A2A parts (text + validated A2UI JSON). */
  parseA2uiResponse(text: string): unknown[];
  /** Create a schema manager for LLM system prompts and validation. */
  getSchemaManager(version?: string, catalogs?: unknown[] | null, acceptsInlineCatalogs?: boolean): unknown;
  /** Build an LLM system prompt with embedded A2UI schema and examples. */
  generateA2uiSystemPrompt(
    roleDescription: string,
    workflowDescription?: string,
    uiDescription?: string,
    options?: A2UISystemPromptOptions,
  ): string;
}

/** Thrown by the {@link A2UI} methods that need the A2UI SDK, or an adapter, before there is one. */
export class A2UINotInstalledError extends Error {
  constructor(method: string) {
    super(
      `A2UI.${method}: no A2UI adapter installed. ` +
        'Run `npm install @a2ui/agent @a2ui/web_core` and call `await A2UI.load()` first, ' +
        'or install your own with A2UI.useAdapter(adapter).',
    );
    this.name = 'A2UINotInstalledError';
    Object.setPrototypeOf(this, A2UINotInstalledError.prototype);
  }
}

let installedAdapter: A2UIAdapter | null = null;

function requireAdapter(method: string): A2UIAdapter {
  if (!installedAdapter) throw new A2UINotInstalledError(method);
  return installedAdapter;
}

/**
 * A2UI for agents: prompts, parsing and parts.
 * Python parity: `A2UI` in praisonaiagents/ui/a2ui/__init__.py.
 */
export class A2UI {
  /** Install (or, with `null`, remove) the adapter the facade delegates to. */
  static useAdapter(adapter: A2UIAdapter | null): void {
    installedAdapter = adapter;
  }

  /** Use Google's A2UI SDK, from `@a2ui/agent` and `@a2ui/web_core`. Keeps an adapter that is installed already. */
  static async load(): Promise<void> {
    if (installedAdapter) return;
    const { loadSdkAdapter } = await import('./a2ui-sdk');
    installedAdapter = await loadSdkAdapter();
  }

  /** Whether an adapter is currently installed. */
  static hasAdapter(): boolean {
    return installedAdapter !== null;
  }

  /** Wrap an A2UI payload for A2A transport. Python parity: `create_a2ui_part(a2ui_data)`. */
  static createPart(a2uiData: Record<string, unknown>): unknown {
    return installedAdapter ? installedAdapter.createA2uiPart(a2uiData) : a2uiPart(a2uiData);
  }

  /** True if an A2A part contains A2UI data. Python parity: `is_a2ui_part(part)`. */
  static isPart(part: unknown): boolean {
    if (installedAdapter) return installedAdapter.isA2uiPart(part);
    return (part as { metadata?: { mimeType?: unknown } } | null)?.metadata?.mimeType === A2UI_MIME_TYPE;
  }

  /** Parse LLM text into A2A parts. Python parity: `parse_a2ui_response(text)`. */
  static parseResponse(text: string): unknown[] {
    return requireAdapter('parseResponse').parseA2uiResponse(text);
  }

  /**
   * Create a schema manager. Python parity:
   * `get_schema_manager(version="0.9", catalogs=None, accepts_inline_catalogs=False)`.
   */
  static schemaManager(
    version: string = '0.9',
    catalogs: unknown[] | null = null,
    acceptsInlineCatalogs: boolean = false,
  ): unknown {
    return requireAdapter('schemaManager').getSchemaManager(version, catalogs, acceptsInlineCatalogs);
  }

  /**
   * Build an LLM system prompt with embedded A2UI schema and examples. As in
   * Python it asks for the messages in the answer, between `<a2ui-json>` tags,
   * where {@link A2UI.parseResponse} finds them; the tool {@link sendA2uiMessages}
   * does not need it.
   * Python parity: `generate_a2ui_system_prompt(role_description,
   * workflow_description="", ui_description="", *, version="0.9",
   * include_schema=True, include_examples=True)`.
   */
  static systemPrompt(
    roleDescription: string,
    workflowDescription: string = '',
    uiDescription: string = '',
    options: A2UISystemPromptOptions = {},
  ): string {
    const { version = '0.9', includeSchema = true, includeExamples = true } = options;
    return requireAdapter('systemPrompt').generateA2uiSystemPrompt(roleDescription, workflowDescription, uiDescription, {
      version,
      includeSchema,
      includeExamples,
    });
  }
}

/** An A2A data part that holds A2UI data. */
export const a2uiPart = (data: Record<string, unknown>) => ({ data, metadata: { mimeType: A2UI_MIME_TYPE } });

/** The A2UI messages in what a tool answered, or `undefined` when it holds none. */
export function a2uiMessagesOf(output: string): Array<Record<string, any>> | undefined {
  if (!output.includes(A2UI_MIME_TYPE)) return undefined;
  try {
    const result = JSON.parse(output);
    return result?.mime_type === A2UI_MIME_TYPE && Array.isArray(result.messages) ? result.messages : undefined;
  } catch {
    return undefined;
  }
}

/**
 * Tool that sends A2UI messages to the user's client.
 * Python parity: `send_a2ui_messages` in praisonaiagents/tools/a2ui_tools.py.
 */
export const sendA2uiMessages = tool({
  name: 'send_a2ui_messages',
  description:
    'Send A2UI messages to the connected client, which shows them as a user interface. ' +
    'Pass a list of A2UI messages such as createSurface and updateComponents.',
  parameters: {
    type: 'object',
    properties: { messages: { type: 'array', items: { type: 'object' }, description: 'The A2UI messages, in order' } },
    required: ['messages'],
  },
  execute: (input: unknown): A2UIToolResultProtocol => {
    const { messages } = input as { messages: Array<Record<string, unknown>> };
    return { mime_type: A2UI_MIME_TYPE, messages, a2ui_part: { messages } };
  },
});

// Module-level twins of the Python adapter functions, delegating to the facade.

/** Python parity: `create_a2ui_part`. */
export function createA2uiPart(a2uiData: Record<string, unknown>): unknown {
  return A2UI.createPart(a2uiData);
}

/** Python parity: `is_a2ui_part`. */
export function isA2uiPart(part: unknown): boolean {
  return A2UI.isPart(part);
}

/** Python parity: `parse_a2ui_response`. */
export function parseA2uiResponse(text: string): unknown[] {
  return A2UI.parseResponse(text);
}

/** Python parity: `get_schema_manager`. */
export function getSchemaManager(
  version: string = '0.9',
  catalogs: unknown[] | null = null,
  acceptsInlineCatalogs: boolean = false,
): unknown {
  return A2UI.schemaManager(version, catalogs, acceptsInlineCatalogs);
}

/** Python parity: `generate_a2ui_system_prompt`. */
export function generateA2uiSystemPrompt(
  roleDescription: string,
  workflowDescription: string = '',
  uiDescription: string = '',
  options: A2UISystemPromptOptions = {},
): string {
  return A2UI.systemPrompt(roleDescription, workflowDescription, uiDescription, options);
}
