/**
 * A schema given as `output` of one call: `agent.start('...', { output: Person })`.
 *
 * The run itself works with text: history, memory, hooks, guardrails and events
 * see what the model wrote. A `TypedOutput` takes the place of the schema in the
 * options of that call and keeps what the check of the answer gave, so that the
 * caller gets the value and the schema runs once.
 */
import { GuardrailRetry } from '../../guardrails';
import { cutObjectError, invalidOutputError, refusedError } from '../../llm/answer-outcome';
import { checkAnswer, type CheckedAnswer } from '../../schema/check-answer';
import { isSchemaObject, jsonSchemaOf, looksLikeJsonSchema } from '../../schema/to-json-schema';
import { outOfResponseTemplate, type TemplateConfig } from '../features/templates';
import { runScopeOf, withRunScope } from '../run-scope';
import type { AgentEvent, AgentStreamOptions, StopReason } from '../simple';

/** Options of a call whose answer has to fit a schema. */
export interface AgentAnswerOptions<TSchema> extends Omit<AgentStreamOptions, 'output' | 'outputJson' | 'outputPydantic'> {
  /**
   * What the answer has to be, or what this call prints:
   * - a schema (zod, another Standard Schema or a JSON Schema): the call gives the checked value, e.g. `{ output: z.object({ age: z.number() }) }`.
   *   An answer that does not fit throws, unless `maxGuardrailRetries` of the Agent lets the model try again.
   * - a preset name or a file name: the call prints or saves the text and gives it back, e.g. `{ output: 'silent' }`.
   */
  output: TSchema;
}

/**
 * What a model has written so far of a `T`. Nothing of it is checked, and a default or
 * a transform of the schema is not applied: only `event.output` of `finish` is the answer.
 *
 * Every field may still be missing, a list may still grow, and the last string may be cut.
 * A date is the text that the model writes. A model that does not keep to the schema can
 * also write a field of another type.
 */
export type PartialAnswer<T> = 0 extends 1 & T ? any
  : T extends string | number | boolean | null | undefined ? T
    : T extends bigint ? number
      : T extends Date ? string
        : T extends readonly (infer One)[] ? PartialAnswer<One>[]
          : T extends object ? { [Field in keyof T]?: PartialAnswer<T[Field]> }
            : unknown;

/**
 * The events of a call whose answer has to fit a schema: `finish` also has the checked value.
 * `partial` has what was written before that; `TWritten` is the type that the schema takes.
 */
export type AgentAnswerEvent<TOutput, TWritten = TOutput> = 0 extends 1 & TOutput
  ? AgentEvent // for `any`: a subclass whose `streamEvents()` gives plain events still compiles
  : Exclude<AgentEvent, { type: 'finish' | 'partial' }>
    | { type: 'partial'; partial: PartialAnswer<TWritten> }
    | { type: 'finish'; text: string; output: TOutput };

/** What `fitAnswer()` needs to know of a turn. */
export interface AnswerToFit {
  answerSchema?: Record<string, any> | TypedOutput;
  /** The provider has read the answer as JSON and found a string. */
  answerDecoded?: boolean;
  stopReason: StopReason | null;
}

export class TypedOutput {
  /** The schema as the model, and a managed backend, get it. */
  readonly json: Record<string, any>;
  /** Hears, for each request, what is written of the answer so far. None of it is checked. */
  onPartial?: (partial: unknown) => void;
  private checked?: { text: string; value: unknown; isString?: boolean };

  /** `templates`: of the agent, whose `response` may stand around the answer that a caller gets. */
  constructor(readonly schema: any, private readonly templates?: TemplateConfig) {
    this.json = jsonSchemaOf(schema);
  }

  /** For one request: takes the text of the answer, and tells `onPartial`. `undefined` when nobody listens. */
  get watchObject(): (() => Promise<(piece: string) => void>) | undefined {
    const { json, onPartial } = this;
    return onPartial && (async () => (await import('../../schema/partial-json')).watchJson(json, onPartial));
  }

  /** Stands for the schema in the key of the response cache. */
  toJSON(): unknown {
    return this.json;
  }

  async check(answer: string, decoded?: boolean): Promise<CheckedAnswer> {
    // Without a `type` a string would fit as well, and a wrong object would pass as its text.
    const { type, properties, required, additionalProperties } = this.json ?? {};
    const isObject = !type && (properties ?? required ?? additionalProperties) !== undefined;
    const checked = await checkAnswer(this.schema, answer, decoded && !isObject);
    if ('text' in checked) this.checked = { ...checked, isString: decoded && !isObject };
    return checked;
  }

  /** Whether a cached answer fits. Schemas that look the same as JSON may still check different things. */
  async accepts(answer: string): Promise<boolean> {
    return 'text' in await this.checkAgain(outOfResponseTemplate(this.templates, answer));
  }

  /**
   * The value of the answer that the caller gets. Checked here is only a text that
   * was not checked before: from a managed backend, or changed by a guardrail or a hook.
   */
  async read(answer: string): Promise<any> {
    const text = outOfResponseTemplate(this.templates, answer);
    if (this.checked?.text === text) return this.checked.value;
    const checked = await this.checkAgain(text);
    if ('problem' in checked) throw invalidOutputError(checked.problem, answer);
    // The caller of the turn reads the same text once more.
    this.checked = { text, value: checked.value };
    return checked.value;
  }

  /** What {@link read} makes its value of: JSON can hold it, and the schema can read it again. */
  async readJson(answer: string): Promise<unknown> {
    await this.read(answer);
    const { text, isString } = this.checked!;
    if (isString) return text;
    try {
      // A string without its quotes can look like other JSON.
      if ('text' in await checkAnswer(this.schema, text)) return JSON.parse(text);
    } catch { /* it is a string */ }
    return text;
  }

  /** Whether a provider had decoded this text is not known any more. */
  private async checkAgain(answer: string): Promise<CheckedAnswer> {
    const checked = await this.check(answer);
    if ('text' in checked) return checked;
    const asString = await this.check(answer, true);
    return 'text' in asString ? asString : checked;
  }
}

const JSON_TYPES = ['object', 'array', 'string', 'number', 'integer', 'boolean', 'null'];

function isJsonSchema(value: unknown): boolean {
  if (!looksLikeJsonSchema(value)) return false;
  // `{ type: 'json_schema', json_schema: {...} }` is the `response_format` of OpenAI.
  return value.type === undefined || [value.type].flat().every((type) => JSON_TYPES.includes(type));
}

/** `options` with the schema in `output` read. Throws when it is an object that is no schema. */
export function withTypedOutput<T extends object>(options: T, templates?: TemplateConfig): T {
  const { output, outputJson, outputPydantic } = options as Record<string, any>;
  if (!isSchemaObject(output) && !isJsonSchema(output)) {
    const fields = output && Object.values(output).some(isSchemaObject);
    throw new TypeError(fields
      ? 'output of a call must be one schema: wrap the fields, as in z.object({ ... })'
      : 'output of a call must be a schema (zod, another Standard Schema or a JSON Schema), a preset name or a file name. Give settings such as { verbose: true } to the Agent');
  }
  if (outputJson || outputPydantic) throw new TypeError('Give a call one schema: as output, outputJson or outputPydantic');
  let typed: TypedOutput;
  try {
    typed = new TypedOutput(output, templates);
  } catch (error) {
    throw new TypeError(`output: cannot turn the schema into JSON Schema: ${(error as Error).message}`);
  }
  const read = { ...options, output: typed };
  const scope = runScopeOf(options);
  return scope ? withRunScope(read, scope) : read;
}

/** The answer as text that fits its schema. One that does not goes back to the model like a rejected guardrail. */
export async function fitAnswer(turn: AnswerToFit, answer: string): Promise<string> {
  const { answerSchema: schema, answerDecoded } = turn;
  const checked = await (schema instanceof TypedOutput ? schema.check(answer, answerDecoded) : checkAnswer(schema, answer, answerDecoded));
  if ('text' in checked) return checked.text;
  if (turn.stopReason === 'length_truncated') throw cutObjectError(answer);
  if (turn.stopReason === 'content_filtered') throw refusedError(answer);
  throw Object.assign(new GuardrailRetry(checked.problem), { cause: invalidOutputError(checked.problem, answer) });
}
