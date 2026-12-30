/**
 * YAML Workflow Parser
 * Parse YAML workflow definitions into executable workflows
 */

import { AgentFlow, Task, TaskConfig, type AgentFlowConfig, type WorkflowContext } from './index';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import * as fs from 'fs';
import * as path from 'path';
import { chatInScope, noteContents, noteNamesake, noteStepAgent, type StepContents } from './loop-scope';
import { actionPrompt, fillTask, flowCondition, flowVariables, inputPrompt } from './step-prompt';
import { Logger } from '../utils/logger';
import { functionTool } from '../tools/agent-tools';
import { getTool } from '../tools/decorator';
import type { WorkflowHooksConfig } from '../hooks/workflow-hooks';
import { misspelt } from '../utils/misspelt';

export interface YAMLWorkflowDefinition {
  name: string;
  description?: string;
  version?: string;
  steps: YAMLStepDefinition[];
  metadata?: Record<string, any>;
}

export interface YAMLStepDefinition {
  name: string;
  type: 'agent' | 'tool' | 'condition' | 'parallel' | 'loop';
  agent?: string;
  tool?: string;
  input?: string | Record<string, any>;
  output?: string;
  condition?: string;
  onError?: 'fail' | 'skip' | 'retry';
  maxRetries?: number;
  /** Milliseconds. In the files of `YAMLWorkflowParser` and of the command line, `timeout` counts in seconds. */
  timeout?: number;
  steps?: YAMLStepDefinition[]; // For parallel/loop
  loopCondition?: string;
  maxIterations?: number;
}

export interface ParsedWorkflow {
  workflow: AgentFlow;
  definition: YAMLWorkflowDefinition;
  errors: string[];
}

// Whitelist of allowed step keys to prevent injection
const ALLOWED_STEP_KEYS = new Set([
  'type', 'agent', 'tool', 'input', 'output', 'condition',
  'onError', 'maxRetries', 'timeout', 'loopCondition', 'maxIterations',
]);

/** The keys that `parseYAMLWorkflow` did not take over, for `validateWorkflowDefinition`. */
const leftOut = new WeakMap<object, string[]>();

/**
 * Parse YAML string into workflow definition
 */
export function parseYAMLWorkflow(yamlContent: string): YAMLWorkflowDefinition {
  // SECURITY: If migrating to js-yaml, you MUST use:
  //   yaml.load(content, { schema: yaml.JSON_SCHEMA })
  // Never use yaml.load() with DEFAULT_SCHEMA — it enables arbitrary JS execution.
  const lines = yamlContent.split('\n');
  const result: YAMLWorkflowDefinition = {
    name: '',
    steps: []
  };

  let currentStep: Partial<YAMLStepDefinition> | null = null;
  let indent = 0;

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;

    const currentIndent = line.search(/\S/);
    
    // Parse key-value pairs
    const colonIndex = trimmed.indexOf(':');
    if (colonIndex === -1) continue;

    const key = trimmed.substring(0, colonIndex).trim();
    const value = plainValue(trimmed.substring(colonIndex + 1));

    if (currentIndent === 0) {
      // Top-level keys
      if (key === 'name') result.name = value;
      else if (key === 'description') result.description = value;
      else if (key === 'version') result.version = value;
      else if (key === 'steps') {
        // Steps array starts
        indent = currentIndent;
      }
    } else if (trimmed.startsWith('- name:')) {
      // New step
      if (currentStep && currentStep.name) {
        result.steps.push(currentStep as YAMLStepDefinition);
      }
      currentStep = {
        name: value,
        type: 'agent'
      };
    } else if (currentStep) {
      // Step properties — whitelist allowed keys to prevent injection
      if (!ALLOWED_STEP_KEYS.has(key)) {
        // Ignore unknown keys — do not allow arbitrary property injection
        leftOut.set(currentStep, [...(leftOut.get(currentStep) ?? []), key]);
        continue;
      }
      if (key === 'type') currentStep.type = value as any;
      else if (key === 'agent') currentStep.agent = value;
      else if (key === 'tool') currentStep.tool = value;
      else if (key === 'input') currentStep.input = value;
      else if (key === 'output') currentStep.output = value;
      else if (key === 'condition') currentStep.condition = value;
      else if (key === 'onError') currentStep.onError = value as any;
      else if (key === 'maxRetries') currentStep.maxRetries = parseInt(value);
      else if (key === 'timeout') currentStep.timeout = parseInt(value);
      else if (key === 'loopCondition') currentStep.loopCondition = value;
      else if (key === 'maxIterations') currentStep.maxIterations = parseInt(value);
    }
  }

  // Add last step
  if (currentStep && currentStep.name) {
    result.steps.push(currentStep as YAMLStepDefinition);
  }

  return result;
}

/** A value without its comment, and without the quotes when they are around all of it. */
function plainValue(raw: string): string {
  const value = stripYamlComment(raw).trim();
  return /^"(?:[^"\\]|\\.)*"$|^'(?:[^']|'')*'$/.test(value) ? unquoteYaml(value) : value;
}

/**
 * Create executable workflow from YAML definition
 */
export function createWorkflowFromYAML(
  definition: YAMLWorkflowDefinition,
  agents: Record<string, any> = {},
  tools: Record<string, any> = {}
): ParsedWorkflow {
  const errors: string[] = [];
  const workflow = new AgentFlow(definition.name);

  for (const stepDef of definition.steps) {
    try {
      const stepConfig = createStepConfig(stepDef, agents, tools, errors);
      if (stepConfig) {
        workflow.addStep(stepConfig);
      }
    } catch (error: any) {
      errors.push(`Error creating step ${stepDef.name}: ${error.message}`);
    }
  }

  return { workflow, definition, errors };
}

function createStepConfig(
  stepDef: YAMLStepDefinition,
  agents: Record<string, any>,
  tools: Record<string, any>,
  errors: string[]
): TaskConfig | null {
  const { name, type, agent, tool, onError, maxRetries, timeout, condition } = stepDef;

  let execute: any;
  let holds: StepContents | undefined;

  switch (type) {
    case 'agent':
      if (!agent) {
        errors.push(`Step ${name}: agent type requires 'agent' field`);
        return null;
      }
      const agentInstance = agents[agent];
      if (!agentInstance) {
        errors.push(`Step ${name}: agent '${agent}' not found`);
        return null;
      }
      holds = typeof agentInstance.chat === 'function' ? { agent: agentInstance } : { run: agentInstance };
      execute = async (input: any, context: WorkflowContext) => {
        if (typeof agentInstance.chat === 'function') {
          return chatInScope(agentInstance, typeof input === 'string' ? input : JSON.stringify(input), context);
        }
        return agentInstance(input);
      };
      break;

    case 'tool':
      if (!tool) {
        errors.push(`Step ${name}: tool type requires 'tool' field`);
        return null;
      }
      const toolInstance = tools[tool];
      if (!toolInstance) {
        errors.push(`Step ${name}: tool '${tool}' not found`);
        return null;
      }
      holds = { run: toolInstance.execute ?? toolInstance.run ?? toolInstance };
      execute = async (input: any) => {
        if (typeof toolInstance.execute === 'function') {
          return toolInstance.execute(input);
        }
        if (typeof toolInstance.run === 'function') {
          return toolInstance.run(input);
        }
        return toolInstance(input);
      };
      break;

    case 'condition':
      // The step is skipped when its condition is false.
      execute = async (input: any) => input;
      break;

    case 'parallel':
    case 'loop':
      errors.push(`Step ${name}: type '${type}' is not supported by createWorkflowFromYAML. Use YAMLWorkflowParser with a '${type}:' step`);
      return null;

    default:
      errors.push(`Step ${name}: unknown type '${type}'`);
      return null;
  }

  const template = stepDef.input;
  const run = execute;
  if (template) {
    execute = (input: any, context: WorkflowContext) => run(fillInput(template, input, context), context);
  }

  return {
    name,
    execute: noteContents(execute, { ...holds, type, template }),
    onError,
    maxRetries,
    timeout,
    output: stepDef.output ? { outputVariable: stepDef.output } : undefined,
    condition: stepCondition(condition, name),
  };
}

/** `condition:` of a step. `condition: false` is one too; without a value there is none. */
function stepCondition(condition: unknown, step: unknown): TaskConfig['condition'] {
  if (condition === undefined || condition === null || condition === '') return undefined;
  if (typeof condition === 'object') {
    warn(`Step '${step}': 'condition' has no effect, because it is not one comparison such as score >= 80. Use a 'route:' step to choose between steps`);
    return undefined;
  }
  return (context, input) => flowCondition(String(condition), context, input);
}

/** `input:` of a step, with `{{input}}`, `{{previous_output}}` and variables filled in. */
function fillInput(template: string | Record<string, any>, input: any, context: WorkflowContext): any {
  if (typeof template === 'string') return fillTask(template, input, context);
  return Object.fromEntries(Object.entries(template).map(([key, value]) =>
    [key, typeof value === 'string' ? fillTask(value, input, context) : value]));
}

/**
 * Load a workflow whose steps all start with `- name:` and have a `type`. For a file in
 * Python's format, with `- agent:` steps, patterns or `roles:`, use `new YAMLWorkflowParser().parseFile(path)`.
 */
export async function loadWorkflowFromFile(
  filePath: string,
  agents: Record<string, any> = {},
  tools: Record<string, any> = {},
  options: { basePath?: string; maxFileSizeBytes?: number } = {}
): Promise<ParsedWorkflow> {
  const fs = await import('fs/promises');

  // SECURITY: Prevent path traversal
  const normalizedPath = path.normalize(filePath);
  // Check for '..' as path segments (not just substring)
  const pathSegments = normalizedPath.split(path.sep);
  if (pathSegments.includes('..')) {
    throw new Error('Path traversal detected: ".." path segments are not allowed');
  }

  let effectivePath: string;
  // If basePath is specified, ensure resolvedPath stays within it
  if (options.basePath) {
    const resolvedBase = path.resolve(options.basePath);
    const resolvedFile = path.resolve(options.basePath, normalizedPath);
    if (!resolvedFile.startsWith(resolvedBase + path.sep) && resolvedFile !== resolvedBase) {
      throw new Error(`File path must be within base directory: ${options.basePath}`);
    }
    effectivePath = resolvedFile;
  } else {
    effectivePath = path.resolve(normalizedPath);
  }

  // SECURITY: Enforce file size limit (default 1 MB)
  const maxSize = options.maxFileSizeBytes ?? 1_048_576;
  const stat = await fs.stat(effectivePath);
  if (stat.size > maxSize) {
    throw new Error(`File too large: ${stat.size} bytes exceeds limit of ${maxSize} bytes`);
  }

  const content = await fs.readFile(effectivePath, 'utf-8');
  const definition = parseYAMLWorkflow(content);
  const parsed = createWorkflowFromYAML(definition, agents, tools);
  const written = stepsWritten(content);
  if (definition.steps.length < written) {
    parsed.errors.push(`${written - definition.steps.length} of ${written} step(s) in ${filePath} could not be read, as loadWorkflowFromFile() only knows `
      + "steps that start with '- name:'. For a file in Python's format, use new YAMLWorkflowParser().parseFile(path)");
  }
  return parsed;
}

/** How many steps, or tasks of roles, stand in the file. */
function stepsWritten(content: string): number {
  try {
    const data = parseYamlDocument(content) ?? {};
    if (Array.isArray(data.steps)) return data.steps.length;
    return Object.values<any>(data.roles ?? data.agents ?? {}).reduce((count, role) => count + Object.keys(role?.tasks ?? {}).length, 0);
  } catch {
    return 0;
  }
}

/**
 * Validate YAML workflow definition
 */
export function validateWorkflowDefinition(definition: YAMLWorkflowDefinition): string[] {
  const errors: string[] = [];

  if (!definition.name) {
    errors.push('Workflow must have a name');
  }

  if (!definition.steps || definition.steps.length === 0) {
    errors.push('Workflow must have at least one step');
  }

  const stepNames = new Set<string>();
  for (const step of definition.steps) {
    if (!step.name) {
      errors.push('Each step must have a name');
    } else if (stepNames.has(step.name)) {
      errors.push(`Duplicate step name: ${step.name}`);
    } else {
      stepNames.add(step.name);
    }

    const slip = unknownKeys(`Step '${step.name}'`, 'a step', [...Object.keys(step), ...(leftOut.get(step) ?? [])], ['name', 'steps', ...ALLOWED_STEP_KEYS]);
    if (slip) errors.push(slip);

    if (!step.type) {
      errors.push(`Step ${step.name}: must have a type`);
    }

    if (step.type === 'agent' && !step.agent) {
      errors.push(`Step ${step.name}: agent type requires 'agent' field`);
    }

    if (step.type === 'tool' && !step.tool) {
      errors.push(`Step ${step.name}: tool type requires 'tool' field`);
    }
  }

  return errors;
}


// ============================================================================
// Python parity: YAMLWorkflowParser class
// (praisonaiagents/workflows/yaml_parser.py)
// ============================================================================

import { Agent } from '../agent/simple';
import { onOff, unusedLimits, yamlLimits } from '../agent/features/yaml-limits';
import { Loop } from './loop';
import { Repeat, type RepeatContext } from './repeat';
import {
  If, Parallel, Route, Include, Pause,
  evaluateWorkflowCondition, substituteWorkflowVariables,
  type FlowStep, type ParallelOnFailure, type AgentLikeStep,
} from './patterns';

// ----------------------------------------------------------------------------
// Minimal block-YAML reader
//
// praisonai-ts has no YAML dependency, and the line-based parser above only
// understands the flat `- name:` step list. Workflow YAML needs nested maps and
// sequences (if/then/else, route tables, loop steps), so this reader covers the
// commonly used YAML subset: block maps and sequences, plain/quoted scalars,
// flow `[a, b]` / `{k: v}` collections, text over several lines, `|` / `>` block
// scalars, comments and document markers. Anchors, tags and multi-document streams
// are not supported.
// ----------------------------------------------------------------------------

interface YamlLine {
  /** 1-based line number for error messages. */
  no: number;
  indent: number;
  /** Content with trailing comment removed and whitespace trimmed. */
  text: string;
  /** Original line (used for block scalars). */
  raw: string;
  blank: boolean;
}

/**
 * Calls `visit` for every character outside quotes, until it returns true.
 * Returns the quote that is open at the end. The one in `don't` opens nothing.
 *
 * @param quote - the quote that is open at the start.
 */
function scanYaml(text: string, visit: (ch: string, i: number) => boolean | void, quote = ''): string {
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quote) {
      if ((ch === '\\' && quote === '"') || (ch === "'" && quote === ch && text[i + 1] === ch)) i++;
      else if (ch === quote) quote = '';
    } else if ((ch === '"' || ch === "'") && (i === 0 || /[\s[{,:]/.test(text[i - 1]))) quote = ch;
    else if (visit(ch, i)) break;
  }
  return quote;
}

function stripYamlComment(line: string, quote = ''): string {
  let end = line.length;
  scanYaml(line, (ch, i) => {
    if (ch !== '#' || (i > 0 && !/\s/.test(line[i - 1]))) return false;
    end = i;
    return true;
  }, quote);
  return line.slice(0, end);
}

/** The lines of a text that is written over several: one break is a space, an empty line is a break. */
const foldYaml = (lines: string[]): string => lines.map((line) => line || '\n').join(' ').replace(/ ?\n ?/g, '\n');

function isSequenceItem(text: string): boolean {
  return text === '-' || text.startsWith('- ');
}

/** Split `key: value` at the first unquoted `: ` (or trailing `:`). */
function splitYamlKeyValue(text: string): [string, string] | null {
  if (text.startsWith('[') || text.startsWith('{')) return null;
  let colon = -1;
  scanYaml(text, (ch, i) => {
    if (ch !== ':' || !(i + 1 === text.length || text[i + 1] === ' ' || text[i + 1] === '\t')) return false;
    colon = i;
    return true;
  });
  return colon < 0 ? null : [text.slice(0, colon).trim(), text.slice(colon + 1).trim()];
}

/** What a letter after a backslash stands for. Any other sign is itself. */
const YAML_ESCAPES: Record<string, string> = {
  n: '\n', t: '\t', r: '\r', 0: '\0', a: '\x07', b: '\b', e: '\x1b', f: '\f', v: '\v', N: '\x85', _: '\xa0', L: '\u2028', P: '\u2029',
};

function unquoteYaml(value: string): string {
  if (value.length >= 2 && value.startsWith('"') && value.endsWith('"')) {
    // PyYAML writes every letter outside of ASCII as \xE9, \u0BA4 or \U0001F600.
    return value.slice(1, -1).replace(/\\(?:x([\da-fA-F]{2})|u([\da-fA-F]{4})|U(0010[\da-fA-F]{4}|000[\da-fA-F]{5})|(.))/g, (_, x, u, long, c) => (
      c === undefined ? String.fromCodePoint(parseInt(x ?? u ?? long, 16)) : YAML_ESCAPES[c] ?? c));
  }
  if (value.length >= 2 && value.startsWith("'") && value.endsWith("'")) {
    return value.slice(1, -1).replace(/''/g, "'");
  }
  return value;
}

/** Split a flow collection body on top-level commas (respects quotes and nesting). */
function splitFlowItems(body: string): string[] {
  const items: string[] = [];
  let start = 0;
  let depth = 0;
  scanYaml(body, (ch, i) => {
    if (ch === '[' || ch === '{') depth++;
    else if (ch === ']' || ch === '}') depth--;
    else if (ch === ',' && depth === 0) {
      items.push(body.slice(start, i).trim());
      start = i + 1;
    }
  });
  const last = body.slice(start).trim();
  if (last) items.push(last);
  return items;
}

function parseYamlScalar(value: string): any {
  const v = value.trim();
  if (v === '' || v === '~' || v === 'null' || v === 'Null' || v === 'NULL') return null;
  if (v === 'true' || v === 'True' || v === 'TRUE') return true;
  if (v === 'false' || v === 'False' || v === 'FALSE') return false;
  if (/^-?\d+$/.test(v)) {
    const number = parseInt(v, 10);
    // The id of a Discord user has more digits than a number can hold.
    return Number.isSafeInteger(number) ? number : v;
  }
  if (/^-?\d+\.\d+(e[-+]?\d+)?$/i.test(v)) return parseFloat(v);
  if (v.startsWith('"') || v.startsWith("'")) return unquoteYaml(v);
  if (v.startsWith('[') && v.endsWith(']')) {
    const body = v.slice(1, -1).trim();
    return body === '' ? [] : splitFlowItems(body).map(parseYamlScalar);
  }
  if (v.startsWith('{') && v.endsWith('}')) {
    const body = v.slice(1, -1).trim();
    const obj: Record<string, any> = {};
    if (body === '') return obj;
    for (const item of splitFlowItems(body)) {
      const kv = splitYamlKeyValue(item);
      if (!kv) throw new Error(`Invalid flow mapping entry: ${item}`);
      obj[unquoteYaml(kv[0])] = parseYamlScalar(kv[1]);
    }
    return obj;
  }
  return v;
}

class YamlReader {
  private readonly lines: YamlLine[];

  constructor(text: string) {
    this.lines = text.split(/\r?\n/).map((raw, i) => {
      if (/^\t/.test(raw)) {
        throw new Error(`YAML parse error at line ${i + 1}: tabs are not allowed for indentation`);
      }
      const stripped = stripYamlComment(raw);
      const text = stripped.trim();
      const blank = text === '' || text === '---' || text === '...';
      return { no: i + 1, indent: raw.search(/\S|$/), text, raw, blank };
    });
  }

  parse(): any {
    const start = this.skipBlank(0);
    if (start >= this.lines.length) return null;
    const [value, next] = this.parseNode(start, this.lines[start].indent);
    const trailing = this.skipBlank(next);
    if (trailing < this.lines.length) {
      const line = this.lines[trailing];
      throw new Error(`YAML parse error at line ${line.no}: unexpected content '${line.text}'`);
    }
    return value;
  }

  private skipBlank(idx: number): number {
    while (idx < this.lines.length && this.lines[idx].blank) idx++;
    return idx;
  }

  private parseNode(idx: number, indent: number): [any, number] {
    const line = this.lines[idx];
    if (isSequenceItem(line.text)) return this.parseSequence(idx, indent);
    return this.parseMapping(idx, indent);
  }

  private parseChild(idx: number, parentIndent: number): [any, number] {
    const j = this.skipBlank(idx);
    if (j >= this.lines.length) return [null, j];
    const next = this.lines[j];
    if (next.indent > parentIndent) {
      const isNode = isSequenceItem(next.text) || splitYamlKeyValue(next.text) !== null;
      return isNode ? this.parseNode(j, next.indent) : this.parseValue(j + 1, parentIndent, next.text);
    }
    // YAML allows a sequence at the same indent as its parent key.
    if (next.indent === parentIndent && isSequenceItem(next.text)) return this.parseSequence(j, parentIndent);
    return [null, j];
  }

  private parseMapping(idx: number, indent: number): [Record<string, any>, number] {
    const obj: Record<string, any> = {};
    while (true) {
      idx = this.skipBlank(idx);
      if (idx >= this.lines.length) break;
      const line = this.lines[idx];
      if (line.indent < indent) break;
      if (line.indent > indent) {
        throw new Error(`YAML parse error at line ${line.no}: bad indentation`);
      }
      if (isSequenceItem(line.text)) break;

      const kv = splitYamlKeyValue(line.text);
      if (!kv) {
        throw new Error(`YAML parse error at line ${line.no}: expected 'key: value', got '${line.text}'`);
      }
      const key = unquoteYaml(kv[0]);
      const rawValue = kv[1];

      if (rawValue === '') {
        const [child, next] = this.parseChild(idx + 1, indent);
        obj[key] = child;
        idx = next;
      } else if (/^[|>][+-]?$/.test(rawValue)) {
        const [scalar, next] = this.parseBlockScalar(idx + 1, indent, rawValue);
        obj[key] = scalar;
        idx = next;
      } else {
        [obj[key], idx] = this.parseValue(idx + 1, indent, rawValue);
      }
    }
    return [obj, idx];
  }

  /** The value that starts with `text`, and goes on in the deeper lines from `idx`. */
  private parseValue(idx: number, parentIndent: number, text: string): [any, number] {
    if (/^[&*][\w-]+$/.test(text)) {
      throw new Error(`YAML parse error at line ${this.lines[idx - 1].no}: anchors and aliases ('${text}') are not supported`);
    }
    if (/^["'[{]/.test(text)) {
      const quoted = !/^[[{]/.test(text);
      let quote = '';
      let depth = 0;
      const isClosedAfter = (line: string): boolean => {
        quote = scanYaml(line, (ch) => { depth += ch === '[' || ch === '{' ? 1 : ch === ']' || ch === '}' ? -1 : 0; }, quote);
        return !quote && (quoted || depth <= 0);
      };
      const lines = [text];
      let closed = isClosedAfter(text);
      let next = idx;
      for (; !closed && next < this.lines.length; next++) {
        const line = stripYamlComment(this.lines[next].raw, quote).trim();
        const last = lines.length - 1;
        // A backslash at the end of a line inside "..." joins it to the next one.
        if (text.startsWith('"') && /(^|[^\\])(\\\\)*\\$/.test(lines[last])) lines[last] = lines[last].slice(0, -1) + line;
        else lines.push(line);
        closed = isClosedAfter(line);
      }
      // Nothing closes it: only this line counts.
      if (!closed || next === idx) return [parseYamlScalar(text), idx];
      return [parseYamlScalar(foldYaml(lines)), next];
    }
    const parts = [text];
    let end = idx;
    for (let next = this.skipBlank(idx); next < this.lines.length && this.lines[next].indent > parentIndent; next = this.skipBlank(end)) {
      const line = this.lines[next];
      if (splitYamlKeyValue(line.text)) throw new Error(`YAML parse error at line ${line.no}: bad indentation`);
      for (; end < next; end++) if (this.lines[end].raw.trim() === '') parts.push('');
      parts.push(line.text);
      end = next + 1;
    }
    return [end > idx ? foldYaml(parts) : parseYamlScalar(text), end];
  }

  private parseSequence(idx: number, indent: number): [any[], number] {
    const arr: any[] = [];
    while (true) {
      idx = this.skipBlank(idx);
      if (idx >= this.lines.length) break;
      const line = this.lines[idx];
      if (line.indent !== indent || !isSequenceItem(line.text)) break;

      const rest = line.text === '-' ? '' : line.text.slice(1).trimStart();
      if (rest === '') {
        const [child, next] = this.parseChild(idx + 1, indent);
        arr.push(child);
        idx = next;
        continue;
      }

      if (/^[|>][+-]?$/.test(rest)) {
        const [scalar, next] = this.parseBlockScalar(idx + 1, indent, rest);
        arr.push(scalar);
        idx = next;
        continue;
      }

      const inlineNode = isSequenceItem(rest) || splitYamlKeyValue(rest) !== null;
      if (inlineNode) {
        // `- key: value` starts a nested node whose indent is the column of `key`.
        const column = indent + (line.text.length - rest.length);
        this.lines[idx] = { ...line, indent: column, text: rest, raw: ' '.repeat(column) + rest };
        const [child, next] = this.parseNode(idx, column);
        arr.push(child);
        idx = next;
        continue;
      }

      const [value, next] = this.parseValue(idx + 1, indent, rest);
      arr.push(value);
      idx = next;
    }
    return [arr, idx];
  }

  private parseBlockScalar(idx: number, parentIndent: number, header: string): [string, number] {
    const folded = header[0] === '>';
    const chomp = header[1] ?? '';
    const collected: string[] = [];
    let blockIndent = -1;

    while (idx < this.lines.length) {
      const line = this.lines[idx];
      const rawBlank = line.raw.trim() === '';
      if (!rawBlank && line.indent <= parentIndent) break;
      if (!rawBlank && blockIndent === -1) blockIndent = line.indent;
      collected.push(rawBlank ? '' : line.raw.slice(blockIndent));
      idx++;
    }

    while (collected.length > 0 && collected[collected.length - 1] === '') collected.pop();

    let text: string;
    if (folded) {
      text = foldYaml(collected);
    } else {
      text = collected.join('\n');
    }
    if (chomp !== '-' && text.length > 0) text += '\n';
    return [text, idx];
  }
}

/**
 * Parse a YAML document into plain data (maps, arrays, scalars).
 *
 * Supports the block-YAML subset workflow files use; see {@link YamlReader}.
 * Python: yaml.safe_load
 */
export function parseYamlDocument(text: string): any {
  return new YamlReader(text).parse();
}

// ----------------------------------------------------------------------------
// Parser class
// ----------------------------------------------------------------------------

type ToolFn = (...args: any[]) => any;

const PATTERN_KEYS = ['route', 'parallel', 'loop', 'repeat', 'include', 'if', 'pause'] as const;

/** Keys that this parser does not read, but Python does or `new AgentTeam()`, by where they stand. */
const UNSUPPORTED = {
  workflow: ['manager_llm', 'approve', 'tools_run_on', 'run_on', 'context', 'mcp_servers', 'mcp', 'durable'],
  settings: ['planning', 'planning_llm', 'reasoning', 'memory', 'memory_config', 'output', 'durable'],
  step: ['context', 'output_pydantic', 'guardrail', 'callback', 'async_execution', 'durable', 'approve', 'judge', 'tools', 'config', 'dependencies'],
} as const;

/** The keys that are read, by where they stand. Any other is a slip, unless it is in {@link UNSUPPORTED}. */
const KEYS = {
  workflow: [
    'name', 'description', 'framework', 'process', 'input', 'topic', 'variables', 'workflow', 'agents', 'roles', 'steps', 'includes', 'callbacks', 'history',
  ],
  settings: ['verbose', 'default_llm', 'llm', 'name', 'description'],
  step: [
    'name', 'agent', 'tool', 'action', 'description', 'task', 'expected_output', 'condition', 'on_error', 'on_failure', 'skip_on_failure', 'max_retries',
    'retry_delay', 'timeout', 'output_variable', 'output_file', 'output_json', 'create_directory', 'step', 'steps', ...PATTERN_KEYS,
  ],
  loop: ['over', 'from_csv', 'from_file', 'var_name', 'parallel', 'max_workers', 'step', 'steps'],
  repeat: ['until', 'max_iterations', 'steps'],
  parallel: ['steps', 'max_workers', 'on_failure', 'timeout'],
  include: ['recipe', 'input', 'workflow'],
  if: ['condition', 'then', 'else'],
} as const;

/** Of Python's recipes and of the command line: about the file, or read before it gets here. */
const ABOUT_THE_FILE = [
  'version', 'schema_version', 'metadata', 'author', 'license', 'tags', 'requires', 'dependencies', 'config', 'defaults', 'runtime', 'cli',
  'deploy', 'schedule', 'planning', 'permissions', 'task', 'examples',
];

/** What is wrong with the keys of `config`, in one sentence. A key that begins with `x-` or `_` is a note of the user's own. */
function unknownKeys(place: string, what: string, keys: string[], known: readonly string[], ignored: readonly string[] = []): string | undefined {
  const wrong = keys.filter((key) => !known.includes(key) && !ignored.includes(key) && !/^(x-|_)/.test(key));
  if (wrong.length === 0) return undefined;
  const meant = [...new Set(wrong.map((key) => misspelt(key, known)).filter(Boolean))];
  return `${place}: ${wrong.map((key) => `'${key}'`).join(', ')} ${wrong.length > 1 ? 'are not keys' : 'is not a key'} of ${what}.`
    + (meant.length > 0 ? ` Did you mean ${meant.map((key) => `'${key}'`).join(', ')}?` : '');
}

/** Name the slips in one block of a workflow. */
function warnUnknown(place: string, what: string, kind: keyof typeof KEYS, config: Record<string, any>): void {
  const unsupported = kind in UNSUPPORTED ? UNSUPPORTED[kind as keyof typeof UNSUPPORTED] : [];
  const said = unknownKeys(place, what, Object.keys(config), KEYS[kind], kind === 'workflow' ? [...unsupported, ...ABOUT_THE_FILE] : unsupported);
  if (said) warn(said);
}

/** Name the slips in a step, and in the pattern it holds. */
function warnUnknownStep(step: any): void {
  if (!step || typeof step !== 'object' || 'pause' in step) return; // A pause refuses them.
  const pattern = PATTERN_KEYS.find((key) => key in step);
  const name = step.name ?? step.agent ?? step.tool ?? pattern ?? step.action ?? step.description;
  const place = name ? `Step '${name}'` : 'A step without a name';
  warnUnknown(place, 'a step', 'step', step);
  for (const kind of ['loop', 'repeat', 'parallel', 'include', 'if'] as const) {
    if (step[kind] && typeof step[kind] === 'object' && !Array.isArray(step[kind])) warnUnknown(place, `'${kind}:'`, kind, step[kind]);
  }
}

/** The keys of an agent that do something. */
const AGENT_KEYS = new Set([
  'name', 'role', 'goal', 'backstory', 'instructions', 'llm', 'model', 'tools', 'tool_choice', 'verbose', 'tasks',
  'planning', 'cache', 'max_iter', 'max_execution_time', 'execution', 'reflect_llm', 'min_reflect', 'max_reflect',
  'system_template', 'prompt_template', 'response_template',
]);

const LLM_KEYS = ['model', 'base_url', 'api_key', 'temperature', 'max_tokens'];

/** Say which settings have no effect, so that a file written for Python does not lose them unseen. */
function warnUnsupported(place: string, kind: keyof typeof UNSUPPORTED | 'agent', config: Record<string, any>): void {
  const found = kind === 'agent'
    ? [...Object.keys(config).filter((key) => config[key] && !AGENT_KEYS.has(key)), ...unusedLimits(config).map((key) => `execution.${key}`),
      ...Object.keys(typeof config.llm === 'object' ? config.llm ?? {} : {}).filter((key) => !LLM_KEYS.includes(key)).map((key) => `llm.${key}`)]
    : UNSUPPORTED[kind].filter((key) => config[key]);
  if (found.length > 0) warn(`${place}: ${found.map((key) => `'${key}'`).join(', ')} has no effect in a YAML workflow of the JavaScript SDK`);
}

const warn = (message: string): void => { void Logger.warnAlways(message); };

/** `callbacks:` names that a flow calls (Python: `_WORKFLOW_HOOK_NAMES`). */
const HOOKS: Record<string, keyof WorkflowHooksConfig> = {
  on_workflow_start: 'onWorkflowStart',
  on_workflow_complete: 'onWorkflowComplete',
  on_workflow_error: 'onWorkflowError',
  on_step_start: 'onStepStart',
  on_step_complete: 'onStepComplete',
  on_step_error: 'onStepError',
};

/** `{topic}` in the texts of a roles file, as in Python's agents.yaml. `{{topic}}` is filled in when the step runs. */
function fillBraces<T>(value: T, variables: Record<string, any>): T {
  if (typeof value === 'string') {
    return value.replace(/\{\{[^{}]*\}\}|\{(\w+)\}/g, (text, name) =>
      (name !== undefined && Object.prototype.hasOwnProperty.call(variables, name) ? String(variables[name]) : text)) as T;
  }
  if (Array.isArray(value)) return value.map((item) => fillBraces(item, variables)) as T;
  if (value && typeof value === 'object' && Object.getPrototypeOf(value) === Object.prototype) {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, fillBraces(item, variables)])) as T;
  }
  return value;
}

/**
 * The JSON Schema that `output_json:` asks for. The docs also write it as
 * `field: type` pairs. `true` names no fields: the answer is only read as JSON.
 */
function answerSchema(asked: any): Record<string, any> | undefined {
  if (!asked || typeof asked !== 'object' || Array.isArray(asked)) return undefined;
  const fields = Object.entries(asked);
  const isType = (value: unknown) => typeof value === 'string' && /^(string|number|integer|boolean|array|object)$/.test(value);
  // `{ type: object }` alone is a schema, not one field called "type".
  if (!fields.every(([, value]) => isType(value)) || (fields.length === 1 && 'type' in asked)) return asked;
  return {
    type: 'object',
    properties: Object.fromEntries(fields.map(([name, type]) => [name, type === 'array' ? { type, items: {} } : { type }])),
    required: fields.map(([name]) => name),
  };
}

/**
 * Parser for YAML workflow definitions (Python parity: YAMLWorkflowParser).
 *
 * @example
 * ```typescript
 * const parser = new YAMLWorkflowParser();
 * parser.registerAgent('writer', writerAgent);   // or let `agents:` create real Agents
 * const flow = parser.parseString(`
 * name: review
 * variables:
 *   score: 90
 * steps:
 *   - agent: writer
 *   - if:
 *       condition: "{{score}} > 80"
 *       then:
 *         - agent: writer
 *           action: "Approve: {{previous_output}}"
 * `);
 * await flow.run('Draft');
 * ```
 */
export class YAMLWorkflowParser {
  /** Tool functions referenced by name from `agents.<id>.tools`. */
  toolRegistry: Record<string, ToolFn>;
  /** The `cache` of the flows this parser makes: see {@link AgentFlowConfig.cache}. */
  cache?: AgentFlowConfig['cache'];
  private _agents: Record<string, AgentLikeStep> = {};
  private _callbacks: Record<string, ToolFn | null> = {};
  private _registeredAgents: Record<string, AgentLikeStep> = {};
  /** What the `workflow:` block sets for every agent. */
  private _defaults: { llm?: string; verbose?: boolean } = {};
  /** `tool_choice` of the agents that set one. */
  private _toolChoices = new WeakMap<object, string>();

  constructor(toolRegistry: Record<string, ToolFn> | null = null) {
    this.toolRegistry = toolRegistry ?? {};
  }

  /** Agents from the most recent parse, keyed by their YAML id. */
  get agents(): Record<string, AgentLikeStep> {
    return { ...this._agents };
  }

  /** Callbacks registered via {@link registerCallback} or declared in `callbacks:`. */
  get callbacks(): Record<string, ToolFn | null> {
    return { ...this._callbacks };
  }

  /**
   * Parse a YAML workflow file (synchronously, like Python).
   * @throws Error when the file does not exist.
   */
  parseFile(filePath: string, extraVars: Record<string, any> | null = null): AgentFlow {
    const resolved = path.resolve(String(filePath));
    if (!fs.existsSync(resolved)) {
      throw new Error(`Workflow file not found: ${filePath}`);
    }
    return this.parseString(fs.readFileSync(resolved, 'utf-8'), extraVars);
  }

  /** Parse a YAML workflow string into an executable `AgentFlow`. */
  parseString(yamlContent: string, extraVars: Record<string, any> | null = null): AgentFlow {
    const data = parseYamlDocument(yamlContent);
    const normalized = this.normalizeYamlConfig(data);
    const flow = this.parseWorkflowData(normalized, extraVars);
    if (flow.stepCount === 0) warn(`Workflow '${flow.name}' has no steps, so it does nothing. Give it 'steps:', or its agents 'tasks:'`);
    return flow;
  }

  /** Register a tool for use in workflows. */
  registerTool(name: string, tool: ToolFn): void {
    this.toolRegistry[name] = tool;
  }

  /** Register a callback function. */
  registerCallback(name: string, callback: ToolFn): void {
    this._callbacks[name] = callback;
  }

  /**
   * Pre-register an agent (anything with `chat()`) under a YAML id. Steps that
   * reference the id use it instead of constructing a new `Agent`.
   */
  registerAgent(name: string, agent: AgentLikeStep): void {
    this._registeredAgents[name] = agent;
    this._agents[name] = agent;
  }

  // --------------------------------------------------------------------------
  // Normalisation (Python: _normalize_yaml_config)
  // --------------------------------------------------------------------------

  /** Accept both agents.yaml and workflow.yaml field names; return canonical data. */
  normalizeYamlConfig(data: Record<string, any> | null | undefined): Record<string, any> {
    if (!data || typeof data !== 'object') return {};
    const normalized: Record<string, any> = { ...data };

    if ('topic' in normalized && !('name' in normalized) && !('input' in normalized)) {
      normalized.name = normalized.topic ?? 'Unnamed Workflow';
    }
    if (!('input' in normalized) && 'topic' in normalized) {
      normalized.input = normalized.topic;
    }

    if (normalized.roles && !normalized.agents) {
      normalized.agents = this.convertRolesToAgents(normalized.roles);
      if (!normalized.steps) {
        normalized.steps = this.extractStepsFromRoles(normalized.roles);
      }
    }

    if (Array.isArray(normalized.includes)) {
      normalized.steps = [...(normalized.steps ?? [])];
      for (const item of normalized.includes) {
        if (typeof item === 'string' || (item && typeof item === 'object')) {
          normalized.steps.push({ include: item });
        }
      }
    }

    if (normalized.agents && typeof normalized.agents === 'object') {
      const agents: Record<string, any> = {};
      for (const [id, cfg] of Object.entries<any>(normalized.agents)) {
        if (cfg && typeof cfg === 'object') {
          const copy = { ...cfg };
          if ('backstory' in copy && !('instructions' in copy)) copy.instructions = copy.backstory;
          agents[id] = copy;
        } else {
          agents[id] = cfg;
        }
      }
      normalized.agents = agents;
      // Tasks may stand under `agents:` as they do under `roles:`.
      if (!normalized.steps) normalized.steps = this.extractStepsFromRoles(agents);
    }

    if (Array.isArray(normalized.steps)) {
      normalized.steps = normalized.steps.map((step: any) => {
        if (!step || typeof step !== 'object') return step;
        const copy = { ...step };
        if ('description' in copy && !('action' in copy)) copy.action = copy.description;
        if (Array.isArray(copy.parallel)) {
          copy.parallel = copy.parallel.map((p: any) => {
            if (p && typeof p === 'object' && 'description' in p && !('action' in p)) {
              return { ...p, action: p.description };
            }
            return p;
          });
        }
        return copy;
      });
    }

    return normalized;
  }

  /** Python: _extract_steps_from_roles */
  private extractStepsFromRoles(roles: Record<string, any>): Record<string, any>[] {
    const steps: Record<string, any>[] = [];
    const copied = [
      'expected_output', 'context', 'output_file', 'output_json', 'create_directory',
      'callback', 'async_execution', 'guardrail', 'max_retries', 'skip_on_failure', 'retry_delay', 'on_error', 'output_variable', 'timeout', 'condition',
    ];
    for (const [roleId, roleConfig] of Object.entries<any>(roles ?? {})) {
      const tasks = roleConfig?.tasks;
      if (!tasks || typeof tasks !== 'object') continue;
      for (const [taskId, taskConfig] of Object.entries<any>(tasks)) {
        const step: Record<string, any> = { name: taskId, agent: roleId };
        if (taskConfig && typeof taskConfig === 'object') warnUnknown(`Task '${taskId}'`, 'a task', 'step', taskConfig);
        if (taskConfig?.description !== undefined) step.action = taskConfig.description;
        else if (taskConfig?.action !== undefined) step.action = taskConfig.action;
        for (const field of copied) {
          if (taskConfig && field in taskConfig) step[field] = taskConfig[field];
        }
        steps.push(step);
      }
    }
    return steps;
  }

  /** Python: _convert_roles_to_agents */
  private convertRolesToAgents(roles: Record<string, any>): Record<string, any> {
    const agents: Record<string, any> = {};
    for (const [roleId, roleConfig] of Object.entries<any>(roles ?? {})) {
      const cfg = roleConfig ?? {};
      const agent: Record<string, any> = {
        name: cfg.role ?? roleId,
        role: cfg.role ?? roleId,
        goal: cfg.goal ?? '',
        instructions: cfg.backstory ?? '',
      };
      if ('llm' in cfg) {
        agent.llm = cfg.llm && typeof cfg.llm === 'object' ? { ...cfg.llm, model: cfg.llm.model ?? FALLBACK_DEFAULT_MODEL } : cfg.llm;
      }
      if (Array.isArray(cfg.tools)) agent.tools = cfg.tools.filter(Boolean);
      for (const [key, value] of Object.entries(cfg)) {
        if (!['role', 'goal', 'backstory', 'llm', 'tools', 'tasks'].includes(key)) agent[key] = value;
      }
      agents[roleId] = agent;
    }
    return agents;
  }

  // --------------------------------------------------------------------------
  // Workflow assembly (Python: _parse_workflow_data)
  // --------------------------------------------------------------------------

  parseWorkflowData(data: Record<string, any>, extraVars: Record<string, any> | null = null): AgentFlow {
    const name = data.name ?? 'Unnamed Workflow';
    const description = data.description ?? '';

    let variables: Record<string, any> = { ...(data.variables ?? {}) };
    if (extraVars) variables = { ...variables, ...extraVars };

    const topic = data.topic;
    if (topic && !('topic' in variables)) {
      variables.topic = typeof topic === 'string' && topic.includes('{{')
        ? substituteWorkflowVariables(topic, variables)
        : topic;
    }

    const settings = data.workflow && typeof data.workflow === 'object' ? data.workflow : {};
    this._defaults = { llm: settings.llm ?? settings.default_llm ?? undefined, verbose: onOff(settings.verbose) === true };
    warnUnsupported(`Workflow '${name}'`, 'workflow', data);
    warnUnsupported(`Workflow '${name}'`, 'settings', settings);
    warnUnknown(`Workflow '${name}'`, 'a workflow', 'workflow', data);
    warnUnknown(`Workflow '${name}'`, "'workflow:'", 'settings', settings);
    if (data.process && !['sequential', 'workflow'].includes(data.process)) {
      warn(`Workflow '${name}': process '${data.process}' is not supported here, so the steps run in order. Use an AgentTeam`);
    }
    if (data.framework && data.framework !== 'praisonai') warn(`Workflow '${name}': framework '${data.framework}' has no effect: praisonai runs it`);

    if (data.steps && !Array.isArray(data.steps)) throw new Error(`Workflow '${name}': 'steps' must be a list`);
    const hasTasks = Object.values<any>(data.agents ?? {}).some((agent) => agent?.tasks);
    const fill = <T>(value: T): T => (data.roles || hasTasks ? fillBraces(value, variables) : value);
    this._agents = this.parseAgents(fill(data.agents) ?? {});
    this.parseCallbacks(data.callbacks ?? {});
    const steps = this.parseSteps(Array.isArray(data.steps) ? fill(data.steps) : []);
    const input = data.input ?? data.topic ?? undefined;

    return new AgentFlow({
      name, description, steps, variables, hooks: this.workflowHooks(), history: onOff(data.history) === true, cache: this.cache,
      defaultInput: typeof input === 'string' ? substituteWorkflowVariables(input, variables) : input,
    });
  }

  private parseAgents(agentsData: Record<string, any>): Record<string, AgentLikeStep> {
    const agents: Record<string, AgentLikeStep> = {};
    for (const [id, config] of Object.entries<any>(agentsData ?? {})) {
      // `writer: gpt-4o-mini` is short for `writer: { llm: gpt-4o-mini }`.
      agents[id] = this.createAgent(id, typeof config === 'string' ? { llm: config } : config ?? {});
    }
    // Registered agents are always addressable, even without an `agents:` entry.
    for (const [id, agent] of Object.entries(this._registeredAgents)) {
      if (!(id in agents)) agents[id] = agent;
    }
    return agents;
  }

  /** Python: _create_agent — a pre-registered agent wins over a fresh `Agent`. */
  private createAgent(agentId: string, config: Record<string, any>): AgentLikeStep {
    const registered = this._registeredAgents[agentId];
    if (registered) return registered;

    warnUnsupported(`Agent '${agentId}'`, 'agent', config);
    const connection = config.llm && typeof config.llm === 'object' ? config.llm : { model: config.llm ?? config.model };
    const model = connection.model ?? this._defaults.llm;
    const sampling = Object.fromEntries(Object.entries({
      temperature: connection.temperature, maxTokens: connection.max_tokens,
    }).filter(([, value]) => value !== undefined && value !== null));
    const background = config.instructions || config.backstory || undefined;
    // Python: every agent is told its role and goal, also next to its instructions.
    const instructions = background && [
      background, config.role && `Your Role: ${config.role}`, config.goal && `Your Goal: ${config.goal}`,
    ].filter(Boolean).join('\n\n');
    const reflection = Object.fromEntries(Object.entries({
      llm: config.reflect_llm, minIterations: config.min_reflect, maxIterations: config.max_reflect,
    }).filter(([, value]) => value !== undefined && value !== null));
    const templates = Object.fromEntries(Object.entries({
      system: config.system_template, prompt: config.prompt_template, response: config.response_template,
    }).filter(([, value]) => value));
    const agent = new Agent({
      name: config.name ?? agentId,
      role: config.role ?? (instructions ? undefined : 'Assistant'),
      goal: config.goal || undefined,
      ...(config.backstory && { backstory: config.backstory }),
      instructions,
      llm: Object.keys(sampling).length > 0 ? { model, ...sampling } : model,
      ...(connection.base_url && { baseURL: connection.base_url }),
      ...(connection.api_key && { apiKey: connection.api_key }),
      tools: this.resolveTools(config.tools, agentId),
      verbose: onOff(config.verbose) ?? this._defaults.verbose ?? false,
      ...yamlLimits(config),
      ...(onOff(config.planning) && { planning: onOff(config.planning) }),
      ...(onOff(config.cache) === false && { cache: false }),
      ...(Object.keys(reflection).length > 0 && { reflection }),
      ...(Object.keys(templates).length > 0 && { templates }),
    } as any) as unknown as AgentLikeStep;
    if (config.tool_choice) this._toolChoices.set(agent, String(config.tool_choice));
    return agent;
  }

  /** Python: _resolve_tools — a name is one given to this parser, else one registered with `registerTool()`. The model sees that name. */
  private resolveTools(names: unknown, agentId: string): unknown[] {
    const tools: unknown[] = [];
    for (const entry of Array.isArray(names) ? names : names ? [names] : []) {
      const tool = typeof entry === 'string' ? this.toolRegistry[entry] ?? getTool(entry) : entry;
      if (typeof tool === 'function' && typeof entry === 'string' && tool.name !== entry) {
        const { definition, run } = functionTool(entry, tool);
        tools.push({ ...definition.function, execute: run });
      } else if (tool && typeof tool !== 'string') tools.push(tool);
      else warn(`Agent '${agentId}': no tool named '${entry}'. Give it to the parser with registerTool('${entry}', fn)`);
    }
    return tools;
  }

  /** Python: _parse_callbacks — names resolve to registered callbacks, else null. */
  private parseCallbacks(callbacksData: Record<string, any>): void {
    for (const [callbackName, funcName] of Object.entries<any>(callbacksData ?? {})) {
      const target = typeof funcName === 'function' ? funcName : typeof funcName === 'string' ? this._callbacks[funcName] : undefined;
      if (!target) warn(`Callback '${callbackName}': no function named '${funcName}'. Call registerCallback('${funcName}', fn) before parsing`);
      else if (!(callbackName in HOOKS)) warn(`Callback '${callbackName}' is never called. A workflow calls: ${Object.keys(HOOKS).join(', ')}`);
      if (!(callbackName in this._callbacks)) this._callbacks[callbackName] = target ?? null;
    }
  }

  /** Python: _build_workflow_hooks */
  private workflowHooks(): WorkflowHooksConfig | undefined {
    const found = Object.entries(HOOKS).filter(([name]) => typeof this._callbacks[name] === 'function');
    if (found.length === 0) return undefined;
    return Object.fromEntries(found.map(([name, hook]) => [hook, this._callbacks[name]])) as WorkflowHooksConfig;
  }

  // --------------------------------------------------------------------------
  // Steps (Python: _parse_steps / _parse_single_step / _parse_*_step)
  // --------------------------------------------------------------------------

  parseSteps(stepsData: any[]): FlowStep[] {
    const steps: FlowStep[] = [];
    const names = new Set<string>(stepsData.map((step) => step?.name).filter(Boolean));
    const given = new Set(names);
    for (const stepData of stepsData) {
      warnUnknownStep(stepData);
      const named = this.withOwnName(stepData, names, steps.length + 1);
      const step = this.parseSingleStep(named);
      if (step && named !== stepData) {
        const agent = this._agents[stepData.agent]?.name ?? stepData.agent;
        if (!given.has(agent)) noteNamesake(step, agent);
      }
      if (step !== null && step !== undefined) steps.push(step);
    }
    return steps;
  }

  /** Python: an agent that has several steps without a name gives the later ones a number, so that each keeps its result. */
  private withOwnName(stepData: any, names: Set<string>, position: number): any {
    if (typeof stepData?.agent !== 'string' || stepData.name || PATTERN_KEYS.some((key) => key in stepData)) return stepData;
    const base = this._agents[stepData.agent]?.name ?? stepData.agent;
    let name = base;
    for (let number = position; names.has(name); number++) name = `${base}_${number}`;
    names.add(name);
    return name === base ? stepData : { ...stepData, name };
  }

  parseSingleStep(stepData: any): FlowStep | null {
    if (!stepData || typeof stepData !== 'object') return null;
    const pattern = PATTERN_KEYS.find((key) => key in stepData);
    // A loop or a repeat of one agent hands these to that step.
    if (pattern && (!stepData.agent || stepData.steps)) {
      const { condition, ...rest } = stepData;
      if (['string', 'number', 'boolean'].includes(typeof condition) && condition !== '') {
        const step = this.parseSingleStep(rest);
        return step && new If(String(condition), [step]);
      }
      for (const key of ['on_error', 'timeout']) {
        if (stepData[key] && !(key === 'timeout' && pattern === 'parallel')) {
          warn(`'${key}' on a '${pattern}' step has no effect${pattern === 'pause' ? '' : ': set it on the steps inside it'}`);
        }
      }
    }
    if ('pause' in stepData) return this.parsePauseStep(stepData);
    if ('route' in stepData) return this.parseRouteStep(stepData);
    if ('parallel' in stepData) return this.parseParallelStep(stepData);
    if ('loop' in stepData) return this.parseLoopStep(stepData);
    if ('repeat' in stepData) return this.parseRepeatStep(stepData);
    if ('include' in stepData) return this.parseIncludeStep(stepData);
    if ('if' in stepData) return this.parseIfStep(stepData);
    if ('agent' in stepData) return this.parseAgentStep(stepData);
    return this.parseGenericStep(stepData);
  }

  /**
   * Wrap an agent in a `Task` carrying the step's YAML options.
   *
   * Python mutates `agent._yaml_action` etc.; wrapping keeps one agent usable
   * in several steps with different actions.
   */
  private agentTask(agent: AgentLikeStep, agentId: string, stepData: Record<string, any>): Task {
    if ('pause' in stepData) this.parsePauseStep(stepData); // Refuses it: the agent would run without the question.
    const action: string | undefined = stepData.action ?? stepData.description ?? stepData.task ?? undefined;
    const outputJson = Boolean(onOff(stepData.output_json));
    // As an AgentTeam says it.
    const expected = stepData.expected_output ? `\n\nExpected output: ${String(stepData.expected_output).trim()}` : '';
    const schema = answerSchema(stepData.output_json);
    warnUnsupported(`Step '${stepData.name ?? agentId}'`, 'step', stepData);

    const task = new Task({
      name: stepData.name ?? agent.name ?? agentId,
      execute: noteContents(async (input: any, context: WorkflowContext) => {
        const prompt = action ? actionPrompt(action + expected, input, context) : inputPrompt(input, context) + fillTask(expected, input, context);
        const toolChoice = this._toolChoices.get(agent);
        return chatInScope(agent, prompt, context, toolChoice || schema ? { toolChoice, outputJson: schema } : undefined);
      }, { action, expected, schema, toolChoice: this._toolChoices.get(agent) }),
      ...this.stepPolicy(stepData),
      output: stepData.output_variable || stepData.output_file || outputJson ? {
        outputVariable: stepData.output_variable ?? undefined,
        outputFile: stepData.output_file ?? undefined,
        createDirectory: onOff(stepData.create_directory) === true,
        outputJson,
      } : undefined,
    });
    noteStepAgent(task, agent);
    return task;
  }

  /** Retries, what happens when they are used up (Python: _read_on_error), `timeout:` and `condition:`. */
  private stepPolicy(stepData: Record<string, any>): Pick<TaskConfig, 'onError' | 'maxRetries' | 'execution' | 'timeout' | 'condition'> {
    const asked = stepData.on_error;
    const policy = typeof asked === 'string' ? asked.trim().toLowerCase() : undefined;
    if (asked !== undefined && asked !== null && !['stop', 'continue', 'retry'].includes(policy ?? '')) {
      warn(`Step '${stepData.name ?? stepData.agent}': on_error '${asked}' is not 'stop', 'continue' or 'retry', so a failure stops the workflow`);
    }
    const goesOn = policy === 'continue' || policy === 'retry' || onOff(stepData.skip_on_failure) === true;
    const maxRetries = stepData.max_retries !== undefined && stepData.max_retries !== null ? Number(stepData.max_retries) : undefined;
    return {
      onError: goesOn ? 'skip' : maxRetries && maxRetries > 0 ? 'retry' : 'fail',
      maxRetries,
      execution: stepData.retry_delay ? { retryDelay: Number(stepData.retry_delay) * 1000 } : undefined,
      timeout: this.stepTimeout(stepData),
      condition: stepCondition(stepData.condition, stepData.name ?? stepData.agent),
    };
  }

  /** `timeout:` in milliseconds. The file counts in seconds, as it does for `retry_delay`. */
  private stepTimeout(stepData: Record<string, any>): number | undefined {
    const asked = stepData.timeout;
    if (asked === undefined || asked === null) return undefined;
    const seconds = Number(asked);
    if (seconds > 0) return seconds * 1000;
    warn(`Step '${stepData.name ?? stepData.agent ?? 'parallel'}': timeout '${asked}' is not a number of seconds above 0, so there is no limit`);
    return undefined;
  }

  private requireAgent(agentId: string, place?: string): AgentLikeStep {
    const agent = this._agents[agentId];
    if (!agent) throw new Error(`Agent '${agentId}'${place ? ` in ${place}` : ''} not defined in agents section`);
    return agent;
  }

  /** Python: _parse_agent_step */
  parseAgentStep(stepData: Record<string, any>): Task {
    const agentId = String(stepData.agent);
    return this.agentTask(this.requireAgent(agentId), agentId, stepData);
  }

  /** Python: _parse_include_step — `include: name` or `include: {recipe, input}`. */
  parseIncludeStep(stepData: Record<string, any>): Include {
    const cfg = stepData.include;
    if (typeof cfg === 'string') return new Include(cfg, null, null);
    const recipe: string = cfg?.recipe ?? '';
    const input: string | null = cfg?.input ?? null;
    const workflow = cfg?.workflow && typeof cfg.workflow === 'object' ? cfg.workflow : null;
    return new Include(recipe, workflow, input);
  }

  /** Python: _parse_if_step */
  parseIfStep(stepData: Record<string, any>): If {
    const cfg = stepData.if ?? {};
    const condition = String(cfg.condition ?? '');
    const thenSteps = this.parseSteps(Array.isArray(cfg.then) ? cfg.then : []);
    const elseSteps = this.parseSteps(Array.isArray(cfg.else) ? cfg.else : []);
    return new If(condition, thenSteps, elseSteps.length > 0 ? elseSteps : null);
  }

  /**
   * `pause: {name, message, output}`, `pause: name`, or `name:` next to it. `output` is written as `output_json` of an agent step.
   * Throws for any other key: a flow must not go past a question, or ask another one, because of a slip.
   */
  parsePauseStep(stepData: Record<string, any>): Pause {
    // These two only warn, as on every pattern.
    const { pause, on_error: _onError, timeout: _timeout, ...beside } = stepData;
    const written: Record<string, any> = typeof pause === 'string' ? { name: pause } : pause ?? {};
    const { name = beside.name, message, output, ...inside } = written;
    if (beside.name === name) delete beside.name;
    const wrong = typeof written === 'object' ? [...Object.keys(beside), ...Object.keys(inside)][0] : String(pause);
    if (wrong !== undefined) {
      throw new Error(`'${wrong}' does not belong to the pause '${name}'. Write 'pause:' with a 'name', a 'message' and an 'output' under it, and anything else as a step of its own`);
    }
    return new Pause({ name, message: message ?? undefined, output: answerSchema(output) ?? output ?? undefined });
  }

  /** Python: _parse_route_step — values are agent ids (or lists of ids). */
  parseRouteStep(stepData: Record<string, any>): Route {
    const cfg = stepData.route ?? {};
    const routes: Record<string, FlowStep[]> = {};
    for (const [key, target] of Object.entries<any>(cfg)) {
      const ids: any[] = Array.isArray(target) ? target : [target];
      const steps: FlowStep[] = [];
      for (const entry of ids) {
        if (typeof entry === 'string') {
          steps.push(this.agentTask(this.requireAgent(entry, `route '${key}'`), entry, { agent: entry }));
        } else if (entry && typeof entry === 'object') {
          const parsed = this.parseSingleStep(entry);
          if (parsed) steps.push(parsed);
        }
      }
      if (Array.isArray(target) || steps.length > 0) routes[key] = steps;
    }
    return new Route(routes);
  }

  /**
   * Python: _parse_parallel_step — a list of `{agent, action}` items.
   * TS extension: `parallel: {steps: [...], max_workers, on_failure}`.
   */
  parseParallelStep(stepData: Record<string, any>): Parallel {
    const cfg = stepData.parallel;
    let items: any[];
    let maxWorkers: number | null = null;
    let onFailure: ParallelOnFailure = 'partial_ok';
    if (Array.isArray(cfg)) {
      items = cfg;
    } else if (cfg && typeof cfg === 'object') {
      items = Array.isArray(cfg.steps) ? cfg.steps : [];
      if (cfg.max_workers !== undefined && cfg.max_workers !== null) {
        const n = Number(cfg.max_workers);
        maxWorkers = Number.isFinite(n) ? n : null;
      }
      if (cfg.on_failure) onFailure = cfg.on_failure;
    } else {
      items = [];
    }
    // Python reads it next to `parallel:`.
    if (stepData.on_failure) onFailure = stepData.on_failure;

    const steps: FlowStep[] = [];
    for (const item of items) {
      warnUnknownStep(item);
      if (item && typeof item === 'object' && 'agent' in item) {
        const agentId = String(item.agent);
        steps.push(this.agentTask(this.requireAgent(agentId, 'parallel'), agentId, item));
      } else if (item && typeof item === 'object') {
        const parsed = this.parseSingleStep(item);
        if (parsed) steps.push(parsed);
      }
    }
    return new Parallel(steps, maxWorkers, onFailure, this.stepTimeout({ timeout: cfg?.timeout ?? stepData.timeout }) ?? null);
  }

  /** Python: _parse_loop_step — supports agent / step / steps / include forms. */
  parseLoopStep(stepData: Record<string, any>): Loop {
    const cfg = stepData.loop ?? {};
    const over: string | undefined = cfg.over ?? undefined;
    const fromCsv: string | undefined = cfg.from_csv ?? undefined;
    const fromFile: string | undefined = cfg.from_file ?? undefined;
    const varName: string = cfg.var_name ?? 'item';
    const parallel = onOff(cfg.parallel) === true;
    let maxWorkers: number | undefined;
    if (cfg.max_workers !== undefined && cfg.max_workers !== null) {
      const n = Number(cfg.max_workers);
      maxWorkers = Number.isFinite(n) ? n : undefined;
    }
    const outputVariable: string | undefined = stepData.output_variable ?? undefined;
    const loopConfig = { over, fromCsv, fromFile, varName, parallel, maxWorkers, outputVariable };

    const nestedSteps = stepData.steps ?? cfg.steps;
    if (Array.isArray(nestedSteps) && nestedSteps.length > 0) {
      const parsed = this.parseSteps(nestedSteps);
      if (parsed.length > 0) return new Loop(parsed, loopConfig);
    }

    let stepToRun: FlowStep | null = null;

    if (typeof stepData.agent === 'string' && this._agents[stepData.agent]) {
      stepToRun = this.agentTask(this._agents[stepData.agent], stepData.agent, stepData);
    }

    if ('step' in stepData) {
      const def = stepData.step;
      warnUnknownStep(def);
      if (def && typeof def === 'object' && 'agent' in def && this._agents[def.agent]) {
        stepToRun = this.agentTask(this._agents[def.agent], def.agent, def);
      } else if (typeof def === 'string' && this._agents[def]) {
        stepToRun = this.agentTask(this._agents[def], def, { agent: def });
      }
    }

    if (typeof cfg.step === 'string' && this._agents[cfg.step]) {
      stepToRun = this.agentTask(this._agents[cfg.step], cfg.step, { agent: cfg.step });
    }

    if (stepToRun === null && 'include' in stepData) {
      const inc = stepData.include;
      if (typeof inc === 'string') stepToRun = new Include(inc);
      else if (inc && typeof inc === 'object') stepToRun = new Include(inc.recipe ?? '', null, inc.input ?? null);
    }

    if (stepToRun === null) {
      throw new Error('Loop step requires an agent, include, or steps');
    }
    return new Loop(stepToRun, loopConfig);
  }

  /** Python: _parse_repeat_step — an `until` string means "previous output contains", unless it has a `{{placeholder}}`. */
  parseRepeatStep(stepData: Record<string, any>): Repeat {
    const cfg = stepData.repeat ?? {};
    const agentId = stepData.agent;
    const nested = stepData.steps ?? cfg.steps;
    if (typeof agentId === 'string' || (Array.isArray(nested) && nested.length > 0)) {
      const task = typeof agentId === 'string' ? this.agentTask(this.requireAgent(agentId, 'repeat'), agentId, stepData) : this.parseSteps(nested);
      const until = cfg.until;
      const maxIterations = cfg.max_iterations !== undefined ? Number(cfg.max_iterations) : 5;
      const condition = typeof until === 'string'
        ? this.createConditionFromString(until)
        : (typeof until === 'function' ? until : undefined);
      return new Repeat(task, { until: condition, maxIterations });
    }
    throw new Error('Repeat step requires an agent, or steps');
  }

  /** Python: _create_condition_from_string */
  private createConditionFromString(conditionStr: string): (ctx: RepeatContext) => boolean {
    if (conditionStr.includes('{{')) {
      return ({ lastResult, metadata, workflowContext }) =>
        evaluateWorkflowCondition(conditionStr, workflowContext ? flowVariables(workflowContext) : metadata, lastResult);
    }
    const needle = conditionStr.toLowerCase();
    return (ctx: RepeatContext) => String(ctx.lastResult).toLowerCase().includes(needle);
  }

  /**
   * Python: _parse_generic_step — a step with neither agent nor pattern.
   * A `tool:` from the registry is executed, and an `action` alone goes to a plain
   * assistant with the model of the workflow; otherwise running the step throws.
   */
  parseGenericStep(stepData: Record<string, any>): Task {
    const name: string = stepData.name ?? 'step';
    const action: string = stepData.action ?? stepData.description ?? stepData.task ?? '';
    const toolName: string | undefined = stepData.tool;
    if (action && !toolName) {
      return this.agentTask(this.createAgent(name, { role: 'Assistant', goal: 'Complete the task' }), name, { ...stepData, name });
    }
    const tool = toolName ? this.toolRegistry[toolName] : undefined;
    warnUnsupported(`Step '${name}'`, 'step', stepData);
    if (stepData.expected_output) warn(`Step '${name}': 'expected_output' has no effect without an agent`);

    return new Task({
      name,
      execute: noteContents(async (input: any, context: WorkflowContext) => {
        if (tool) {
          return tool(action ? fillTask(action, input, context) : input, context);
        }
        throw new Error(
          `Step '${name}' has no agent, tool or pattern to execute` + (toolName ? `: call registerTool('${toolName}', fn) on the parser` : '')
        );
      }, { tool, action }),
      ...this.stepPolicy(stepData),
      output: stepData.output_variable || stepData.output_file ? {
        outputVariable: stepData.output_variable ?? undefined,
        outputFile: stepData.output_file ?? undefined,
        createDirectory: onOff(stepData.create_directory) === true,
      } : undefined,
    });
  }
}
