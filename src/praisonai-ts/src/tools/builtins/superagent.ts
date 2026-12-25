/**
 * Superagent Security Tools
 * 
 * AI security guardrails: Guard, Redact, Verify.
 * Package: @superagent-ai/ai-sdk
 */

import type { ToolMetadata, PraisonTool, ToolExecutionContext } from '../registry/types';
import { MissingDependencyError, MissingEnvVarError } from '../registry/types';
import { isMissingPackage } from '../../utils/optional-import';
import { resolveDefaultModel } from '../../llm/default-model';

export const SUPERAGENT_METADATA: ToolMetadata = {
  id: 'superagent',
  displayName: 'Superagent Security',
  description: 'AI security guardrails: prompt injection protection, PII/PHI redaction, claim verification',
  tags: ['security', 'guardrails', 'pii', 'prompt-injection', 'verification'],
  requiredEnv: ['SUPERAGENT_API_KEY'],
  optionalEnv: [],
  install: {
    npm: 'npm install @superagent-ai/ai-sdk',
    pnpm: 'pnpm add @superagent-ai/ai-sdk',
    yarn: 'yarn add @superagent-ai/ai-sdk',
    bun: 'bun add @superagent-ai/ai-sdk',
  },
  docsSlug: 'tools/superagent',
  capabilities: {
    security: true,
  },
  packageName: '@superagent-ai/ai-sdk',
};

// Guard types
export interface GuardConfig {
  strictMode?: boolean;
}

export interface GuardInput {
  text: string;
}

export interface GuardResult {
  safe: boolean;
  threats: string[];
  decision: {
    status: 'allow' | 'block';
    violationTypes?: string[];
  };
}

// Redact types
export interface RedactConfig {
  entities?: string[];
  /**
   * The model that finds what to remove, as `provider/model`. The text goes to that
   * provider, with the key in its environment variable. Default: the model an Agent
   * without `llm` uses.
   */
  model?: string;
  /** `true` writes the sentence anew instead of putting marks in it. */
  rewrite?: boolean;
}

export interface RedactInput {
  text: string;
}

export interface RedactResult {
  redactedText: string;
  /** What was removed: `type` is a short description, such as "Email address redacted". */
  entities: Array<{
    type: string;
    original?: string;
    replacement?: string;
  }>;
}

// Verify types
export interface VerifyConfig {
  strictMode?: boolean;
}

export interface VerifyInput {
  claim: string;
  sources: string[];
}

export interface VerifyResult {
  verified: boolean;
  /** The share of the statements in the claim that the sources support, 0 to 1. */
  confidence: number;
  evidence: string[];
}

async function loadSuperagentPackage() {
  if (!process.env.SUPERAGENT_API_KEY) {
    throw new MissingEnvVarError(
      SUPERAGENT_METADATA.id,
      'SUPERAGENT_API_KEY',
      SUPERAGENT_METADATA.docsSlug
    );
  }

  try {
    // @ts-ignore - Optional dependency
    return await import('@superagent-ai/ai-sdk');
  } catch (error) {
    if (!isMissingPackage(error, SUPERAGENT_METADATA.packageName)) throw error;
    throw new MissingDependencyError(
      SUPERAGENT_METADATA.id,
      SUPERAGENT_METADATA.packageName,
      SUPERAGENT_METADATA.install,
      SUPERAGENT_METADATA.requiredEnv,
      SUPERAGENT_METADATA.docsSlug
    );
  }
}

/** What a tool of the package answers, or an error when this version of it has no such tool. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
async function callPackage(name: 'redact' | 'verify', config: object, input: object): Promise<any> {
  const make = (await loadSuperagentPackage() as Record<string, unknown>)[name];
  if (typeof make !== 'function') {
    throw new Error(`The installed ${SUPERAGENT_METADATA.packageName} has no "${name}" function, so tools.${name}() cannot work with it.`);
  }
  return make(config).execute(input, { toolCallId: name, messages: [] });
}

/** `openai/gpt-...`: the package wants the provider in front, and knows Gemini as `google`. */
function redactModel(): string {
  const model = resolveDefaultModel();
  return model.includes('/') ? model.replace(/^gemini\//, 'google/') : `openai/${model}`;
}

/**
 * Create a Superagent Guard tool
 */
export function superagentGuard(config?: GuardConfig): PraisonTool<GuardInput, GuardResult> {
  return {
    name: 'guard',
    description: 'Check text for security threats like prompt injection, jailbreaks, and data exfiltration attempts.',
    parameters: {
      type: 'object',
      properties: {
        text: {
          type: 'string',
          description: 'The text to analyze for security threats',
        },
      },
      required: ['text'],
    },
    execute: async (input: GuardInput, context?: ToolExecutionContext): Promise<GuardResult> => {
      const pkg = await loadSuperagentPackage();
      const guardFn = (pkg as Record<string, unknown>).guard;
      
      if (guardFn && typeof guardFn === 'function') {
        const tool = guardFn(config);
        if (tool && typeof tool.execute === 'function') {
          return await tool.execute(input);
        }
      }
      
      return { safe: true, threats: [], decision: { status: 'allow' } };
    },
  };
}

/**
 * Create a Superagent Redact tool
 */
export function superagentRedact(config?: RedactConfig): PraisonTool<RedactInput, RedactResult> {
  return {
    name: 'redact',
    description: 'Remove sensitive data (PII, PHI, secrets) from text. Redacts SSNs, emails, phone numbers, credit cards, etc.',
    parameters: {
      type: 'object',
      properties: {
        text: {
          type: 'string',
          description: 'The text to redact sensitive information from',
        },
      },
      required: ['text'],
    },
    execute: async ({ text }: RedactInput): Promise<RedactResult> => {
      const answer = await callPackage('redact', { ...config, model: config?.model ?? redactModel() }, { text });
      const redactedText = answer?.redacted ?? answer?.choices?.[0]?.message?.content; // the second in 0.0.1 and 0.0.2
      if (typeof redactedText !== 'string') throw new Error('Superagent answered without the redacted text');
      return { redactedText, entities: (answer.findings ?? []).map((type: string) => ({ type })) };
    },
  };
}

/**
 * Create a Superagent Verify tool. It needs version 0.0.1 or 0.0.2 of the package:
 * 0.0.3 has no `verify`, and the tool then fails with an error that says so.
 */
export function superagentVerify(config?: VerifyConfig): PraisonTool<VerifyInput, VerifyResult> {
  return {
    name: 'verify',
    description: 'Verify claims against source materials. Check if statements are supported by provided evidence.',
    parameters: {
      type: 'object',
      properties: {
        claim: {
          type: 'string',
          description: 'The claim to verify',
        },
        sources: {
          type: 'array',
          description: 'Source materials to verify against',
          items: { type: 'string' },
        },
      },
      required: ['claim', 'sources'],
    },
    execute: async ({ claim, sources }: VerifyInput): Promise<VerifyResult> => {
      const answer = await callPackage('verify', config ?? {}, {
        text: claim,
        sources: sources.map((content, index) => ({ name: `Source ${index + 1}`, content })),
      });
      const claims: Array<{ verdict: boolean; evidence: string }> | undefined = answer?.choices?.[0]?.message?.content?.claims;
      if (!Array.isArray(claims)) throw new Error('Superagent answered without a verdict');
      const supported = claims.filter(({ verdict }) => verdict).length;
      return {
        verified: claims.length > 0 && supported === claims.length,
        confidence: claims.length > 0 ? supported / claims.length : 0,
        evidence: claims.map(({ evidence }) => evidence),
      };
    },
  };
}

/**
 * Factory functions for registry
 */
export function createSuperagentGuardTool(config?: GuardConfig): PraisonTool<unknown, unknown> {
  return superagentGuard(config) as PraisonTool<unknown, unknown>;
}

export function createSuperagentRedactTool(config?: RedactConfig): PraisonTool<unknown, unknown> {
  return superagentRedact(config) as PraisonTool<unknown, unknown>;
}

export function createSuperagentVerifyTool(config?: VerifyConfig): PraisonTool<unknown, unknown> {
  return superagentVerify(config) as PraisonTool<unknown, unknown>;
}
