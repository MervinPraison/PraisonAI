import { FALLBACK_DEFAULT_MODEL } from '../../../src/llm/default-model';
import { CodeAgent } from '../../../src/agent/code';
import { Judge } from '../../../src/eval/judge';
import { GoalConfig, resolveDefaultModel as resolveGoalDefaultModel } from '../../../src/goal/config';
import { AgentApproval } from '../../../src/approval/backends';
import { ContextManager } from '../../../src/context/manager';
import {
  BALANCED_POLICY,
  MODEL_LIMITS,
  OUTPUT_RESERVES,
} from '../../../src/context/policy';
import { get_default } from '../../../src/config/index';
import { getDefaultProvider } from '../../../src/llm/providers';
import { LLMGuardrail } from '../../../src/guardrails/llm-guardrail';
import { AutoAgents } from '../../../src/auto/index';
import { ImageAgent } from '../../../src/agent/image';
import { QueryRewriterAgent } from '../../../src/agent/query-rewriter';
import { EnhancedAgent } from '../../../src/agent/enhanced';
import { ContextAgent } from '../../../src/agent/context';
import { DeepResearchAgent } from '../../../src/agent/research';
import { PromptExpanderAgent } from '../../../src/agent/prompt-expander';
import { AudioAgent } from '../../../src/agent/audio';
import {
  SPEECH_MODELS,
  TRANSCRIPTION_MODELS,
  transcribe,
} from '../../../src/ai/speech';
import { OpenAIVoiceProvider } from '../../../src/integrations/voice/base';
import { YAMLWorkflowParser } from '../../../src/workflows/yaml-parser';

describe('secondary runtime defaults use FALLBACK_DEFAULT_MODEL (gpt-6-luna)', () => {
  const savedModelEnv = process.env.OPENAI_MODEL_NAME;
  const savedApiKey = process.env.OPENAI_API_KEY;

  beforeEach(() => {
    delete process.env.OPENAI_MODEL_NAME;
    process.env.OPENAI_API_KEY = 'test-key';
  });

  afterEach(() => {
    if (savedModelEnv === undefined) delete process.env.OPENAI_MODEL_NAME;
    else process.env.OPENAI_MODEL_NAME = savedModelEnv;
    if (savedApiKey === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = savedApiKey;
  });

  it('FALLBACK_DEFAULT_MODEL is gpt-6-luna', () => {
    expect(FALLBACK_DEFAULT_MODEL).toBe('gpt-6-luna');
  });

  it('CodeAgent defaults to gpt-6-luna', () => {
    const agent = new CodeAgent({});
    expect((agent as any).llm).toBe('gpt-6-luna');
  });

  it('Judge defaults to gpt-6-luna', () => {
    const judge = new Judge();
    expect(judge.model).toBe('gpt-6-luna');
  });

  it('GoalConfig defaults to gpt-6-luna', () => {
    expect(resolveGoalDefaultModel()).toBe('gpt-6-luna');
    expect(new GoalConfig().model).toBe('gpt-6-luna');
  });

  it('AgentApproval defaults to gpt-6-luna', () => {
    const approval = new AgentApproval();
    expect((approval as any).llm).toBe('gpt-6-luna');
  });

  it('ContextManager and ContextCompactionPolicy default to gpt-6-luna while preserving gpt-4o-mini lookup entries', () => {
    const cm = new ContextManager({ policy: BALANCED_POLICY });
    const budget = cm.evaluateBudget();
    expect(budget).not.toBeNull();
    expect(budget!.details.model).toBe('gpt-6-luna');
    expect(budget!.availableTokens).toBe(889232);

    // Lookup tables still retain gpt-4o-mini for backward compatibility
    expect(MODEL_LIMITS['gpt-4o-mini']).toBe(128000);
    expect(OUTPUT_RESERVES['gpt-4o-mini']).toBe(16384);
  });

  it('YAMLWorkflowParser falls back to gpt-6-luna for object llm without model', () => {
    const parser = new YAMLWorkflowParser();
    const agents = (parser as any).convertRolesToAgents({
      writer: { role: 'Writer', goal: 'Write', llm: { temperature: 0.2 } },
    });
    expect(agents.writer.llm).toEqual({ model: 'gpt-6-luna', temperature: 0.2 });
  });

  it('config get_default and getDefaultProvider default to gpt-6-luna', () => {
    expect(get_default('llm')).toBe('gpt-6-luna');
    const provider = getDefaultProvider({ apiKey: 'test-key' });
    expect(provider.modelId).toBe('gpt-6-luna');
  });

  it('specialized agents and guardrails default to openai/gpt-6-luna', () => {
    expect((new LLMGuardrail({ name: 'g', criteria: 'safe' }) as any).llmModel).toBe('openai/gpt-6-luna');
    expect((new AutoAgents() as any).llmModel).toBe('openai/gpt-6-luna');
    expect((new ImageAgent() as any).llmModel).toBe('openai/gpt-6-luna');
    expect((new QueryRewriterAgent() as any).llmModel).toBe('openai/gpt-6-luna');
    expect((new EnhancedAgent({ instructions: 'hi' }) as any).llmModel).toBe('openai/gpt-6-luna');
    expect((new ContextAgent({ instructions: 'hi' }) as any).llmModel).toBe('openai/gpt-6-luna');
    expect((new DeepResearchAgent() as any).llmModel).toBe('openai/gpt-6-luna');
    expect((new PromptExpanderAgent() as any).llmModel).toBe('openai/gpt-6-luna');
  });
});

describe('transcription defaults migrate whisper-1 -> gpt-transcribe and tts-1 -> gpt-audio-1.5 while keeping the metadata of the old models', () => {
  const originalFetch = global.fetch;
  const savedApiKey = process.env.OPENAI_API_KEY;
  const savedBaseURL = process.env.OPENAI_BASE_URL;

  beforeEach(() => {
    process.env.OPENAI_API_KEY = 'test-key';
    delete process.env.OPENAI_BASE_URL;
  });

  afterEach(() => {
    global.fetch = originalFetch;
    if (savedBaseURL !== undefined) process.env.OPENAI_BASE_URL = savedBaseURL;
    if (savedApiKey === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = savedApiKey;
  });

  it('TRANSCRIPTION_MODELS registers gpt-transcribe while keeping whisper-1 for backward compatibility', () => {
    expect(TRANSCRIPTION_MODELS.openai['gpt-transcribe']).toBeDefined();
    expect(TRANSCRIPTION_MODELS.openai['whisper-1']).toBeDefined();
    expect(SPEECH_MODELS.openai['tts-1']).toBeDefined();
  });

  it('ai/speech transcribe defaults to gpt-transcribe when OpenAI model suffix is empty', async () => {
    let capturedFormData: FormData | undefined;
    global.fetch = jest.fn(async (_url: any, init?: any) => {
      capturedFormData = init?.body as FormData;
      return {
        ok: true,
        json: async () => ({ text: 'hello world' }),
      } as any;
    }) as any;

    const result = await transcribe({
      model: 'openai/',
      audio: new Uint8Array([1, 2, 3]),
    });

    expect(result.text).toBe('hello world');
    expect(capturedFormData?.get('model')).toBe('gpt-transcribe');
  });

  it('OpenAIVoiceProvider.listen defaults to gpt-transcribe and speak to gpt-audio-1.5', async () => {
    const calls: Array<{ url: string; body: any }> = [];
    global.fetch = jest.fn(async (url: any, init?: any) => {
      calls.push({ url: String(url), body: init?.body });
      if (String(url).includes('/audio/transcriptions')) {
        return { ok: true, json: async () => ({ text: 'transcribed' }) } as any;
      }
      return {
        ok: true,
        json: async () => ({ choices: [{ finish_reason: 'stop', message: { audio: { data: 'AAAA', transcript: 'hello' } } }] }),
      } as any;
    }) as any;

    const voice = new OpenAIVoiceProvider({ apiKey: 'test-key' });
    const text = await voice.listen(Buffer.from([1, 2, 3]));
    expect(text).toBe('transcribed');
    expect((calls[0].body as FormData).get('model')).toBe('gpt-transcribe');

    await voice.speak('hello');
    expect(calls[1].url).toBe('https://api.openai.com/v1/chat/completions');
    expect(JSON.parse(calls[1].body).model).toBe('gpt-audio-1.5');
  });

  it.each([
    ['gpt-transcribe', 'languages[]', 'language'],
    ['whisper-1', 'language', 'languages[]'],
  ])('%s receives the language hint as %s', async (model, sent, absent) => {
    const bodies: FormData[] = [];
    global.fetch = jest.fn(async (_url: any, init?: any) => {
      bodies.push(init?.body as FormData);
      return { ok: true, json: async () => ({ text: 'hi' }) } as any;
    }) as any;

    await transcribe({ model: `openai/${model}`, audio: new Uint8Array([1]), language: 'en' });
    await new OpenAIVoiceProvider({ apiKey: 'test-key' }).listen(Buffer.from([1]), { model, language: 'en' });

    expect(bodies).toHaveLength(2);
    for (const body of bodies) {
      expect(body.get(sent)).toBe('en');
      expect(body.has(absent)).toBe(false);
    }
  });

  it('AudioAgent defaults to gpt-audio-1.5, and to tts-1 on another server', () => {
    const saved = process.env.OPENAI_BASE_URL;
    const model = () => (new AudioAgent({ provider: 'openai' }) as any).config.model;
    try {
      delete process.env.OPENAI_BASE_URL;
      expect(model()).toBe('gpt-audio-1.5');
      process.env.OPENAI_BASE_URL = 'http://127.0.0.1:8880/v1';
      expect(model()).toBe('tts-1');
    } finally {
      if (saved === undefined) delete process.env.OPENAI_BASE_URL;
      else process.env.OPENAI_BASE_URL = saved;
    }
  });
});
