/**
 * Speech & Transcription - AI SDK v6 Compatible
 * 
 * Provides speech generation and transcription utilities.
 */

import { getEnv, isOpenAIHost, resolveOpenAIApiKey } from '../llm/openaiClientOptions';
import { withRetries } from '../llm/retry';
import { checkModelRequest } from '../model-harness/guard';
import type { AudioInput } from './audio-input';
import { chatAudioBytes, chatAudioRequest, defaultSpeechModel, usesChatAudio } from './chat-audio';

// ============================================================================
// Types
// ============================================================================

/** Where the provider is, when not where the environment says. */
export interface AudioConnection {
  /** API key (default: the provider's environment variable) */
  apiKey?: string;
  /** Address of the API (default for OpenAI: `OPENAI_BASE_URL`) */
  baseURL?: string;
  /** Time limit of a request, in seconds */
  timeout?: number;
}

export interface GenerateSpeechOptions extends AudioConnection {
  /** Model to use, such as 'elevenlabs/eleven_multilingual_v2'. Default: 'openai/gpt-audio-1.5'. */
  model?: string;
  /** Text to convert to speech */
  text: string;
  /** Voice to use */
  voice?: string;
  /** Speed multiplier (0.25 to 4.0) */
  speed?: number;
  /** Output format */
  format?: 'mp3' | 'opus' | 'aac' | 'flac' | 'wav' | 'pcm';
  /** Further fields for the provider's request, such as `{ instructions }` */
  providerOptions?: Record<string, unknown>;
}

export interface GenerateSpeechResult {
  /** Audio data as Uint8Array */
  audio: Uint8Array;
  /** Audio format */
  format: string;
  /** Duration in seconds (if available) */
  durationSeconds?: number;
  /** Provider metadata */
  providerMetadata?: Record<string, unknown>;
}

export interface TranscribeOptions extends AudioConnection {
  /** Model to use, such as 'deepgram/nova-3'. Default: 'openai/gpt-transcribe'. */
  model?: string;
  /** Recording: bytes, a stream, a URL, a data URI, base64 text or a file path */
  audio: AudioInput;
  /** Language hint (ISO 639-1 code) */
  language?: string;
  /** Prompt to guide transcription */
  prompt?: string;
  /** Temperature for sampling */
  temperature?: number;
  /** 'verbose_json' adds language, duration and segments; 'srt' and 'vtt' return subtitles as the text. OpenAI has all three only on whisper-1 */
  format?: 'json' | 'text' | 'srt' | 'verbose_json' | 'vtt';
  /** Return the time of each word, or fail if the provider gives none (OpenAI: only whisper-1 has them) */
  wordTimestamps?: boolean;
  /** Further fields for the provider's request, such as `{ keywords: ['Rex'] }` */
  providerOptions?: Record<string, unknown>;
}

export interface TranscribeResult {
  /** Transcribed text */
  text: string;
  /** Detected language */
  language?: string;
  /** Duration in seconds */
  durationSeconds?: number;
  /** Segments with timestamps */
  segments?: TranscriptionSegment[];
  /** Word times (with `wordTimestamps`) */
  words?: Array<{ word: string; start: number; end: number }>;
  /** Provider metadata */
  providerMetadata?: Record<string, unknown>;
}

export interface TranscriptionSegment {
  /** Segment ID */
  id: number;
  /** Start time in seconds */
  start: number;
  /** End time in seconds */
  end: number;
  /** Segment text */
  text: string;
  /** Confidence score */
  confidence?: number;
}

// ============================================================================
// Speech Generation
// ============================================================================

/**
 * Generate speech from text.
 * 
 * @example
 * ```typescript
 * const result = await generateSpeech({
 *   model: 'openai/gpt-audio-1.5',
 *   text: 'Hello, world!',
 *   voice: 'alloy'
 * });
 * 
 * // Save to file
 * await fs.writeFile('speech.mp3', result.audio);
 * ```
 */
export async function generateSpeech(options: GenerateSpeechOptions): Promise<GenerateSpeechResult> {
  checkModelRequest(options.model);
  const [provider, model] = parseModel(options.model ?? '');
  
  switch (provider) {
    case 'openai':
      return speakWithOpenAI(model, options);
    case 'elevenlabs':
      return speakWithElevenLabs(model, options);
    default:
      return (await import('./audio-providers')).speakWithVendor(provider, model, options);
  }
}

/** Speech from OpenAI or a server with its API. `model` is sent as it is written. */
export async function speakWithOpenAI(model: string, options: GenerateSpeechOptions): Promise<GenerateSpeechResult> {
  const { baseURL, text, speed } = options;
  const speechModel = model || defaultSpeechModel(baseURL);
  const chat = usesChatAudio(speechModel, baseURL);
  const body = {
    ...(chat ? chatAudioRequest(speechModel, text, options) : {
      model: speechModel,
      input: text,
      voice: options.voice || 'alloy',
      speed: speed === 1 ? undefined : speed,
      response_format: options.format || 'mp3',
    }),
    ...ownOptions('openai', options.providerOptions),
  };
  const response = await openAIRequest('speech generation', chat ? '/chat/completions' : '/audio/speech', options, {
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  return {
    audio: chat
      ? chatAudioBytes(await response.json(), text)
      : new Uint8Array(await response.arrayBuffer()),
    format: options.format || 'mp3',
  };
}

/** Higher sample rates of WAV and PCM need a dearer ElevenLabs plan. */
const ELEVENLABS_FORMATS: Record<string, string | undefined> = {
  mp3: 'mp3_44100_128', wav: 'wav_24000', pcm: 'pcm_24000', opus: 'opus_48000_64', ogg: 'opus_48000_64',
};

/** Speech from ElevenLabs. */
export async function speakWithElevenLabs(model: string, options: GenerateSpeechOptions): Promise<GenerateSpeechResult> {
  const apiKey = options.apiKey || getEnv('ELEVENLABS_API_KEY');
  if (!apiKey) {
    throw new Error('ELEVENLABS_API_KEY environment variable is required for ElevenLabs speech generation');
  }
  const { format = 'mp3', speed } = options;
  const outputFormat = ELEVENLABS_FORMATS[format];
  if (!outputFormat) throw new Error(`ElevenLabs does not offer ${format}. Use mp3, wav, pcm or opus.`);

  const voice = options.voice || '21m00Tcm4TlvDq8ikWAM'; // Default: Rachel
  const baseURL = (options.baseURL || 'https://api.elevenlabs.io').replace(/\/+$/, '').replace(/\/v1$/, '');
  const url = `${baseURL}/v1/text-to-speech/${encodeURIComponent(voice)}${format === 'mp3' ? '' : `?output_format=${outputFormat}`}`;
  const response = await request('ElevenLabs speech generation', url, options.timeout, {
    headers: { 'xi-api-key': apiKey, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text: options.text,
      model_id: model || 'eleven_multilingual_v2',
      voice_settings: { stability: 0.5, similarity_boost: 0.75, ...(speed && speed !== 1 ? { speed } : {}) },
      ...ownOptions('elevenlabs', options.providerOptions),
    }),
  });

  return { audio: new Uint8Array(await response.arrayBuffer()), format };
}

// ============================================================================
// Transcription
// ============================================================================

/**
 * Transcribe audio to text.
 * 
 * @example
 * ```typescript
 * const result = await transcribe({
 *   model: 'openai/gpt-transcribe',
 *   audio: await fs.readFile('audio.mp3')
 * });
 * 
 * console.log(result.text);
 * ```
 */
export async function transcribe(options: TranscribeOptions): Promise<TranscribeResult> {
  checkModelRequest(options.model);
  const [provider, model] = parseModel(options.model ?? '');
  const audio = await (await import('./audio-input')).audioBytes(options.audio);

  return provider === 'openai'
    ? transcribeWithOpenAI(model, audio, options)
    : (await import('./audio-providers')).transcribeWithVendor(provider, model, audio, options);
}

/** `gpt-transcribe` takes a list of languages in place of the single `language` field. */
export function transcriptionLanguageField(model: string): string {
  return isGptTranscribe(model) ? 'languages[]' : 'language';
}

const isGptTranscribe = (model: string): boolean => /(^|\/)gpt-transcribe/.test(model);

let warnedOfWhisper = false;

/** Transcription by OpenAI or a server with its API. `model` is sent as it is written. */
export async function transcribeWithOpenAI(
  model: string,
  audio: Uint8Array,
  options: Omit<TranscribeOptions, 'audio'>
): Promise<TranscribeResult> {
  const { wordTimestamps, language, prompt, temperature, baseURL } = options;
  const detailed = wordTimestamps || options.format === 'verbose_json';
  const subtitles = options.format === 'srt' || options.format === 'vtt';
  // whisper-1 is OpenAI's only model with times.
  const sttModel = model || (detailed || subtitles ? 'whisper-1' : 'gpt-transcribe');
  if (sttModel === 'whisper-1' && isOpenAIHost(openAIUrl('', baseURL)) && !warnedOfWhisper) {
    warnedOfWhisper = true;
    console.warn(
      'OpenAI turns off whisper-1, its only model with times, on February 26, 2027. ' +
      "For times after that, use another provider, such as 'deepgram' or 'groq'."
    );
  }
  const fields: Record<string, unknown> = {
    model: sttModel,
    [transcriptionLanguageField(sttModel)]: language || undefined,
    prompt: prompt || undefined,
    temperature,
    response_format: detailed ? 'verbose_json' : subtitles ? options.format : 'json',
    'timestamp_granularities[]': wordTimestamps ? ['word', 'segment'] : undefined,
  };
  if (temperature !== undefined && isGptTranscribe(sttModel)) {
    delete fields.temperature;
    console.warn(`${sttModel} takes no temperature, so it is left out.`);
  }

  const { audioFileName } = await import('./audio-input');
  const form = new FormData();
  form.append('file', new Blob([audio as BlobPart]), audioFileName(audio));
  for (const [name, value] of Object.entries(fields)) {
    for (const each of [value].flat()) if (each !== undefined) form.append(name, String(each));
  }
  for (const [name, value] of Object.entries(ownOptions('openai', options.providerOptions))) {
    if (Array.isArray(value)) value.forEach((each) => form.append(`${name}[]`, String(each)));
    else form.set(name, String(value));
  }

  const response = await openAIRequest('transcription', '/audio/transcriptions', options, { body: form });
  if (subtitles) return { text: await response.text() };
  const data = await response.json();
  return {
    text: data.text,
    ...(detailed ? {
      language: data.language,
      durationSeconds: data.duration,
      segments: data.segments?.map((s: any, id: number) => ({ id, start: s.start, end: s.end, text: s.text })),
    } : {}),
    ...(wordTimestamps ? { words: (await import('./audio-providers')).readWordTimes(data, 'openai') } : {}),
  };
}

// ============================================================================
// Utilities
// ============================================================================

/** `{ google: {...} }`, or the options of the one provider that is used. */
export const ownOptions = (provider: string, options: Record<string, any> = {}): Record<string, any> => options[provider] ?? options;

/** An OpenAI endpoint, on `OPENAI_BASE_URL` when it is set. */
function openAIUrl(path: string, baseURL = getEnv('OPENAI_BASE_URL')): string {
  return (baseURL || 'https://api.openai.com/v1').replace(/\/+$/, '') + path;
}

function openAIRequest(what: string, path: string, { apiKey, baseURL, timeout }: AudioConnection, init: RequestInit): Promise<Response> {
  const key = resolveOpenAIApiKey(apiKey, baseURL);
  if (!key) throw new Error(`OPENAI_API_KEY environment variable is required for OpenAI ${what}`);
  return request(`OpenAI ${what}`, openAIUrl(path, baseURL), timeout, { ...init, headers: { 'Authorization': `Bearer ${key}`, ...init.headers } });
}

/** POST, and again after a failure that may pass. */
function request(what: string, url: string, timeout: number | undefined, init: RequestInit): Promise<Response> {
  return withRetries(async () => {
    const response = await fetch(url, { ...init, method: 'POST', ...(timeout ? { signal: AbortSignal.timeout(timeout * 1000) } : {}) });
    if (response.ok) return response;
    // `status` and `headers` tell whether, and when, to try again.
    throw Object.assign(new Error(`${what} failed: ${response.status} - ${await response.text()}`), { status: response.status, headers: response.headers });
  });
}

function parseModel(model: string): [string, string] {
  if (model.includes('/')) {
    const [provider, ...rest] = model.split('/');
    return [provider.toLowerCase(), rest.join('/')];
  }
  
  // Infer provider from model name
  if (model.startsWith('tts-') || model.startsWith('whisper') || model.startsWith('gpt-transcribe')) {
    return ['openai', model];
  }
  if (model.startsWith('eleven_')) {
    return ['elevenlabs', model];
  }
  
  return ['openai', model];
}

/**
 * Available speech models.
 */
export const SPEECH_MODELS = {
  openai: {
    'gpt-audio-1.5': { description: 'Chat model that speaks', voices: ['alloy', 'ash', 'ballad', 'coral', 'echo', 'fable', 'nova', 'onyx', 'sage', 'shimmer', 'verse', 'marin', 'cedar'] },
    'tts-1': { description: 'Standard TTS model, turned off on January 6, 2027', voices: ['alloy', 'echo', 'fable', 'onyx', 'nova', 'shimmer'] },
    'tts-1-hd': { description: 'High-definition TTS model, turned off on January 6, 2027', voices: ['alloy', 'echo', 'fable', 'onyx', 'nova', 'shimmer'] },
  },
  elevenlabs: {
    'eleven_multilingual_v2': { description: 'Multilingual model', voices: [] },
    'eleven_flash_v2_5': { description: 'Fast model', voices: [] },
    'eleven_turbo_v2': { description: 'Old fast model: ElevenLabs recommends the Flash models', voices: [] },
  },
};

/**
 * Available transcription models.
 */
export const TRANSCRIPTION_MODELS = {
  openai: {
    'gpt-transcribe': { description: 'GPT Transcribe model', languages: 'auto-detect' },
    'whisper-1': { description: 'Whisper large-v2 model, turned off on February 26, 2027', languages: 'auto-detect' },
  },
};
