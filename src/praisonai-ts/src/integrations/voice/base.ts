/**
 * Base Voice - Abstract class for voice/TTS integrations
 * Matches mastra's MastraVoice pattern
 */

import { speechModelName } from '../../ai/chat-audio';
import { speakWithElevenLabs, speakWithOpenAI, transcribeWithOpenAI } from '../../ai/speech';
import { setHidden } from '../../utils/hidden';

export interface VoiceConfig {
  apiKey?: string;
  /** Speech model */
  model?: string;
  voice?: string;
  /** Address of the API (default for OpenAI: `OPENAI_BASE_URL`) */
  baseURL?: string;
}

export interface SpeakOptions {
  voice?: string;
  speed?: number;
  /** For your own provider: OpenAI and ElevenLabs have no pitch setting */
  pitch?: number;
  format?: 'mp3' | 'wav' | 'ogg' | 'opus';
}

export interface ListenOptions {
  language?: string;
  model?: string;
}

export interface Speaker {
  id: string;
  name: string;
  language?: string;
  gender?: 'male' | 'female' | 'neutral';
}

/**
 * Abstract base class for voice providers
 */
export abstract class BaseVoiceProvider {
  readonly name: string;
  protected apiKey!: string | undefined;
  protected defaultVoice?: string;

  constructor(config: VoiceConfig & { name?: string }) {
    this.name = config.name || 'VoiceProvider';
    setHidden(this, { apiKey: config.apiKey });
    this.defaultVoice = config.voice;
  }

  /**
   * Convert text to speech
   */
  abstract speak(text: string, options?: SpeakOptions): Promise<Buffer | ReadableStream>;

  /**
   * Convert speech to text
   */
  abstract listen(audio: Buffer | ReadableStream, options?: ListenOptions): Promise<string>;

  /**
   * Get available voices/speakers
   */
  abstract getSpeakers(): Promise<Speaker[]>;

  /**
   * Check if provider is available
   */
  abstract isAvailable(): Promise<boolean>;
}

/** What the ready-made providers send. */
function speechOptions(provider: string, text: string, { speed, pitch, format }: SpeakOptions = {}) {
  if (pitch !== undefined) console.warn(`${provider} has no pitch setting, so it is left out.`);
  return { text, speed, format: format === 'ogg' ? 'opus' as const : format };
}

/**
 * OpenAI Voice Provider (speech and transcription)
 */
export class OpenAIVoiceProvider extends BaseVoiceProvider {
  private readonly model?: string;
  private readonly baseURL?: string;

  constructor(config: VoiceConfig = {}) {
    super({ ...config, name: 'OpenAIVoice' });
    this.apiKey = config.apiKey || process.env.OPENAI_API_KEY;
    this.model = config.model;
    this.baseURL = config.baseURL;
    this.defaultVoice = config.voice || 'alloy';
  }

  async speak(text: string, options?: SpeakOptions): Promise<Buffer> {
    if (!this.apiKey) {
      throw new Error('OpenAI API key required for TTS');
    }

    const model = speechModelName(this.model ?? '', this.baseURL);
    return toBuffer((await speakWithOpenAI(model, this.request(text, options))).audio);
  }

  private request(text: string, options?: SpeakOptions) {
    const { apiKey, baseURL } = this;
    return { ...speechOptions(this.name, text, options), voice: options?.voice || this.defaultVoice, apiKey, baseURL };
  }

  async listen(audio: Buffer | ReadableStream, options?: ListenOptions): Promise<string> {
    if (!this.apiKey) {
      throw new Error('OpenAI API key required for transcription');
    }

    const { apiKey, baseURL } = this;
    const { audioBytes } = await import('../../ai/audio-input');
    const { text } = await transcribeWithOpenAI(options?.model ?? '', await audioBytes(audio), { language: options?.language, apiKey, baseURL });
    return text;
  }

  async getSpeakers(): Promise<Speaker[]> {
    return [
      { id: 'alloy', name: 'Alloy', gender: 'neutral' },
      { id: 'echo', name: 'Echo', gender: 'male' },
      { id: 'fable', name: 'Fable', gender: 'neutral' },
      { id: 'onyx', name: 'Onyx', gender: 'male' },
      { id: 'nova', name: 'Nova', gender: 'female' },
      { id: 'shimmer', name: 'Shimmer', gender: 'female' }
    ];
  }

  async isAvailable(): Promise<boolean> {
    return !!this.apiKey;
  }
}

/**
 * ElevenLabs Voice Provider
 */
export class ElevenLabsVoiceProvider extends BaseVoiceProvider {
  private readonly model?: string;
  private readonly baseURL?: string;

  constructor(config: VoiceConfig = {}) {
    super({ ...config, name: 'ElevenLabsVoice' });
    this.apiKey = config.apiKey || process.env.ELEVENLABS_API_KEY;
    this.model = config.model;
    this.baseURL = config.baseURL;
  }

  async speak(text: string, options?: SpeakOptions): Promise<Buffer> {
    if (!this.apiKey) {
      throw new Error('ElevenLabs API key required');
    }

    return toBuffer((await speakWithElevenLabs(this.model ?? '', this.request(text, options))).audio);
  }

  private request(text: string, options?: SpeakOptions) {
    const { apiKey, baseURL } = this;
    return { ...speechOptions(this.name, text, options), voice: options?.voice || this.defaultVoice, apiKey, baseURL };
  }

  async listen(_audio: Buffer | ReadableStream, _options?: ListenOptions): Promise<string> {
    throw new Error("ElevenLabsVoiceProvider only speaks. For speech-to-text, use new AudioAgent({ provider: 'elevenlabs' }).transcribe(audio).");
  }

  async getSpeakers(): Promise<Speaker[]> {
    if (!this.apiKey) {
      return [];
    }

    const baseURL = (this.baseURL || 'https://api.elevenlabs.io').replace(/\/+$/, '').replace(/\/v1$/, '');
    const response = await fetch(`${baseURL}/v1/voices`, {
      headers: {
        'xi-api-key': this.apiKey
      }
    });

    if (!response.ok) {
      return [];
    }

    const data = await response.json();
    return (data.voices || []).map((v: any) => ({
      id: v.voice_id,
      name: v.name,
      gender: v.labels?.gender
    }));
  }

  async isAvailable(): Promise<boolean> {
    return !!this.apiKey;
  }
}

const toBuffer = (bytes: Uint8Array): Buffer => Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);

// Factory functions
export function createOpenAIVoice(config?: VoiceConfig): OpenAIVoiceProvider {
  return new OpenAIVoiceProvider(config);
}

export function createElevenLabsVoice(config?: VoiceConfig): ElevenLabsVoiceProvider {
  return new ElevenLabsVoiceProvider(config);
}
