/**
 * AudioAgent - Speech synthesis and transcription agent
 * 
 * Wraps AI SDK's generateSpeech and transcribe functions for
 * text-to-speech and speech-to-text capabilities.
 * 
 * Requires AI SDK: npm install ai @ai-sdk/openai
 * (OpenAI speech with the default model works without it)
 * 
 * @example Text-to-Speech
 * ```typescript
 * import { AudioAgent } from 'praisonai';
 * 
 * const agent = new AudioAgent({
 *   provider: 'openai',
 *   voice: 'alloy'
 * });
 * 
 * const audio = await agent.speak('Hello, world!');
 * // Returns audio buffer
 * ```
 * 
 * @example Speech-to-Text
 * ```typescript
 * const agent = new AudioAgent({ provider: 'openai' });
 * 
 * const text = await agent.transcribe('./audio.mp3');
 * console.log(text); // "Hello, world!"
 * ```
 */

import { loadOpenAIProvider } from '../ai/load-ai-sdk';
import { checkModelRequest } from '../model-harness/guard';
import { randomUUID } from '../utils/uuid';
import { optionalImport } from '../utils/optional-import';
import { OpenAIFetchClient } from '../llm/openai-fetch';
import { buildOpenAIClientOptions, resolveOpenAIApiKey } from '../llm/openaiClientOptions';
import { withRetries } from '../llm/retry';
import { chatAudioBytes, chatAudioRequest, defaultSpeechModel, speechModelName, usesChatAudio } from '../ai/chat-audio';

/**
 * Supported audio providers
 */
export type AudioProvider = 'openai' | 'elevenlabs' | 'google' | 'deepgram' | 'groq';
const PROVIDERS: readonly AudioProvider[] = ['openai', 'elevenlabs', 'google', 'deepgram', 'groq'];

/**
 * Voice options by provider
 */
export type OpenAIVoice = 'alloy' | 'echo' | 'fable' | 'onyx' | 'nova' | 'shimmer';
export type ElevenLabsVoice = string; // Voice ID from ElevenLabs

/**
 * Audio format options
 */
export type AudioFormat = 'mp3' | 'opus' | 'aac' | 'flac' | 'wav' | 'pcm';

/**
 * Audio processing settings.
 *
 * Python parity: praisonaiagents/agent/audio_agent.py `AudioConfig` dataclass
 * (voice, speed, response_format, language, temperature, timeout, api_base, api_key).
 */
export interface AudioConfig {
  /** TTS voice (Python default "alloy") */
  voice?: string;
  /** TTS playback speed (Python default 1.0) */
  speed?: number;
  /** TTS output format (Python `response_format`, default "mp3") */
  responseFormat?: AudioFormat;
  /** STT language hint (Python default None) */
  language?: string;
  /** STT sampling temperature (Python default 0.0) */
  temperature?: number;
  /** Request timeout in seconds (Python default 600) */
  timeout?: number;
  /** API base URL override (Python `api_base`) */
  apiBase?: string;
  /** API key override (Python `api_key`) */
  apiKey?: string;
}

/**
 * Configuration for AudioAgent
 */
export interface AudioAgentConfig {
    /** Name of the agent */
    name?: string;
    /** Audio provider (default: 'openai') */
    provider?: AudioProvider;
    /** Voice to use for TTS */
    voice?: string;
    /** TTS model to use (provider-specific) */
    model?: string;
    /** Audio output format */
    format?: AudioFormat;
    /** Speed multiplier for TTS (0.25 to 4.0) */
    speed?: number;
    /** Language for transcription */
    language?: string;
    /** Enable verbose logging */
    verbose?: boolean;
}

/**
 * Options for speak method
 */
export interface SpeakOptions {
    /** Override voice for this call */
    voice?: string;
    /** Override model for this call */
    model?: string;
    /** Override format for this call */
    format?: AudioFormat;
    /** Override speed for this call */
    speed?: number;
}

/**
 * Options for transcribe method
 */
export interface TranscribeOptions {
    /** Language hint for transcription */
    language?: string;
    /** Include word-level timestamps, or fail if the provider returns none (OpenAI: uses whisper-1) */
    timestamps?: boolean;
    /** Return detailed segments */
    segments?: boolean;
}

/**
 * Result from speak method
 */
export interface SpeakResult {
    /** Audio data as Buffer or ArrayBuffer */
    audio: Buffer | ArrayBuffer;
    /** Duration in seconds (if available) */
    duration?: number;
    /** Audio format */
    format: string;
}

/**
 * Result from transcribe method
 */
export interface TranscribeResult {
    /** Transcribed text */
    text: string;
    /** Detected language */
    language?: string;
    /** Duration in seconds */
    duration?: number;
    /** Word-level timestamps (if requested) */
    words?: Array<{ word: string; start: number; end: number }>;
    /** Segments (if requested) */
    segments?: Array<{ text: string; start: number; end: number }>;
}

/** What each provider needs to be told before it returns word times. Deepgram always does. */
const WORD_TIME_OPTIONS: Partial<Record<AudioProvider, Record<string, unknown>>> = {
    openai: { timestampGranularities: ['word', 'segment'] },
    groq: { responseFormat: 'verbose_json', timestampGranularities: ['word', 'segment'] },
};

/** Word times from the provider's own answer: most AI SDK versions do not pass them on. */
function readWordTimes(result: any, provider: AudioProvider): TranscribeResult['words'] {
    const body = result.responses?.[0]?.body;
    const words = body?.words ?? body?.results?.channels?.[0]?.alternatives?.[0]?.words; // the latter: Deepgram
    if (!Array.isArray(words)) {
        throw new Error(
            `No word timestamps came back from '${provider}'. Update ai and @ai-sdk/${provider}, ` +
            'or call transcribe() without `timestamps`.'
        );
    }
    return words.map(({ word, start, end }) => ({ word, start, end }));
}

/**
 * AudioAgent - Speech synthesis and transcription
 */
export class AudioAgent {
    readonly id: string;
    readonly name: string;
    private config: Required<Omit<AudioAgentConfig, 'name' | 'language'>> & { language?: string };

    constructor(config: AudioAgentConfig = {}) {
        this.id = randomUUID();
        this.name = config.name ?? `AudioAgent_${randomUUID().slice(0, 8)}`;
        this.config = {
            provider: config.provider ?? 'openai',
            voice: config.voice ?? 'alloy',
            model: config.model ?? this.getDefaultModel(config.provider ?? 'openai'),
            format: config.format ?? 'mp3',
            speed: config.speed ?? 1.0,
            // No default: a wrong hint makes speech in other languages come out wrong.
            language: config.language,
            verbose: config.verbose ?? false,
        };
    }

    /**
     * Get default TTS model for provider
     */
    private getDefaultModel(provider: AudioProvider): string {
        switch (provider) {
            case 'openai':
                return defaultSpeechModel();
            case 'elevenlabs':
                return 'eleven_multilingual_v2';
            case 'google':
                return 'text-to-speech';
            case 'deepgram':
                return 'aura-asteria-en';
            case 'groq':
                return 'whisper-large-v3';
            default:
                return 'tts-1';
        }
    }

    /**
     * Generate speech from text (Text-to-Speech)
     * 
     * @param text - Text to convert to speech
     * @param options - Override options for this call
     * @returns Audio data with metadata
     * 
     * @example
     * ```typescript
     * const result = await agent.speak('Hello, world!');
     * fs.writeFileSync('output.mp3', result.audio);
     * ```
     */
    async speak(text: string, options?: SpeakOptions): Promise<SpeakResult> {
        const voice = options?.voice ?? this.config.voice;
        const chosen = options?.model ?? this.config.model;
        const model = this.config.provider === 'openai' ? speechModelName(chosen) : chosen;
        const speed = options?.speed ?? this.config.speed;
        const format = options?.format ?? this.config.format;

        if (this.config.verbose) {
            console.log(`[AudioAgent] Speaking with ${this.config.provider}/${model}, voice: ${voice}`);
        }
        checkModelRequest(`${this.config.provider}/${model}`);

        // The AI SDK has no audio output for chat models.
        if (this.config.provider === 'openai' && usesChatAudio(model)) {
            const client = new OpenAIFetchClient(buildOpenAIClientOptions({ apiKey: resolveOpenAIApiKey() }));
            const request = chatAudioRequest(model, text, { voice, format, speed });
            const bytes = chatAudioBytes(await withRetries(() => client.post('/chat/completions', request)), text);
            return { audio: Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength), format };
        }

        // Lazy import AI SDK
        const sdk: any = await this.load('ai', () => import('ai'));
        // ai 7 dropped the prefix
        const generateSpeech = sdk.generateSpeech ?? sdk.experimental_generateSpeech;

        // Get provider-specific speech model
        const speechModel = await this.getSpeechModel(model, voice);

        const result = await generateSpeech({
            model: speechModel,
            text,
            voice,
            outputFormat: format,
            // Not every provider supports speed, so 1x is left out.
            ...(speed !== 1 ? { speed } : {}),
        });

        const { uint8Array: bytes } = result.audio;
        return {
            audio: Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength),
            format,
            duration: result.duration, // If available
        };
    }

    /** Load one of the AI SDK's packages, or say which ones this provider needs. */
    private load<T>(packageName: string, load: () => Promise<T>): Promise<T> {
        const { provider } = this.config;
        const install = PROVIDERS.includes(provider) ? ['ai', `@ai-sdk/${provider}`] : ['ai'];
        return optionalImport(packageName, load, { neededBy: 'AudioAgent', install });
    }

    /**
     * Get provider-specific speech model
     */
    private async getSpeechModel(model: string, voice: string): Promise<any> {
        switch (this.config.provider) {
            case 'openai': {
                const openai = await this.load('@ai-sdk/openai', loadOpenAIProvider);
                return openai.speech(model);
            }
            case 'elevenlabs': {
                // @ts-ignore - optional dependency
                const elevenlabsModule: any = await this.load('@ai-sdk/elevenlabs', () => import('@ai-sdk/elevenlabs'));
                return elevenlabsModule.elevenlabs.speech(model);
            }
            case 'google': {
                const { google } = await this.load('@ai-sdk/google', () => import('@ai-sdk/google'));
                return (google as any).speech?.(model) ?? google(model);
            }
            default:
                throw new Error(`Provider ${this.config.provider} not supported for TTS`);
        }
    }

    /**
     * Transcribe audio to text (Speech-to-Text)
     * 
     * @param audioInput - Audio file path, URL, or Buffer
     * @param options - Transcription options
     * @returns Transcribed text with metadata
     * 
     * @example From file
     * ```typescript
     * const result = await agent.transcribe('./audio.mp3');
     * console.log(result.text);
     * ```
     * 
     * @example From Buffer
     * ```typescript
     * const audioBuffer = fs.readFileSync('./audio.mp3');
     * const result = await agent.transcribe(audioBuffer);
     * ```
     */
    async transcribe(
        audioInput: string | Buffer | ArrayBuffer,
        options?: TranscribeOptions
    ): Promise<TranscribeResult> {
        const language = options?.language ?? this.config.language;

        if (this.config.verbose) {
            console.log(`[AudioAgent] Transcribing with ${this.config.provider}`);
        }
        checkModelRequest(`${this.config.provider} transcription`);

        // Lazy import AI SDK
        const sdk: any = await this.load('ai', () => import('ai'));
        // ai 7 dropped the prefix
        const transcribe = sdk.transcribe ?? sdk.experimental_transcribe;

        // Convert input to appropriate format
        const audio = await this.prepareAudioInput(audioInput);

        // Get provider-specific transcription model
        const transcriptionModel = await this.getTranscriptionModel(options?.timestamps);
        const providerOptions = {
            ...(language ? { language } : {}),
            ...(options?.timestamps ? WORD_TIME_OPTIONS[this.config.provider] : {}),
        };

        const result = await transcribe({
            model: transcriptionModel,
            audio,
            ...(Object.keys(providerOptions).length > 0
                ? { providerOptions: { [this.config.provider]: providerOptions } }
                : {}),
        });

        return {
            text: result.text,
            language: result.language,
            duration: result.durationInSeconds,
            words: options?.timestamps ? readWordTimes(result, this.config.provider) : undefined,
            segments: options?.segments
                ? result.segments?.map((s: any) => ({ text: s.text, start: s.startSecond, end: s.endSecond }))
                : undefined,
        };
    }

    /**
     * Prepare audio input for transcription: the bytes, or a URL the AI SDK downloads
     */
    private async prepareAudioInput(input: string | Buffer | ArrayBuffer): Promise<Uint8Array | ArrayBuffer | URL> {
        if (typeof input === 'string') {
            // Check if it's a URL
            if (input.startsWith('http://') || input.startsWith('https://')) {
                return new URL(input);
            }

            // Assume it's a file path - load with fs
            const fs = await import('fs').catch(() => null);
            if (!fs) {
                throw new Error('File loading requires Node.js fs module');
            }

            return fs.readFileSync(input);
        }

        return input;
    }

    /**
     * Get provider-specific transcription model
     */
    private async getTranscriptionModel(wordTimes = false): Promise<any> {
        switch (this.config.provider) {
            case 'openai': {
                const openai = await this.load('@ai-sdk/openai', loadOpenAIProvider);
                // whisper-1 is OpenAI's only model with word times.
                return openai.transcription(wordTimes ? 'whisper-1' : 'gpt-transcribe');
            }
            case 'groq': {
                // @ts-ignore - optional dependency
                const groqModule: any = await this.load('@ai-sdk/groq', () => import('@ai-sdk/groq'));
                return (groqModule.groq as any).transcription?.('whisper-large-v3') ?? groqModule.groq('whisper-large-v3');
            }
            case 'deepgram': {
                // @ts-ignore - optional dependency
                const deepgramModule: any = await this.load('@ai-sdk/deepgram', () => import('@ai-sdk/deepgram'));
                return (deepgramModule.deepgram as any).transcription?.('nova-2') ?? deepgramModule.deepgram('nova-2');
            }
            default:
                throw new Error(`Provider ${this.config.provider} not supported for transcription`);
        }
    }

    /**
     * Chat method for agent-like interface
     * Determines whether to speak or transcribe based on input
     */
    async chat(input: string): Promise<string> {
        // If input looks like a file path, transcribe it
        if (input.endsWith('.mp3') || input.endsWith('.wav') ||
            input.endsWith('.m4a') || input.endsWith('.ogg') ||
            input.startsWith('http')) {
            const result = await this.transcribe(input);
            return result.text;
        }

        // Otherwise, speak the text and return info
        const result = await this.speak(input);
        return `[Audio generated: ${result.format}, ${result.audio.byteLength} bytes]`;
    }
}

/**
 * Factory function to create AudioAgent
 */
export function createAudioAgent(config?: AudioAgentConfig): AudioAgent {
    return new AudioAgent(config);
}

// Default export
export default AudioAgent;
