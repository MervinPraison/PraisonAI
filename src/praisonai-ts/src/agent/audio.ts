/**
 * AudioAgent - Speech synthesis and transcription agent
 * 
 * OpenAI, servers with OpenAI's API, and speech from ElevenLabs need no further
 * package. The other providers need the AI SDK, such as:
 * npm install ai @ai-sdk/deepgram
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
 * const { audio } = await agent.speak('Hello, world!'); // a Buffer
 * await agent.say('Hello, world!', 'hello.mp3');         // or a file
 * ```
 * 
 * @example Speech-to-Text
 * ```typescript
 * const agent = new AudioAgent({ provider: 'openai' });
 * 
 * const { text } = await agent.transcribe('./audio.mp3');
 * console.log(text); // "Hello, world!"
 * ```
 */

import { checkModelRequest } from '../model-harness/guard';
import { randomUUID } from '../utils/uuid';
import { connectionOf } from '../llm/openaiClientOptions';
import { setHidden } from '../utils/hidden';
import { defaultSpeechModel, speechModelName } from '../ai/chat-audio';
import { speakWithElevenLabs, speakWithOpenAI, transcribeWithOpenAI, type AudioConnection } from '../ai/speech';
import { saveFile } from './features/media-input';

/**
 * Supported audio providers
 */
export type AudioProvider = 'openai' | 'elevenlabs' | 'google' | 'deepgram' | 'groq';
const PROVIDERS: readonly string[] = ['openai', 'elevenlabs', 'google', 'deepgram', 'groq'];
const isProvider = (name: string | undefined): name is AudioProvider => !!name && PROVIDERS.includes(name);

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
    /** Voice to use for TTS (default: 'alloy' on OpenAI, the provider's own elsewhere) */
    voice?: string;
    /** Speech or transcription model. A name such as 'elevenlabs/eleven_v4' also chooses the provider */
    model?: string;
    /** Same as `model` */
    llm?: string;
    /** Audio output format */
    format?: AudioFormat;
    /** Speed multiplier for TTS (0.25 to 4.0) */
    speed?: number;
    /** Language for transcription */
    language?: string;
    /** The same settings and a few more in one object, as in Python. The options above win */
    audio?: boolean | AudioConfig;
    /** API key (default: the provider's environment variable) */
    apiKey?: string;
    /** Address of the API (default for OpenAI: `OPENAI_BASE_URL`) */
    baseURL?: string;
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
    /** Also save the speech to this file */
    output?: string;
}

/**
 * Options for transcribe method
 */
export interface TranscribeOptions {
    /** Transcription model for this call */
    model?: string;
    /** Language hint for transcription */
    language?: string;
    /** Names and context that help the model (OpenAI and compatible servers) */
    prompt?: string;
    /** Sampling temperature (OpenAI and compatible servers; gpt-transcribe takes none) */
    temperature?: number;
    /** Include word-level timestamps, or fail if the provider returns none (OpenAI: uses whisper-1, off from February 26, 2027) */
    timestamps?: boolean;
    /** Return detailed segments (OpenAI: uses whisper-1 too) */
    segments?: boolean;
}

/**
 * Result from speak method
 */
export interface SpeakResult {
    /** Audio data */
    audio: Buffer;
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

/** Whether a model name is of one that listens, not one that speaks. */
const LISTENS = /transcribe|whisper|scribe|^nova-/;

/**
 * AudioAgent - Speech synthesis and transcription
 */
export class AudioAgent {
    readonly id: string;
    readonly name: string;
    private config: Required<Omit<AudioAgentConfig, 'name' | 'language' | 'voice' | 'llm' | 'audio' | 'apiKey' | 'baseURL'>>
        & { language?: string; voice?: string; temperature?: number };
    private readonly connection!: AudioConnection;
    private readonly listener?: string;

    constructor(config: AudioAgentConfig = {}) {
        const audio = typeof config.audio === 'object' ? config.audio : {};
        const chosen = config.model ?? config.llm;
        const [, prefix, rest] = /^(\w+)\/(.+)$/.exec(chosen ?? '') ?? [];
        const provider = config.provider ?? (isProvider(prefix) ? prefix : 'openai');
        // OpenAI's prefix stays: other servers with its API can need it.
        const model = prefix === provider && provider !== 'openai' ? rest : chosen;
        const listens = !!model && LISTENS.test(model);

        const own = connectionOf(config);
        const more = connectionOf(audio);
        this.id = randomUUID();
        this.name = config.name ?? `AudioAgent_${randomUUID().slice(0, 8)}`;
        setHidden(this, {
            connection: {
                apiKey: own.apiKey ?? more.apiKey,
                baseURL: own.baseURL ?? more.baseURL,
                timeout: audio.timeout,
            },
        });
        this.listener = listens ? model : undefined;
        this.config = {
            provider,
            voice: config.voice ?? audio.voice ?? (provider === 'openai' ? 'alloy' : undefined),
            // Empty: the provider's own default.
            model: model && !listens ? model : provider === 'openai' ? defaultSpeechModel(this.connection.baseURL) : '',
            format: config.format ?? audio.responseFormat ?? 'mp3',
            speed: config.speed ?? audio.speed ?? 1.0,
            // No default: a wrong hint makes speech in other languages come out wrong.
            language: config.language ?? audio.language,
            temperature: audio.temperature,
            verbose: config.verbose ?? false,
        };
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
     * const { audio } = await agent.speak('Hello, world!');
     * fs.writeFileSync('output.mp3', audio);
     *
     * await agent.speak('Hello, world!', { output: 'output.mp3' }); // the same
     * ```
     */
    async speak(text: string, options?: SpeakOptions): Promise<SpeakResult> {
        const { provider } = this.config;
        const chosen = options?.model ?? this.config.model;
        const model = provider === 'openai' ? speechModelName(chosen, this.connection.baseURL) : chosen;
        const request = {
            ...this.connection,
            model: `${provider}/${model}`,
            text,
            voice: options?.voice ?? this.config.voice,
            speed: options?.speed ?? this.config.speed,
            format: options?.format ?? this.config.format,
        };

        if (this.config.verbose) {
            console.log(`[AudioAgent] Speaking with ${provider}/${model || 'default'}, voice: ${request.voice ?? 'default'}`);
        }
        checkModelRequest(request.model);

        const { audio: bytes, format } = provider === 'openai' ? await speakWithOpenAI(model, request)
            : provider === 'elevenlabs' ? await speakWithElevenLabs(model, request)
            : await (await import('../ai/audio-providers')).speakWithVendor(provider, model, request);
        if (options?.output) await saveFile(options.output, bytes);

        return { audio: Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength), format };
    }

    /**
     * Speak into a file (Python: `say`)
     *
     * @returns The path of the file
     */
    async say(text: string, output = 'output.mp3', options?: Omit<SpeakOptions, 'output'>): Promise<string> {
        await this.speak(text, { ...options, output });
        return output;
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
        const { provider } = this.config;

        if (this.config.verbose) {
            console.log(`[AudioAgent] Transcribing with ${provider}`);
        }
        checkModelRequest(`${provider} transcription`);

        const model = options?.model ?? this.listener ?? '';
        const request = {
            ...this.connection,
            model: `${provider}/${model}`,
            language: options?.language ?? this.config.language,
            prompt: options?.prompt,
            temperature: options?.temperature ?? this.config.temperature,
            wordTimestamps: options?.timestamps,
            // Times come only with this one.
            format: options?.segments ? 'verbose_json' as const : undefined,
        };
        const { audioBytes, readAudioFile } = await import('../ai/audio-input');
        // A string is a link or a path here, never base64.
        const audio = typeof audioInput === 'string' && !/^(https?|data):/i.test(audioInput)
            ? await readAudioFile(audioInput)
            : await audioBytes(audioInput);
        const result = provider === 'openai'
            ? await transcribeWithOpenAI(speechModelName(model, this.connection.baseURL), audio, request)
            : await (await import('../ai/audio-providers')).transcribeWithVendor(provider, model, audio, request);

        return {
            text: result.text,
            language: result.language,
            duration: result.durationSeconds,
            words: result.words,
            segments: options?.segments
                ? result.segments?.map(({ text, start, end }) => ({ text, start, end }))
                : undefined,
        };
    }

    /** Transcribe and return only the text (Python: `listen`) */
    async listen(audioInput: string | Buffer | ArrayBuffer, options?: TranscribeOptions): Promise<string> {
        return (await this.transcribe(audioInput, options)).text;
    }

    /**
     * Chat method for agent-like interface
     * Determines whether to speak or transcribe based on input
     */
    async chat(input: string): Promise<string> {
        // If input looks like a file path, transcribe it
        if (/\.(mp3|wav|m4a|ogg|flac|webm|mp4|mpga|mpeg)$/i.test(input) || /^https?:\/\/\S+$/i.test(input)) {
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
