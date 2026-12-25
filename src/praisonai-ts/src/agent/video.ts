/**
 * VideoAgent - Makes videos, and answers questions about them
 * 
 * Python parity with praisonaiagents/agent/video_agent.py, which makes videos.
 * Analysing them is only in this SDK.
 */

import { Agent } from './simple';
import { connectionOf } from '../llm/openaiClientOptions';
import { setHidden } from '../utils/hidden';
import { mediaModel, saveFile, type MediaConnection } from './features/media-input';
import type { VideoFrame } from './features/video-frames';
import type { GeneratedVideo, GenerateVideoOptions, VideoGenerationConfig, VideoGenerator } from './features/video-generation';

export type { GeneratedVideo, GenerateVideoOptions } from './features/video-generation';

// ============================================================================
// Configuration Types
// ============================================================================

/**
 * Configuration for Video settings: those for making videos (`seconds`, `size`,
 * `inputReference`, ...) and these for analysing them.
 */
export interface VideoConfig extends VideoGenerationConfig {
  /** Maximum video duration in seconds */
  maxDuration?: number;
  /** Frame extraction rate (frames per second) */
  frameRate?: number;
  /** Maximum frames to analyze */
  maxFrames?: number;
  /** Time limit for reading the video, in seconds */
  timeout?: number;
  /** Also turn the sound into text with OpenAI, for the model and as `transcript` (default false) */
  transcribeAudio?: boolean;
}

/**
 * Result of video analysis.
 */
export interface VideoResult {
  /** Overall description */
  description: string;
  /** Per-frame analysis */
  frames?: Array<{
    timestamp: number;
    description: string;
  }>;
  /** Audio transcription if available */
  transcript?: string;
  /** Duration in seconds */
  duration?: number;
  /** Additional metadata */
  metadata?: Record<string, any>;
}

/**
 * Configuration for creating a VideoAgent.
 */
export interface VideoAgentConfig extends MediaConnection {
  /** Agent name */
  name?: string;
  /** Model that looks at videos (it must accept images) */
  llm?: string;
  /** Model that makes videos. Default: `PRAISONAI_VIDEO_MODEL` or gemini/gemini-omni-1.2-flash */
  videoModel?: string;
  /** Video configuration */
  video?: boolean | VideoConfig;
  /** System instructions */
  instructions?: string;
  /** Enable verbose output */
  verbose?: boolean;
}

// ============================================================================
// Default Configuration
// ============================================================================

const DEFAULT_VIDEO_CONFIG = {
  maxDuration: 300,
  frameRate: 1,
  maxFrames: 30,
  timeout: 600,
  transcribeAudio: false,
};

// ============================================================================
// VideoAgent Class
// ============================================================================

/**
 * Agent that makes videos, and answers questions about them.
 * 
 * Videos are made by Google's Gemini Omni (set `GOOGLE_API_KEY`; Google charges
 * for each video).
 * 
 * To analyse one: chat models take pictures, not video files, so the agent sends still frames
 * spread over the video (see `frameRate`, `maxFrames` and `maxDuration`). This
 * needs the `ffmpeg` command; without it every method says so and throws.
 * The sound is left out unless `transcribeAudio` is set.
 * 
 * @example
 * ```typescript
 * import { VideoAgent } from 'praisonai';
 * 
 * const agent = new VideoAgent({ llm: 'gpt-6-luna' });
 * 
 * // Make a video
 * await agent.start('A serene lake at sunset', { output: 'lake.mp4' });
 * 
 * // Analyze a video
 * const result = await agent.analyze('https://example.com/video.mp4');
 * console.log(result.description);
 * ```
 */
export class VideoAgent {
  static readonly DEFAULT_MODEL = 'gpt-6-luna';

  readonly name: string;
  private readonly llm: string;
  private readonly videoModel?: string;
  private readonly instructions?: string;
  private readonly verbose: boolean;
  private readonly videoConfig!: VideoConfig & typeof DEFAULT_VIDEO_CONFIG;
  private readonly connection!: MediaConnection;

  constructor(config: VideoAgentConfig = {}) {
    this.name = config.name || 'VideoAgent';
    this.llm = config.llm || process.env.OPENAI_MODEL_NAME || VideoAgent.DEFAULT_MODEL;
    this.videoModel = config.videoModel || process.env.PRAISONAI_VIDEO_MODEL;
    this.instructions = config.instructions;
    this.verbose = config.verbose ?? true;
    setHidden(this, {
      videoConfig: { ...DEFAULT_VIDEO_CONFIG, ...(typeof config.video === 'object' ? config.video : {}) },
      connection: connectionOf(config),
    });
  }

  private buildSystemPrompt(): string {
    let prompt = `You are an expert video analyst.
You can analyze videos, describe their contents, identify actions and events, and answer questions about video content.`;

    if (this.instructions) {
      prompt += `\n\nAdditional instructions: ${this.instructions}`;
    }

    return prompt;
  }

  private log(message: string): void {
    if (this.verbose) {
      console.log(message);
    }
  }

  // --------------------------------------------------------------------------
  // Making videos
  // --------------------------------------------------------------------------

  private async generator(): Promise<VideoGenerator> {
    const { VideoGenerator, DEFAULT_VIDEO_MODEL } = await import('./features/video-generation');
    return new VideoGenerator(this.videoModel || DEFAULT_VIDEO_MODEL, this.videoConfig);
  }

  /**
   * Make a video from a text, wait for it, and save it when `output` is given.
   * 
   * @param prompt - What the video shows, sound included
   * @param options - `wait: false` returns at once; ask `status()` later
   * @returns The video. One that failed has the status 'failed' and an `error`; with `output` that throws
   */
  async start(prompt: string, options: GenerateVideoOptions & { wait?: boolean; output?: string } = {}): Promise<GeneratedVideo> {
    const { wait = true, output, ...request } = options;
    if (output && !wait) throw new Error('VideoAgent: `output` needs the finished video. Leave out `wait: false`, or call download() later.');
    this.log(`Making a video: ${prompt}`);
    const generator = await this.generator();
    const video = await generator.generate(prompt, request);
    if (!wait) return video;
    this.log(`Waiting for the video ${video.id}`);
    const finished = await generator.finished(video);
    if (output) await this.save(await generator.content(finished), output);
    return finished;
  }

  /** Ask for a video and return at once, usually before it is ready. */
  async generate(prompt: string, options?: GenerateVideoOptions): Promise<GeneratedVideo> {
    return (await this.generator()).generate(prompt, options);
  }

  /** Change a video made before: it stays as it is, and a new one is made. */
  async remix(video: string | GeneratedVideo, prompt: string, options?: GenerateVideoOptions): Promise<GeneratedVideo> {
    return (await this.generator()).generate(prompt, options, typeof video === 'string' ? video : video.id);
  }

  /** How far a video is. */
  async status(videoId: string): Promise<GeneratedVideo> {
    return (await this.generator()).status(videoId);
  }

  /** Wait until a video is ready or has failed (see `pollInterval` and `maxWaitTime`). */
  async waitForCompletion(video: string | GeneratedVideo): Promise<GeneratedVideo> {
    return (await this.generator()).finished(video);
  }

  /** The bytes of a finished video (MP4). */
  async content(video: string | GeneratedVideo): Promise<Uint8Array> {
    return (await this.generator()).content(video);
  }

  /** Save a finished video, and return the path. */
  async download(video: string | GeneratedVideo, output: string): Promise<string> {
    return this.save(await this.content(video), output);
  }

  private async save(bytes: Uint8Array, output: string): Promise<string> {
    await saveFile(output, bytes);
    this.log(`Video saved to ${output}`);
    return output;
  }

  // --------------------------------------------------------------------------
  // Analysing videos
  // --------------------------------------------------------------------------

  /** Send frames of the video with the prompt. A new Agent for each question, so that none is sent with the next. */
  private async watch(
    prompt: string,
    videoUrl: string
  ): Promise<{ text: string; frames: VideoFrame[]; duration?: number; transcript?: string }> {
    const { extractVideoFrames } = await import('./features/video-frames');
    const { frames, duration, sound } = await extractVideoFrames(videoUrl, this.videoConfig);
    const transcript = sound && await this.transcribe(sound);
    const times = frames.map(frame => `${frame.timestamp}s`).join(', ');
    const heard = transcript ? `What is said in it:\n${transcript}` : 'The sound is not included.';
    const agent = new Agent({
      name: this.name,
      instructions: this.buildSystemPrompt(),
      llm: mediaModel(this.llm, this.connection),
      rules: false,
      verbose: this.verbose,
    });
    const text = await agent.chat(
      `${prompt}\n\nThe attached pictures are frames of the video, in order, taken at: ${times}. ${heard}`,
      undefined,
      undefined,
      { attachments: frames.map(frame => frame.url) }
    );
    return { text, frames, duration, transcript };
  }

  private async transcribe(sound: Uint8Array): Promise<string> {
    const { AudioAgent } = await import('./audio');
    const listener = new AudioAgent(/^(anthropic|google|gemini)\/|^(claude|gemini)-/.test(this.llm) ? {} : this.connection);
    return listener.listen(Buffer.from(sound));
  }

  /**
   * Analyze a video and return a detailed description.
   * 
   * @param videoUrl - URL or file path of the video
   */
  async analyze(videoUrl: string): Promise<VideoResult> {
    this.log(`Analyzing video: ${videoUrl}`);

    const { text, frames, duration, transcript } = await this.watch('Analyze this video in detail.', videoUrl);

    return {
      description: text,
      duration,
      ...(transcript ? { transcript } : {}),
      metadata: { videoUrl, model: this.llm, frameTimestamps: frames.map(frame => frame.timestamp) },
    };
  }

  /**
   * Ask a question about a video.
   */
  async ask(question: string, videoUrl: string): Promise<string> {
    this.log(`Asking about video: ${question}`);

    const response = await this.watch(question, videoUrl);

    return response.text;
  }

  /**
   * Describe the contents of a video.
   */
  async describe(videoUrl: string): Promise<string> {
    const result = await this.analyze(videoUrl);
    return result.description;
  }

  /**
   * Summarize a video.
   */
  async summarize(videoUrl: string): Promise<string> {
    const response = await this.watch('Provide a concise summary of this video.', videoUrl);
    return response.text;
  }

  /**
   * Extract key moments from a video.
   */
  async extractKeyMoments(videoUrl: string): Promise<string[]> {
    const response = await this.watch(
      'List the key moments or events in this video. Return as a numbered list.',
      videoUrl
    );
    return response.text.split('\n').filter(Boolean);
  }
}

// ============================================================================
// Factory Function
// ============================================================================

/**
 * Create a VideoAgent instance.
 */
export function createVideoAgent(config?: VideoAgentConfig): VideoAgent {
  return new VideoAgent(config);
}
