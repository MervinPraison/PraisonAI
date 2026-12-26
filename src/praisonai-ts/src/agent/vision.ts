/**
 * VisionAgent - Image analysis and understanding agent
 * 
 * Python parity with praisonaiagents/agent/vision_agent.py
 * Analyzes images using vision-capable LLMs.
 */

import { Agent } from './simple';
import { mediaModel, toImagePart, type MediaConnection, type ImageDetail } from './features/media-input';
import { notYetHonoured } from '../utils/parity-notice';
import { connectionOf } from '../llm/openaiClientOptions';
import { setHidden } from '../utils/hidden';
import { timerDelay } from '../utils/timers';

// ============================================================================
// Configuration Types
// ============================================================================

/**
 * Configuration for Vision settings.
 */
export interface VisionConfig {
  /** Has no effect: pictures are sent in the size they have */
  maxImageSize?: number;
  /** Same as `detail`, which wins */
  quality?: ImageDetail;
  /** How closely the model looks at each picture (default: the model decides) */
  detail?: ImageDetail;
  /** Longest answer, in tokens */
  maxTokens?: number;
  /** Time limit of a request, in seconds */
  timeout?: number;
}

/** Options for one question about a picture. */
export interface VisionCallOptions {
  /** Detail level for this call */
  detail?: ImageDetail;
  /** Model for this call */
  model?: string;
}

/**
 * Result of vision analysis.
 */
export interface VisionResult {
  /** Analysis description */
  description: string;
  /** Detected objects */
  objects?: string[];
  /** Detected text (if any) */
  text?: string;
  /** Confidence score */
  confidence?: number;
  /** Additional metadata */
  metadata?: Record<string, any>;
}

/**
 * Configuration for creating a VisionAgent.
 */
export interface VisionAgentConfig extends MediaConnection {
  /** Agent name */
  name?: string;
  /** LLM model (must support vision). Default: `PRAISONAI_VISION_MODEL`, `OPENAI_MODEL_NAME` or gpt-6-luna */
  llm?: string;
  /** Same as `llm` */
  model?: string;
  /** Vision configuration */
  vision?: boolean | VisionConfig;
  /** System instructions */
  instructions?: string;
  /** Enable verbose output */
  verbose?: boolean;
}

// ============================================================================
// VisionAgent Class
// ============================================================================

/**
 * Agent for image analysis and understanding.
 * 
 * Uses vision-capable LLMs to analyze images and answer questions about them.
 * 
 * @example
 * ```typescript
 * import { VisionAgent } from 'praisonai';
 * 
 * const agent = new VisionAgent({ llm: 'gpt-6-luna' });
 * 
 * // Analyze an image
 * const result = await agent.analyze('https://example.com/image.jpg');
 * console.log(result.description);
 * 
 * // Ask a question about an image
 * const answer = await agent.ask('What objects are in this image?', 'https://example.com/image.jpg');
 * 
 * // Compare images
 * const changes = await agent.compare(['before.jpg', 'after.jpg'], { prompt: 'What changed?' });
 * ```
 */
export class VisionAgent {
  static readonly DEFAULT_MODEL = 'gpt-6-luna';

  readonly name: string;
  private readonly llm: string;
  private readonly instructions?: string;
  private readonly verbose: boolean;
  private readonly visionConfig: VisionConfig;
  private readonly connection!: MediaConnection;

  constructor(config: VisionAgentConfig = {}) {
    this.name = config.name || 'VisionAgent';
    this.llm = config.model || config.llm || process.env.PRAISONAI_VISION_MODEL || process.env.OPENAI_MODEL_NAME || VisionAgent.DEFAULT_MODEL;
    this.instructions = config.instructions;
    this.verbose = config.verbose ?? true;
    this.visionConfig = typeof config.vision === 'object' ? { ...config.vision } : {};
    if (this.visionConfig.maxImageSize !== undefined) {
      notYetHonoured('VisionAgent', 'vision.maxImageSize', 'Pictures are sent in the size they have.');
    }
    setHidden(this, { connection: connectionOf(config) });
  }

  private buildSystemPrompt(): string {
    let prompt = `You are an expert image analyst with vision capabilities.
You can analyze images, describe their contents, identify objects, read text, and answer questions about visual content.
Provide detailed and accurate descriptions.`;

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

  /**
   * Send the pictures themselves with the prompt, not just their addresses.
   * Each question gets a new Agent: one kept for all of them would send every
   * earlier question again (Python keeps nothing either).
   */
  private async look(prompt: string, images: string[], options: VisionCallOptions = {}): Promise<string> {
    const { quality, detail = quality, maxTokens, timeout } = this.visionConfig;
    const agent = new Agent({
      name: this.name,
      instructions: this.buildSystemPrompt(),
      llm: mediaModel(options.model || this.llm, this.connection, { maxTokens }),
      rules: false,
      verbose: this.verbose,
    });
    const pictures = await Promise.all(images.map(image => toImagePart(image, options.detail ?? detail)));
    const signal = timeout ? AbortSignal.timeout(timerDelay(timeout * 1000)) : undefined;
    return agent.chat([{ type: 'text', text: prompt }, ...pictures], undefined, signal);
  }

  /**
   * Analyze an image and return a detailed description.
   * 
   * @param imageUrl - URL, data URI or file path of the image to analyze
   * @param options - `prompt` replaces the general question; `detail` and `model` are for this call
   * @returns VisionResult with description and detected elements
   */
  async analyze(imageUrl: string, options: VisionCallOptions & { prompt?: string } = {}): Promise<VisionResult> {
    this.log(`Analyzing image: ${shown(imageUrl)}`);

    const response = await this.look(options.prompt || 'Analyze this image in detail.', [imageUrl], options);

    return {
      description: response,
      metadata: { imageUrl, model: options.model || this.llm },
    };
  }

  /**
   * Ask a question about an image.
   * 
   * @param question - Question to ask about the image
   * @param imageUrl - URL, data URI or file path of the image
   * @returns Answer to the question
   */
  async ask(question: string, imageUrl: string, options?: VisionCallOptions): Promise<string> {
    this.log(`Asking about image: ${question}`);

    return this.look(question, [imageUrl], options);
  }

  /**
   * Describe the contents of an image.
   * 
   * @param imageUrl - URL, data URI or file path of the image
   * @returns Description of the image
   */
  async describe(imageUrl: string, options?: VisionCallOptions): Promise<string> {
    const result = await this.analyze(imageUrl, options);
    return result.description;
  }

  /**
   * Compare two or more images.
   * 
   * @param images - URLs, data URIs or file paths, in order
   * @param options - `prompt` replaces the general question
   */
  async compare(images: string[], options: VisionCallOptions & { prompt?: string } = {}): Promise<string> {
    if (images.length < 2) throw new Error('At least 2 images are required for comparison.');
    this.log(`Comparing ${images.length} images`);

    const prompt = options.prompt || `Compare these ${images.length} images. Describe their similarities and differences in detail.`;
    return this.look(prompt, images, options);
  }

  /**
   * Detect objects in an image.
   * 
   * @param imageUrl - URL, data URI or file path of the image
   * @returns List of detected objects
   */
  async detectObjects(imageUrl: string, options?: VisionCallOptions): Promise<string[]> {
    const response = await this.look(
      'List all objects you can identify in this image. Return as a comma-separated list.',
      [imageUrl],
      options
    );

    // Some models answer with one object on each line instead.
    return response.split(/[,\n]/).map(s => s.replace(/^\s*(?:[-*•]|\d+[.)])\s+/, '').trim()).filter(Boolean);
  }

  /**
   * Extract text from an image. Looks at it in high detail unless told otherwise.
   * 
   * @param imageUrl - URL, data URI or file path of the image
   * @returns Extracted text
   */
  async extractText(imageUrl: string, options: VisionCallOptions = {}): Promise<string> {
    const { quality, detail = quality ?? 'high' } = this.visionConfig;
    return this.look('Extract and return all visible text from this image.', [imageUrl], { detail, ...options });
  }
}

/** A data URI is far too long to print. */
const shown = (image: string): string => (image.startsWith('data:') ? `${image.slice(0, 40)}...` : image);

// ============================================================================
// Factory Function
// ============================================================================

/**
 * Create a VisionAgent instance.
 */
export function createVisionAgent(config?: VisionAgentConfig): VisionAgent {
  return new VisionAgent(config);
}
