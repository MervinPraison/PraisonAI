/**
 * ImageAgent - Agent for image generation and analysis
 */

import { type LLMProvider, type Message } from '../llm/providers';
import { resolveBackend } from '../llm/backend-resolver';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';

export interface ImageGenerationConfig {
  prompt: string;
  size?: 'auto' | '256x256' | '512x512' | '1024x1024' | '1536x1024' | '1024x1536' | '1792x1024' | '1024x1792';
  quality?: 'standard' | 'hd' | 'auto' | 'low' | 'medium' | 'high';
  style?: 'vivid' | 'natural';
  response_format?: 'url' | 'b64_json';
  n?: number;
}

const stripModelPrefix = (modelId: string): string => modelId.split('/').pop() ?? modelId;

function isGptImageModel(modelId: string): boolean {
  return stripModelPrefix(modelId).toLowerCase().startsWith('gpt-image');
}

function mapGptImageQuality(
  quality?: ImageGenerationConfig['quality']
): 'auto' | 'low' | 'medium' | 'high' | undefined {
  if (!quality || quality === 'standard') {
    return undefined;
  }
  if (quality === 'hd') {
    return 'high';
  }
  return quality;
}

export interface ImageAnalysisConfig {
  imageUrl: string;
  prompt?: string;
  detail?: 'low' | 'high' | 'auto';
}

export interface ImageAgentConfig {
  name?: string;
  llm?: string;
  imageModel?: string;
  verbose?: boolean;
}

/**
 * ImageAgent - Agent for image generation and analysis
 */
export class ImageAgent {
  readonly name: string;
  private provider: LLMProvider | null = null;
  private providerPromise: Promise<LLMProvider> | null = null;
  private llmModel: string;
  private imageModel: string;
  private verbose: boolean;

  constructor(config: ImageAgentConfig = {}) {
    this.name = config.name || `ImageAgent_${Math.random().toString(36).substr(2, 9)}`;
    this.llmModel = config.llm || `openai/${FALLBACK_DEFAULT_MODEL}`;
    this.imageModel = config.imageModel || 'gpt-image-2.5-flare';
    this.verbose = config.verbose ?? false;
  }

  /**
   * Get the LLM provider (lazy initialization with AI SDK backend)
   */
  private async getProvider(): Promise<LLMProvider> {
    if (this.provider) {
      return this.provider;
    }

    if (!this.providerPromise) {
      this.providerPromise = (async () => {
        const result = await resolveBackend(this.llmModel, {
          attribution: { agentId: this.name },
        });
        this.provider = result.provider;
        return result.provider;
      })();
    }

    return this.providerPromise;
  }

  /**
   * Analyze an image
   */
  async analyze(config: ImageAnalysisConfig): Promise<string> {
    const prompt = config.prompt || 'Describe this image in detail.';

    const messages: Message[] = [
      {
        role: 'user',
        content: [
          { type: 'text', text: prompt },
          {
            type: 'image_url',
            image_url: {
              url: config.imageUrl,
              detail: config.detail || 'auto'
            }
          }
        ] as any
      }
    ];

    const provider = await this.getProvider();
    const result = await provider.generateText({ messages });

    if (this.verbose) {
      console.log(`[ImageAgent] Analysis: ${result.text.substring(0, 100)}...`);
    }

    return result.text;
  }

  /**
   * Generate an image (supports OpenAI GPT-image and DALL-E models)
   */
  async generate(config: ImageGenerationConfig): Promise<string[]> {
    if (this.verbose) {
      console.log(`[ImageAgent] Generating image: ${config.prompt}`);
    }

    // Try to use OpenAI SDK directly for image generation
    try {
      const OpenAI = (await import('openai')).default;
      const { buildOpenAIClientOptions } = await import('../llm/openaiClientOptions');
      const client = new OpenAI(buildOpenAIClientOptions());

      const params: Parameters<typeof client.images.generate>[0] = {
        model: this.imageModel,
        prompt: config.prompt,
        n: config.n || 1,
        size: config.size || '1024x1024',
      };

      if (isGptImageModel(this.imageModel)) {
        // gpt-image-* rejects DALL-E 3's `style` and `response_format` (returns `b64_json` natively)
        // and accepts `auto | low | medium | high` for `quality`.
        const quality = mapGptImageQuality(config.quality);
        if (quality) {
          params.quality = quality;
        }
      } else {
        params.quality = config.quality || 'standard';
        params.style = config.style || 'vivid';
        if (config.response_format) {
          params.response_format = config.response_format;
        }
      }

      const response = await client.images.generate(params);

      const images = (response.data ?? [])
        .map((img) => img.url || (img.b64_json ? `data:image/png;base64,${img.b64_json}` : ''))
        .filter((item): item is string => Boolean(item));

      if (this.verbose) {
        console.log(`[ImageAgent] Generated ${images.length} image(s)`);
      }

      return images;
    } catch (error: any) {
      if (error.code === 'MODULE_NOT_FOUND' || error.message?.includes('Cannot find module')) {
        throw new Error('Image generation requires the OpenAI SDK. Run: npm install openai');
      }
      throw error;
    }
  }

  /**
   * Chat with image context
   */
  async chat(prompt: string, imageUrl?: string): Promise<string> {
    if (imageUrl) {
      return this.analyze({ imageUrl, prompt });
    }

    const provider = await this.getProvider();
    const result = await provider.generateText({
      messages: [{ role: 'user', content: prompt }]
    });

    return result.text;
  }

  /**
   * Compare two images
   */
  async compare(imageUrl1: string, imageUrl2: string, prompt?: string): Promise<string> {
    const comparePrompt = prompt || 'Compare these two images and describe the differences and similarities.';

    const messages: Message[] = [
      {
        role: 'user',
        content: [
          { type: 'text', text: comparePrompt },
          { type: 'image_url', image_url: { url: imageUrl1 } },
          { type: 'image_url', image_url: { url: imageUrl2 } }
        ] as any
      }
    ];

    const provider = await this.getProvider();
    const result = await provider.generateText({ messages });
    return result.text;
  }
}

/**
 * Create an ImageAgent
 */
export function createImageAgent(config?: ImageAgentConfig): ImageAgent {
  return new ImageAgent(config);
}
