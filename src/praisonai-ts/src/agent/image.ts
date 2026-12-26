/**
 * ImageAgent - Agent for image generation and analysis
 */

import { type LLMProvider, type Message } from '../llm/providers';
import { parseModelString, resolveBackend } from '../llm/backend-resolver';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import { checkModelRequest } from '../model-harness/guard';
import { readImageBytes, saveFile, toImageUrl, type MediaConnection } from './features/media-input';
import { withRetries } from '../llm/retry';
import { connectionOf, getEnv } from '../llm/openaiClientOptions';
import { setHidden } from '../utils/hidden';
import { optionalImport } from '../utils/optional-import';

export interface ImageGenerationConfig {
  prompt: string;
  size?: 'auto' | '256x256' | '512x512' | '1024x1024' | '1536x1024' | '1024x1536' | '1792x1024' | '1024x1792';
  quality?: 'standard' | 'hd' | 'auto' | 'low' | 'medium' | 'high';
  style?: 'vivid' | 'natural';
  response_format?: 'url' | 'b64_json';
  n?: number;
  /** Also save the image to this file. With `n` above 1 the next ones get `-2`, `-3`, ... before the extension */
  output?: string;
}

export interface ImageEditConfig extends Pick<ImageGenerationConfig, 'prompt' | 'size' | 'quality' | 'n' | 'output'> {
  /** URL, data URI or file path; or several, for models that combine images */
  image: string | string[];
  /** PNG of the same size: its transparent areas are the ones to change */
  mask?: string;
}

export interface ImageVariationConfig extends Pick<ImageGenerationConfig, 'size' | 'n' | 'output'> {
  /** URL, data URI or file path */
  image: string;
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

export interface ImageAgentConfig extends MediaConnection {
  name?: string;
  /** Model that looks at images */
  llm?: string;
  /** Model that makes images, such as gpt-image-2.5-flare or google/gemini-nano-banana-3 */
  imageModel?: string;
  verbose?: boolean;
}

/** An image as an uploaded file. */
async function toUpload(image: string, name: string) {
  const { bytes, mediaType } = await readImageBytes(image);
  const { toFile } = await loadOpenAI();
  return toFile(bytes, `${name}.${mediaType.split('/')[1]}`, { type: mediaType });
}

const loadOpenAI = () => optionalImport('openai', () => import('openai'), { neededBy: 'Image generation' });

function aspectRatioOf(size: string): `${number}:${number}` {
  const [width, height] = size.split('x').map(Number);
  if (width === height) return '1:1';
  const wide = Math.max(width, height) / Math.min(width, height) > 1.6 ? [16, 9] : [3, 2];
  const [w, h] = width > height ? wide : wide.reverse();
  return `${w}:${h}` as `${number}:${number}`;
}

/**
 * ImageAgent - Agent for image generation, editing and analysis
 */
export class ImageAgent {
  readonly name: string;
  private provider: LLMProvider | null = null;
  private providerPromise: Promise<LLMProvider> | null = null;
  private visionProvider: Promise<LLMProvider> | null = null;
  private llmModel: string;
  private imageModel: string;
  private verbose: boolean;
  private readonly connection!: MediaConnection;

  constructor(config: ImageAgentConfig = {}) {
    this.name = config.name || `ImageAgent_${Math.random().toString(36).substr(2, 9)}`;
    this.llmModel = config.llm || `openai/${FALLBACK_DEFAULT_MODEL}`;
    this.imageModel = config.imageModel || 'gpt-image-2.5-flare';
    this.verbose = config.verbose ?? false;
    setHidden(this, { connection: connectionOf(config) });
    // They keep the key as well.
    setHidden(this, { provider: null, providerPromise: null, visionProvider: null });
  }

  /** The connection in the words of a provider. */
  private get providerConfig() {
    return { apiKey: this.connection.apiKey, baseUrl: this.connection.baseURL };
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
          config: this.providerConfig,
        });
        this.provider = result.provider;
        return result.provider;
      })();
    }

    return this.providerPromise;
  }

  /** Ask the model about pictures, sending the pictures themselves. */
  private async look(
    prompt: string,
    images: string[],
    detail: ImageAnalysisConfig['detail'] = 'auto'
  ): Promise<string> {
    const urls = await Promise.all(images.map(toImageUrl));
    const messages: Message[] = [
      {
        role: 'user',
        content: [
          { type: 'text', text: prompt },
          ...urls.map(url => ({ type: 'image_url', image_url: { url, detail } })),
        ] as any,
      },
    ];

    // The parts above are OpenAI's own format, which the native OpenAI provider
    // sends as they are.
    this.visionProvider ??= parseModelString(this.llmModel, this.providerConfig.baseUrl).providerId === 'openai'
      ? resolveBackend(this.llmModel, { backend: 'native', config: this.providerConfig }).then(result => result.provider)
      : this.getProvider();
    const provider = await this.visionProvider;
    return (await provider.generateText({ messages })).text;
  }

  /**
   * Analyze an image (URL, data URI or file path)
   */
  async analyze(config: ImageAnalysisConfig): Promise<string> {
    const prompt = config.prompt || 'Describe this image in detail.';

    const text = await this.look(prompt, [config.imageUrl], config.detail);

    if (this.verbose) {
      console.log(`[ImageAgent] Analysis: ${text.substring(0, 100)}...`);
    }

    return text;
  }

  /**
   * Generate an image with an OpenAI image model, one on a compatible server, or
   * one of Google's (`google/gemini-nano-banana-3`: needs `ai` and `@ai-sdk/google`)
   */
  async generate(config: ImageGenerationConfig): Promise<string[]> {
    checkModelRequest(this.imageModel);
    if (this.verbose) {
      console.log(`[ImageAgent] Generating image: ${config.prompt}`);
    }
    if (/^(google|gemini)\//.test(this.imageModel)) return this.generateWithGoogle(config);

    const params: Record<string, unknown> = {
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

    return this.request(images => images.generate(params as any), config.output);
  }

  /**
   * Change an image, or make a new one out of several
   *
   * @example
   * ```typescript
   * await agent.edit({ image: 'photo.png', prompt: 'Add a sunset', output: 'sunset.png' });
   * ```
   */
  async edit(config: ImageEditConfig): Promise<string[]> {
    checkModelRequest(this.imageModel);
    const images = Array.isArray(config.image) ? config.image : [config.image];
    const files = await Promise.all(images.map((image, i) => toUpload(image, `image-${i + 1}`)));
    const quality = isGptImageModel(this.imageModel) ? mapGptImageQuality(config.quality) : config.quality;
    const params = {
      model: this.imageModel,
      image: files.length === 1 ? files[0] : files,
      prompt: config.prompt,
      n: config.n || 1,
      ...(config.mask ? { mask: await toUpload(config.mask, 'mask') } : {}),
      ...(config.size ? { size: config.size } : {}),
      ...(quality ? { quality } : {}),
    };
    return this.request(client => client.edit(params as any), config.output);
  }

  /**
   * Make variations of an image. OpenAI's own variations need dall-e-2, which
   * it switched off in May 2026, so other models are asked for them as an edit.
   */
  async variation(config: ImageVariationConfig): Promise<string[]> {
    if (stripModelPrefix(this.imageModel) !== 'dall-e-2') {
      return this.edit({ ...config, prompt: 'Create a variation of this image: the same subject and style, with a different composition.' });
    }
    checkModelRequest(this.imageModel);
    const params = {
      model: this.imageModel,
      image: await toUpload(config.image, 'image'),
      n: config.n || 1,
      ...(config.size ? { size: config.size } : {}),
    };
    return this.request(images => images.createVariation(params as any), config.output);
  }

  /** Send one request to the image API and read the images of its answer. */
  private async request(send: (images: any) => Promise<unknown>, output?: string): Promise<string[]> {
    const OpenAI = (await loadOpenAI()).default;
    const { buildOpenAIClientOptions, resolveOpenAIApiKey } = await import('../llm/openaiClientOptions');
    const { apiKey, baseURL } = this.connection;
    const client = new OpenAI(buildOpenAIClientOptions({ apiKey: resolveOpenAIApiKey(apiKey, baseURL), baseURL, maxRetries: 0 }));

    // openai 6 has a streamed form too, which is not asked for here.
    const response = await withRetries(() => send(client.images)) as { data?: Array<{ url?: string; b64_json?: string }>; output_format?: string };
    return this.finish(
      (response.data ?? [])
        .map((img) => img.url || (img.b64_json ? `data:image/${response.output_format || 'png'};base64,${img.b64_json}` : ''))
        .filter(Boolean),
      output
    );
  }

  private async generateWithGoogle({ prompt, n, size, output }: ImageGenerationConfig): Promise<string[]> {
    const keys = ['GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY'];
    const advice = `Set ${keys.slice(0, 2).join(', ')} or ${keys[2]}`;
    if (this.connection.apiKey || this.connection.baseURL) {
      throw new Error(`ImageAgent: \`apiKey\` and \`baseURL\` are not used for Google images. ${advice} instead.`);
    }
    // `@ai-sdk/google` would name only the last one.
    if (!keys.some(getEnv)) throw new Error(`ImageAgent: a Google API key is missing. ${advice}.`);
    const { generateImage } = await import('../ai/generate-image');
    const { images } = await generateImage({
      model: this.imageModel.replace(/^gemini\//, 'google/'),
      prompt,
      n,
      // Google takes shapes in place of sizes.
      aspectRatio: size && size !== 'auto' ? aspectRatioOf(size) : undefined,
    });
    return this.finish(images.map(image => `data:${(image as any).mediaType ?? image.mimeType ?? 'image/png'};base64,${image.base64}`), output);
  }

  private async finish(images: string[], output?: string): Promise<string[]> {
    if (this.verbose) {
      console.log(`[ImageAgent] Generated ${images.length} image(s)`);
    }
    if (output) {
      await Promise.all(images.map(async (image, i) => {
        const file = i === 0 ? output : output.replace(/(\.[^./\\]*)?$/, `-${i + 1}$1`);
        await saveFile(file, (await readImageBytes(image)).bytes);
      }));
    }
    return images;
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

    return this.look(comparePrompt, [imageUrl1, imageUrl2]);
  }
}

/**
 * Create an ImageAgent
 */
export function createImageAgent(config?: ImageAgentConfig): ImageAgent {
  return new ImageAgent(config);
}
