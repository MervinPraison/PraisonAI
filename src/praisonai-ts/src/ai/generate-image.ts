/**
 * Generate Image - AI SDK Wrapper
 * 
 * Provides generateImage function for image generation.
 */

import { requireAISDK } from './load-ai-sdk';

export interface GenerateImageOptions {
  /** Model to use (e.g., 'dall-e-3', 'google/imagen-3') */
  model: string;
  /** Text prompt for image generation */
  prompt: string;
  /** Number of images to generate */
  n?: number;
  /** Image size (e.g., '1024x1024') */
  size?: `${number}x${number}`;
  /** Aspect ratio (e.g., '16:9') */
  aspectRatio?: `${number}:${number}`;
  /** Seed for reproducibility */
  seed?: number;
  /** Reuse this UUID only for the same interrupted Pixel Router request. */
  pixelRouterRequestId?: string;
  /** Maximum retries */
  maxRetries?: number;
  /** Abort signal */
  abortSignal?: AbortSignal;
  /** Additional headers */
  headers?: Record<string, string>;
  /** Provider-specific options */
  providerOptions?: Record<string, unknown>;
}

export interface GeneratedImage {
  /** Base64-encoded image data */
  base64: string;
  /** Image as Uint8Array */
  uint8Array: Uint8Array;
  /** MIME type */
  mimeType?: string;
}

export interface GenerateImageResult {
  /** Receipt for recovering a completed Pixel Router job if local saving fails. */
  pixelRouterJobId?: string;
  pixelRouterRequestId?: string;
  /** Replay instructions include the actual submitted model and cost ceiling. */
  pixelRouterRecovery?: string;
  /** Generated images */
  images: GeneratedImage[];
  /** Warnings */
  warnings?: any[];
}

/**
 * Resolve model string to AI SDK image model instance
 */
async function resolveImageModel(modelString: string) {
  let provider = 'openai';
  let modelId = modelString;
  
  if (modelString.includes('/')) {
    const parts = modelString.split('/');
    provider = parts[0].toLowerCase();
    modelId = parts.slice(1).join('/');
  } else {
    if (modelString.startsWith('imagen')) provider = 'google';
    else if (modelString.startsWith('dall-e')) provider = 'openai';
  }

  let providerModule: any;
  try {
    switch (provider) {
      case 'openai':
        providerModule = await import('@ai-sdk/openai');
        return providerModule.openai.image(modelId);
      case 'google':
        providerModule = await import('@ai-sdk/google');
        return providerModule.google.image(modelId);
      default:
        providerModule = await import('@ai-sdk/openai');
        return providerModule.openai.image(modelId);
    }
  } catch (error: any) {
    throw new Error(`Failed to load image provider '${provider}': ${error.message}`);
  }
}

/**
 * Generate images using an image model.
 * 
 * @example Generate with DALL-E
 * ```typescript
 * const result = await generateImage({
 *   model: 'dall-e-3',
 *   prompt: 'A futuristic city at sunset',
 *   size: '1024x1024'
 * });
 * 
 * // Save the image
 * fs.writeFileSync('image.png', result.images[0].uint8Array);
 * ```
 * 
 * @example Generate with Google Imagen
 * ```typescript
 * const result = await generateImage({
 *   model: 'google/imagen-3',
 *   prompt: 'A beautiful landscape',
 *   aspectRatio: '16:9'
 * });
 * ```
 */
export async function generateImage(options: GenerateImageOptions): Promise<GenerateImageResult> {
  // Use the native queued API without loading a second provider or retrying a paid submission.
  if (options.model.startsWith('pixelrouter/')) {
    if ((options.n ?? 1) !== 1 || options.size || options.seed !== undefined || options.headers || options.providerOptions || options.maxRetries) {
      throw new Error('Pixel Router accepts one text prompt and aspectRatio. Leave retries disabled.');
    }
    const { pixelRouter, downloadMedia } = await import('./pixelrouter');
    const model = options.model.slice('pixelrouter/'.length);
    if (!model) throw new Error('Use pixelrouter/auto or pixelrouter/vendor/model');
    const result = await pixelRouter(undefined, options.abortSignal).generate({
      type: 'image', model, prompt: options.prompt, aspect_ratio: options.aspectRatio ?? '1:1',
    }, options.pixelRouterRequestId);
    const { buffer, mimeType } = await downloadMedia(result.url, 'image', options.abortSignal).catch(() => {
      throw new Error(`Download failed. ${result.recovery}`);
    });
    return {
      pixelRouterJobId: result.id,
      pixelRouterRequestId: result.requestId,
      pixelRouterRecovery: result.recovery,
      images: [{ uint8Array: buffer, base64: buffer.toString('base64'), mimeType }], warnings: [],
    };
  }

  const sdk = await requireAISDK('aiGenerateImage');

  const model = await resolveImageModel(options.model);

  const result = await sdk.generateImage({
    model,
    prompt: options.prompt,
    n: options.n,
    size: options.size,
    aspectRatio: options.aspectRatio,
    seed: options.seed,
    maxRetries: options.maxRetries,
    abortSignal: options.abortSignal,
    headers: options.headers,
    providerOptions: options.providerOptions,
  });

  return {
    images: result.images || [],
    warnings: result.warnings,
  };
}
