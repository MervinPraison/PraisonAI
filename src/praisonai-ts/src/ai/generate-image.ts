/**
 * Generate Image - AI SDK Wrapper
 * 
 * Provides generateImage function for image generation.
 */

import { loadGoogleProvider, loadOpenAIProvider, requireAISDK } from './load-ai-sdk';
import { checkModelRequest } from '../model-harness/guard';

export interface GenerateImageOptions {
  /** Model to use (e.g., 'gpt-image-2.5-flare', 'google/gemini-nano-banana-3', or 'fal/fal-ai/flux/dev' with `@ai-sdk/fal`) */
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
  /** Generated images */
  images: GeneratedImage[];
  /** Warnings */
  warnings?: any[];
}

/**
 * Resolve model string to AI SDK image model instance
 */
async function resolveImageModel(modelString: string) {
  checkModelRequest(modelString);
  let provider = 'openai';
  let modelId = modelString;
  
  if (modelString.includes('/')) {
    const parts = modelString.split('/');
    provider = parts[0].toLowerCase();
    modelId = parts.slice(1).join('/');
  } else {
    if (/^(imagen|gemini)/.test(modelString)) provider = 'google';
    else if (modelString.startsWith('dall-e')) provider = 'openai';
  }

  try {
    switch (provider) {
      case 'openai':
        return (await loadOpenAIProvider()).image(modelId);
      case 'gemini':
      case 'google':
        return (await loadGoogleProvider()).image(modelId);
      default: {
        const { createAISDKProvider } = await import('../llm/providers/ai-sdk/provider-map');
        const vendor = await createAISDKProvider(provider) as { image?: Function; imageModel?: Function };
        if (vendor.image) return vendor.image(modelId);
        if (vendor.imageModel) return vendor.imageModel(modelId);
        throw new Error('it offers no image models');
      }
    }
  } catch (error: any) {
    throw new Error(`Failed to load image provider '${provider}': ${error.message}`);
  }
}

/**
 * Generate images using an image model.
 * 
 * @example Generate with OpenAI
 * ```typescript
 * const result = await generateImage({
 *   model: 'gpt-image-2.5-flare',
 *   prompt: 'A futuristic city at sunset',
 *   size: '1024x1024'
 * });
 * 
 * // Save the image
 * fs.writeFileSync('image.png', result.images[0].uint8Array);
 * ```
 * 
 * @example Generate with Google (needs `@ai-sdk/google`)
 * ```typescript
 * const result = await generateImage({
 *   model: 'google/gemini-nano-banana-3',
 *   prompt: 'A beautiful landscape',
 *   aspectRatio: '16:9'
 * });
 * ```
 */
export async function generateImage(options: GenerateImageOptions): Promise<GenerateImageResult> {
  const sdk = await requireAISDK('aiGenerateImage');

  const model = await resolveImageModel(options.model);

  // ai 4 and 5 have it under its first name only.
  const generate = sdk.generateImage ?? sdk.experimental_generateImage;
  if (!generate) throw new Error("The installed 'ai' package cannot generate images. Update it: npm install ai@latest");

  const result = await generate({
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
