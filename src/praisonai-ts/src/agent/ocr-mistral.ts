/**
 * The OCR backend that OCRAgent uses when you pass no `extractor`: Mistral's
 * `POST /v1/ocr` (https://docs.mistral.ai/api/endpoint/ocr). Loaded on first use.
 */
import type { OCRExtractor, OCRExtractRequest, OCRPage } from './ocr';
import { nodeBuiltin } from '../utils/node-builtin';
import { requestJson } from '../utils/request-json';

const DEFAULT_BASE_URL = 'https://api.mistral.ai/v1';

/** Files that Mistral reads, by extension. */
const MEDIA_TYPES: Record<string, string> = {
  pdf: 'application/pdf',
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  pptx: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp', avif: 'image/avif',
};

export const mistralOCR: OCRExtractor = async ({ source, document, model, options, baseUrl, apiKey }) => {
  const [vendor, ...rest] = model.split('/');
  if (rest.length > 0 && vendor.toLowerCase() !== 'mistral') {
    throw new Error(`OCRAgent reads documents with Mistral. For '${model}', pass your own \`extractor\`.`);
  }
  const endpoint = (baseUrl || options.apiBase || DEFAULT_BASE_URL).replace(/\/+$/, '');
  const answer = await requestJson(`${endpoint}/ocr`, {
    service: 'Mistral OCR',
    headers: { authorization: `Bearer ${apiKey}` },
    timeoutMs: options.timeout * 1000,
    body: {
      model: rest.join('/') || vendor,
      document: await toDocument(source, document),
      ...(options.pages.length > 0 ? { pages: options.pages } : {}),
      ...(options.imageLimit > 0 ? { image_limit: options.imageLimit } : {}),
      ...(options.includeImageBase64 ? { include_image_base64: true } : {}),
    },
  });
  if (!Array.isArray(answer.pages)) throw new Error('Mistral OCR answered without pages.');

  const pages: OCRPage[] = answer.pages.map((page: any) => {
    const images = (page.images ?? []).map((image: any) => image.image_base64).filter(Boolean);
    return { index: page.index, markdown: page.markdown ?? '', ...(images.length > 0 ? { images } : {}) };
  });
  return {
    text: pages.map((page) => page.markdown).filter(Boolean).join('\n\n'),
    pages,
    metadata: { model: answer.model, usage: answer.usage_info },
  };
};

/** Mistral fetches a web address itself. A local file is sent along with the request. */
async function toDocument(source: string, document: OCRExtractRequest['document']): Promise<unknown> {
  if (/^(?:https?|data):/i.test(source)) {
    return /^data:image\//i.test(source) ? { type: 'image_url', image_url: source } : document;
  }
  const { readFile } = await import('fs/promises');
  const { fileURLToPath } = await nodeBuiltin('url');
  const path = /^file:/i.test(source) ? fileURLToPath(source) : source;
  const extension = /\.([^./\\]+)$/.exec(path)?.[1].toLowerCase() ?? '';
  const type = MEDIA_TYPES[extension];
  if (!type) throw new Error(`OCRAgent cannot tell what kind of file '${source}' is. Known: ${Object.keys(MEDIA_TYPES).join(', ')}.`);
  const url = `data:${type};base64,${(await readFile(path)).toString('base64')}`;
  return type.startsWith('image/') ? { type: 'image_url', image_url: url } : { type: 'document_url', document_url: url };
}
