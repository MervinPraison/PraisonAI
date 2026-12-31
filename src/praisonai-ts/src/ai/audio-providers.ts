/**
 * Speech and transcription of vendors other than OpenAI, through their AI SDK
 * packages (ai 5 to 7). A package is loaded only when its vendor is used.
 */
import { optionalImport } from '../utils/optional-import';
import { googleKeyForAISDK } from './load-ai-sdk';
import { ownOptions } from './speech';
import type { GenerateSpeechOptions, GenerateSpeechResult, TranscribeOptions, TranscribeResult } from './speech';

interface Vendor {
  load: () => Promise<any>;
  /** Makes an instance with its own key or address; the newest name first. */
  create: string[];
  speech?: string;
  transcription?: string;
  /** The address written into the package, when that has no setting for it. */
  fixedAddress?: string;
  /** Its name for the language hint, when that is not `language`. */
  languageHint?: (language: string) => Record<string, unknown>;
  /** What it needs to be told before it returns word times. */
  wordTimes?: Record<string, unknown>;
}

// The names are written out so that a bundler can include an installed package.
const VENDORS: Record<string, Vendor> = {
  elevenlabs: {
    // @ts-ignore - optional dependency
    load: () => import('@ai-sdk/elevenlabs'),
    create: ['createElevenLabs'], fixedAddress: 'https://api.elevenlabs.io', speech: 'eleven_multilingual_v2', transcription: 'scribe_v2',
    languageHint: (languageCode) => ({ languageCode }), wordTimes: { timestampsGranularity: 'word' },
  },
  google: {
    load: () => import('@ai-sdk/google'),
    create: ['createGoogle', 'createGoogleGenerativeAI'], speech: 'gemini-3.8-flash-tts', transcription: 'gemini-3.5-transcribe',
    languageHint: (language) => ({ languageCodes: [language] }),
  },
  deepgram: {
    // @ts-ignore - optional dependency
    load: () => import('@ai-sdk/deepgram'),
    create: ['createDeepgram'], fixedAddress: 'https://api.deepgram.com', speech: 'aura-asteria-en', transcription: 'nova-2',
  },
  groq: {
    // @ts-ignore - optional dependency
    load: () => import('@ai-sdk/groq'),
    create: ['createGroq'], transcription: 'whisper-large-v3',
    wordTimes: { responseFormat: 'verbose_json', timestampGranularities: ['word', 'segment'] },
  },
};

const vendorOf = (provider: string): Vendor | undefined =>
  Object.prototype.hasOwnProperty.call(VENDORS, provider) ? VENDORS[provider] : undefined;

async function vendorModel(provider: string, kind: 'speech' | 'transcription', model: string, options: { apiKey?: string; baseURL?: string }) {
  const vendor = vendorOf(provider)!;
  const what = kind === 'speech' ? 'Speech generation' : 'Transcription';
  if (!vendor[kind]) throw new Error(`${what} is not supported for provider '${provider}'.`);
  const name = `@ai-sdk/${provider}`;
  const wanted = { neededBy: what, install: ['ai', name] };
  const sdk = await optionalImport<any>('ai', () => import('ai'), wanted);
  const module = await optionalImport(name, vendor.load, wanted);
  const { apiKey = provider === 'google' ? googleKeyForAISDK() : undefined, baseURL } = options;
  const instance = apiKey || baseURL
    ? vendor.create.map((each) => module[each]).find(Boolean)?.({
        apiKey,
        ...(baseURL && vendor.fixedAddress ? { fetch: sendTo(baseURL, vendor.fixedAddress) } : { baseURL }),
      })
    : module[provider];
  // ai 7 dropped the prefix
  const run = kind === 'speech' ? sdk.generateSpeech ?? sdk.experimental_generateSpeech : sdk.transcribe ?? sdk.experimental_transcribe;
  if (!run || typeof instance?.[kind] !== 'function') {
    throw new Error(`${what}: the installed '${name}' is too old for this. Update it with: npm install ai@latest ${name}@latest`);
  }
  return { run, model: instance[kind](model || vendor[kind]) };
}

/** A `fetch` that sends what is meant for `from` to `baseURL`: an address the caller set must never be ignored. */
function sendTo(baseURL: string, from: string): typeof fetch {
  const target = baseURL.replace(/\/+$/, '').replace(/\/v1$/, '');
  return (input, init) => {
    const url = String(input);
    if (!url.startsWith(`${from}/`)) throw new Error(`Unexpected address ${url}`);
    return fetch(target + url.slice(from.length), init);
  };
}

const abortAfter = (seconds?: number) => (seconds ? { abortSignal: AbortSignal.timeout(seconds * 1000) } : {});

export async function speakWithVendor(provider: string, modelId: string, options: GenerateSpeechOptions): Promise<GenerateSpeechResult> {
  if (!vendorOf(provider)) throw new Error(`Speech generation not supported for model: ${options.model}`);
  const { run, model } = await vendorModel(provider, 'speech', modelId, options);
  const { speed, format = 'mp3' } = options;
  const result = await run({
    model,
    text: options.text,
    voice: options.voice,
    outputFormat: format,
    // Not every provider supports speed, so 1x is left out.
    ...(speed && speed !== 1 ? { speed } : {}),
    ...(options.providerOptions ? { providerOptions: { [provider]: ownOptions(provider, options.providerOptions) } } : {}),
    ...abortAfter(options.timeout),
  });
  return {
    audio: result.audio.uint8Array,
    // Gemini answers in WAV, whatever was asked for.
    format: result.audio.format === 'wav' ? 'wav' : format,
    providerMetadata: result.providerMetadata,
  };
}

export async function transcribeWithVendor(
  provider: string,
  modelId: string,
  audio: Uint8Array,
  options: Omit<TranscribeOptions, 'audio'>
): Promise<TranscribeResult> {
  const vendor = vendorOf(provider);
  if (!vendor) throw new Error(`Transcription not supported for model: ${options.model}`);
  const { run, model } = await vendorModel(provider, 'transcription', modelId, options);
  const { prompt, temperature } = options;
  const hints = Object.entries({ prompt, temperature }).filter(([, value]) => value !== undefined);
  if (hints.length > 0 && provider !== 'groq') {
    console.warn(`Transcription with '${provider}' takes no ${hints.map(([name]) => name).join(' or ')}, so it is left out.`);
  }
  const own = {
    ...(provider === 'groq' ? Object.fromEntries(hints) : {}),
    ...(options.language ? vendor.languageHint?.(options.language) ?? { language: options.language } : {}),
    ...(options.wordTimestamps ? vendor.wordTimes : {}),
    ...ownOptions(provider, options.providerOptions),
  };
  const result = await run({
    model,
    audio,
    ...(Object.keys(own).length > 0 ? { providerOptions: { [provider]: own } } : {}),
    ...abortAfter(options.timeout),
  });
  return {
    text: result.text,
    language: result.language,
    durationSeconds: result.durationInSeconds,
    segments: result.segments?.map((each: any, id: number) => ({ id, start: each.startSecond, end: each.endSecond, text: each.text })),
    ...(options.wordTimestamps ? { words: readWordTimes(result.responses?.[0]?.body, provider) } : {}),
  };
}

/** Word times from the provider's own answer: most AI SDK versions do not pass them on. */
export function readWordTimes(body: any, provider: string): NonNullable<TranscribeResult['words']> {
  const words = body?.words ?? body?.results?.channels?.[0]?.alternatives?.[0]?.words; // the latter: Deepgram
  if (!Array.isArray(words)) {
    throw new Error(
      `No word timestamps came back from '${provider}'. ` +
      `${provider === 'openai' ? '' : `Update ai and @ai-sdk/${provider}, or `}transcribe without asking for them.`
    );
  }
  return words
    // ElevenLabs lists the spaces between words too.
    .filter((each) => !each.type || each.type === 'word')
    .map(({ word, text, start, end }) => ({ word: word ?? text, start, end }));
}
