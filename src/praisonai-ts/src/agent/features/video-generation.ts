/**
 * Videos made by Google's Gemini Omni models, over the Interactions API.
 *
 * As of December 2026: OpenAI switched off its Videos API and Sora on September
 * 24, 2026 without a successor, and Google its Veo models in the Gemini API on
 * October 22, 2026. https://aistudio.google.com/docs/omni
 */
import { checkModelRequest } from '../../model-harness/guard';
import { googleApiKey } from '../../llm/providers/google';
import { wait, withRetries } from '../../llm/retry';
import { base64Bytes } from '../../utils/base64';
import { setHidden } from '../../utils/hidden';
import { readImageBytes } from './media-input';

export const DEFAULT_VIDEO_MODEL = 'gemini/gemini-omni-1.2-flash';

/** Settings for making videos. The names are those of Python's `VideoConfig`. */
export interface VideoGenerationConfig {
  /** Length of a new video (default 8; the model allows 3 to 15) */
  seconds?: number | string;
  /** 16:9 or 9:16 at 360, 720 (default), 1080 or 2160 lines, such as '1280x720' or '1080x1920' */
  size?: string;
  /** Picture to start from: URL, data URI or path. Several are characters or objects to show */
  inputReference?: string | string[];
  /** API key (default: GOOGLE_API_KEY or GEMINI_API_KEY) */
  apiKey?: string;
  /** Address of the API */
  apiBase?: string;
  /** Seconds between two looks at an unfinished video (default 10) */
  pollInterval?: number;
  /** Most seconds to wait for a video (default 600) */
  maxWaitTime?: number;
}

export type GenerateVideoOptions = Pick<VideoGenerationConfig, 'seconds' | 'size' | 'inputReference'>;

/** A video that is being made, or was. */
export interface GeneratedVideo {
  /** Give it to `status()`, `content()`, `download()` or `remix()` */
  id: string;
  status: 'in_progress' | 'completed' | 'failed';
  model: string;
  /** Why it failed */
  error?: string;
}

const LINES: Record<number, string> = { 360: '360p', 720: '720p', 1080: '1080p', 2160: '4k' };

/** The model's own name, or an error that says what to use instead. */
function googleModel(model: string): string {
  const name = model.replace(/^(gemini|google)\//, '');
  if (/^gemini-omni/.test(name)) return name;
  const reason = /(^|\/)sora/.test(model) ? 'OpenAI switched off Sora and its Videos API on September 24, 2026.'
    : /(^|\/)veo/.test(model) ? 'Google switched off Veo in the Gemini API on October 22, 2026.'
    : 'VideoAgent has no support for making videos with it.';
  throw new Error(`Cannot make a video with '${model}': ${reason} Use videoModel: '${DEFAULT_VIDEO_MODEL}'.`);
}

function shapeOf(size: string): { aspect_ratio: string; resolution: string } {
  const [width, height] = size.toLowerCase().split('x').map(Number);
  const resolution = LINES[Math.min(width, height)];
  const ratio = Math.max(width, height) / Math.min(width, height);
  if (!resolution || Math.abs(ratio - 16 / 9) > 0.03) {
    throw new Error(`Cannot make a video of size '${size}'. Use 640x360, 1280x720, 1920x1080 or 3840x2160, or one of them upright, such as 720x1280.`);
  }
  return { aspect_ratio: width > height ? '16:9' : '9:16', resolution };
}

export class VideoGenerator {
  private readonly base: string;
  private readonly config!: VideoGenerationConfig;

  constructor(private readonly model: string, config: VideoGenerationConfig) {
    setHidden(this, { config });
    this.base = (config.apiBase || 'https://generativelanguage.googleapis.com/v1beta').replace(/\/+$/, '');
  }

  /** Ask for a video, or for a change of the video `previous`. Returns while it is still being made. */
  async generate(prompt: string, options: GenerateVideoOptions = {}, previous?: string): Promise<GeneratedVideo> {
    const model = googleModel(this.model);
    checkModelRequest(this.model);
    // A changed video keeps its length and shape unless told otherwise.
    const { seconds, size, inputReference } = previous ? options : { ...this.config, seconds: this.config.seconds ?? 8, ...definedOf(options) };
    const pictures = inputReference === undefined ? [] : [inputReference].flat();
    const format = {
      type: 'video',
      delivery: 'uri',
      ...(seconds ? { duration: `${seconds}s` } : {}),
      ...(size ? shapeOf(size) : {}),
    };
    const parts = await Promise.all(pictures.map(async (picture) => {
      const { bytes, mediaType } = await readImageBytes(picture);
      return { type: 'image', data: Buffer.from(bytes).toString('base64'), mime_type: mediaType };
    }));
    const body = {
      model,
      input: parts.length > 0 ? [...parts, { type: 'text', text: prompt }] : prompt,
      response_format: format,
      ...(previous ? { previous_interaction_id: previous } : {}),
    };
    // Sent once: a video costs money, and one may be on its way although the answer got lost.
    try {
      return this.read(await this.json('/interactions', { ...body, background: true }));
    } catch (error: any) {
      // Without it the answer comes when the video is ready.
      if (error?.status !== 400 || !/background/i.test(error.message)) throw error;
      return this.read(await this.json('/interactions', body));
    }
  }

  async status(id: string): Promise<GeneratedVideo> {
    return this.read(await withRetries(() => this.json(`/interactions/${encodeURIComponent(id)}`)));
  }

  /** The video once it is ready or has failed. */
  async finished(video: string | GeneratedVideo): Promise<GeneratedVideo> {
    let current = typeof video === 'string' ? await this.status(video) : video;
    await this.poll(`The video ${current.id} was not ready`, async () => {
      if (current.status === 'in_progress') current = await this.status(current.id);
      return current.status !== 'in_progress';
    });
    return current;
  }

  /** The bytes of a finished video (MP4). */
  async content(video: string | GeneratedVideo): Promise<Uint8Array> {
    const known = typeof video !== 'string' && partOf(video) ? video : await this.status(typeof video === 'string' ? video : video.id);
    const part = partOf(known);
    if (!part) throw new Error(`The video ${known.id} is not there: ${known.error ?? `its status is ${known.status}`}.`);
    if (part.data) return base64Bytes(part.data);

    const file = /\/files\/([^/:?]+)/.exec(part.uri ?? '')?.[1];
    if (!file) throw new Error(`The video ${known.id} came with an address that cannot be read: ${part.uri}`);
    await this.poll(`The file of the video ${known.id} was not ready`, async () => {
      const { state } = await withRetries(() => this.json(`/files/${file}`));
      if (state === 'FAILED') throw new Error(`Google could not store the video ${known.id}.`);
      return state === 'ACTIVE';
    });
    return withRetries(() => this.download(`${this.base}/files/${file}:download?alt=media`));
  }

  /** Ask again and again until `done`, at once the first time. */
  private async poll(late: string, done: () => Promise<boolean>): Promise<void> {
    const { pollInterval = 10, maxWaitTime = 600 } = this.config;
    const deadline = Date.now() + maxWaitTime * 1000;
    while (!(await done())) {
      const left = deadline - Date.now();
      if (left <= 0) throw new Error(`${late} within ${maxWaitTime} seconds.`);
      await wait(Math.min(pollInterval * 1000, left));
    }
  }

  private async json(path: string, body?: object): Promise<any> {
    const response = await fetch(this.base + path, {
      method: body ? 'POST' : 'GET',
      headers: { ...this.keyHeader(), ...(body ? { 'content-type': 'application/json' } : {}) },
      body: body && JSON.stringify(body),
    });
    if (!response.ok) throw await failure(response);
    return response.json();
  }

  /** Follows redirects by hand: `fetch` would hand the key to the server it is sent on to. */
  private async download(url: string): Promise<Uint8Array> {
    const origin = new URL(url).origin;
    for (let hop = 0; hop < 5; hop++) {
      const response = await fetch(url, { redirect: 'manual', headers: new URL(url).origin === origin ? this.keyHeader() : {} });
      const next = response.status >= 300 && response.status < 400 ? response.headers.get('location') : null;
      if (!next) {
        if (!response.ok) throw await failure(response);
        return new Uint8Array(await response.arrayBuffer());
      }
      url = new URL(next, url).href;
    }
    throw new Error('The download of the video was sent on too many times.');
  }

  private keyHeader(): Record<string, string> {
    const key = this.config.apiKey || googleApiKey();
    if (!key) throw new Error('Making videos needs a Google API key: set GOOGLE_API_KEY, or pass video: { apiKey }.');
    return { 'x-goog-api-key': key };
  }

  private read(interaction: any): GeneratedVideo {
    const outputs = (interaction.steps ?? []).filter((step: any) => step.type === 'model_output').flatMap((step: any) => step.content ?? []);
    const part = outputs.filter((each: any) => each.type === 'video').pop();
    const video: GeneratedVideo = { id: interaction.id, status: 'in_progress', model: this.model };
    if (interaction.status === 'in_progress') return video;
    if (interaction.status === 'completed' && part) {
      // Not in what is printed or saved: it can be many megabytes.
      return setHidden({ ...video, status: 'completed' as const }, { part });
    }
    // A model that refuses says why in place of a video.
    const said = outputs.map((each: any) => each.text ?? '').join(' ').trim();
    return {
      ...video,
      status: 'failed',
      error: interaction.errors?.map((each: any) => each.message).filter(Boolean).join(' ') || said || `Google ended with the status ${interaction.status} and no video`,
    };
  }
}

const partOf = (video: GeneratedVideo) => (video as { part?: { data?: string; uri?: string } }).part;

const definedOf = <T extends object>(options: T): Partial<T> =>
  Object.fromEntries(Object.entries(options).filter(([, value]) => value !== undefined)) as Partial<T>;

async function failure(response: Response): Promise<Error> {
  const text = await response.text();
  let message = text;
  try {
    message = JSON.parse(text).error?.message ?? text;
  } catch {
    // Not JSON: the text says it.
  }
  // `status` and `headers` tell whether, and when, to try again.
  return Object.assign(new Error(`Google answered ${response.status}: ${message}`), { status: response.status, headers: response.headers });
}
