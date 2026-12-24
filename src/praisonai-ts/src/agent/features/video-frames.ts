/**
 * Still pictures from a video, taken with the `ffmpeg` command.
 *
 * Chat models take pictures, not video files, so VideoAgent sends frames.
 * Node only, and loaded only when a video is analysed.
 */
import { execFile } from 'child_process';
import { promises as fs } from 'fs';
import * as os from 'os';
import * as path from 'path';
import { buildChildEnv } from '../../utils/child-env';

export interface VideoFrame {
  /** Seconds from the start of the video. */
  timestamp: number;
  /** The frame as a JPEG data URI. */
  url: string;
}

export interface VideoFrameOptions {
  /** Highest number of frames per second. */
  frameRate: number;
  maxFrames: number;
  /** Seconds of video to look at. */
  maxDuration: number;
  /** Time limit in seconds. */
  timeout: number;
}

/** Runs ffmpeg and resolves with its log. `allowFailure` is for the probe, which always exits 1. */
function ffmpeg(args: string[], timeoutMs: number, allowFailure = false): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile(
      'ffmpeg',
      ['-hide_banner', '-nostdin', ...args],
      { env: buildChildEnv({ http_proxy: process.env.http_proxy, no_proxy: process.env.no_proxy }), timeout: timeoutMs, maxBuffer: 16 * 1024 * 1024 },
      (error: any, _stdout, stderr) => {
        if (!error || (allowFailure && typeof error.code === 'number')) return resolve(stderr);
        if (error.code === 'ENOENT') {
          return reject(new Error(
            'VideoAgent cannot see this video: chat models take pictures, not video files, and the "ffmpeg" ' +
            'command that turns a video into pictures was not found. Install ffmpeg, or send your own frames ' +
            'to VisionAgent.'
          ));
        }
        if (error.killed) return reject(new Error('VideoAgent: reading the video took too long.'));
        const reason = stderr.trim().split('\n').pop() || error.message;
        reject(new Error(`VideoAgent could not read the video: ${reason}`));
      }
    );
  });
}

/** Frames spread evenly over the video (up to `maxDuration`), plus its length when known. */
export async function extractVideoFrames(
  video: string,
  options: VideoFrameOptions
): Promise<{ frames: VideoFrame[]; duration?: number }> {
  const deadline = Date.now() + options.timeout * 1000;
  const remaining = () => Math.max(1, deadline - Date.now());

  // A web address may only lead to other web addresses, and a file only to files.
  const input = /^https?:\/\//i.test(video)
    ? ['-protocol_whitelist', 'http,https,tcp,tls,crypto,httpproxy', '-i', video]
    : ['-protocol_whitelist', 'file', '-i', `file:${video}`];

  const log = await ffmpeg(input, remaining(), true);
  const clock = /Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/.exec(log);
  const duration = clock ? Number(clock[1]) * 3600 + Number(clock[2]) * 60 + Number(clock[3]) : undefined;
  const span = Math.min(duration || options.maxDuration, options.maxDuration);
  // At least one frame, however short the video.
  const rate = Math.max(Math.min(options.frameRate, options.maxFrames / span), 1 / span);

  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'praisonai-video-'));
  try {
    await ffmpeg(
      [
        ...input,
        '-t', String(span),
        '-vf', `fps=${rate.toFixed(6)}:round=up,scale='min(768,iw)':-2`,
        '-frames:v', String(options.maxFrames),
        '-q:v', '5',
        path.join(dir, 'frame-%05d.jpg'),
      ],
      remaining()
    );
    const files = (await fs.readdir(dir)).sort();
    if (files.length === 0) throw new Error('VideoAgent found no pictures in the video.');
    const frames = await Promise.all(files.map(async (file, index) => ({
      timestamp: Math.round((index / rate) * 10) / 10,
      url: `data:image/jpeg;base64,${(await fs.readFile(path.join(dir, file))).toString('base64')}`,
    })));
    return { frames, duration };
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
}
