/**
 * Know when a `gateway.yaml` changed.
 *
 * ```ts
 * import { gatewayFromConfig, readGatewayConfig } from 'praisonai/gateway/config';
 * import { watchGatewayConfig } from 'praisonai/gateway/watch';
 *
 * const gateway = await gatewayFromConfig('gateway.yaml');
 * await gateway.start();
 * const watch = watchGatewayConfig(['gateway.yaml'], () => gateway.reload(() => readGatewayConfig('gateway.yaml')));
 * ```
 *
 * Python parity: `_watch_config` of praisonai_bot/gateway/server.py.
 */
import { createHash } from 'crypto';
import { readFileSync, realpathSync, statSync, watch as watchFolder, type FSWatcher } from 'fs';
import { dirname, resolve } from 'path';
import { callAndForget } from '../utils/callback';
import { Logger } from '../utils/logger';

export interface GatewayConfigWatch {
  /** Watch these files from now on. `since`: tell also of a change after this time, in milliseconds since 1970. */
  watch(files: string[], since?: number): void;
  close(): void;
}

/** A file counts as saved when nothing happened to it for this long. */
const QUIET_MS = 500;
/** Not every disk reports changes, such as one that is shared with a container. */
const LOOK_MS = 5000;
const LOOK_WITHOUT_EVENTS_MS = 2000;

/**
 * Call `onChange` when one of the files has another content than at the last call. Editors that write a
 * new file in its place, and links that point elsewhere, count as well. It does not keep a program running.
 * `since` is for files that were read before: a change after this time, in milliseconds since 1970, counts.
 */
export function watchGatewayConfig(files: string[], onChange: () => void, since?: number): GatewayConfigWatch {
  let paths: string[] = [];
  let content = '';
  let stamps = '';
  let folders: FSWatcher[] = [];
  let quiet: ReturnType<typeof setTimeout> | undefined;
  let look: ReturnType<typeof setTimeout> | undefined;
  let closed = false;

  const readStamps = () => paths.map((path) => {
    const info = statSync(path, { throwIfNoEntry: false });
    return info ? [info.dev, info.ino, info.size, info.mtimeMs, info.ctimeMs].join(':') : 'none';
  }).join();
  // Not the text itself: tokens may stand in it.
  const readContent = () => {
    const hash = createHash('sha256');
    for (const path of paths) {
      try {
        const text = readFileSync(path);
        hash.update(`${text.length}:`).update(text);
      } catch {
        hash.update('none:');
      }
    }
    return hash.digest('hex');
  };

  const onEvent = () => {
    if (closed) return;
    let now = 'unreadable';
    try {
      now = readStamps();
    } catch { /* The folder may not be entered just now. */ }
    if (now === stamps) return;
    stamps = now;
    clearTimeout(quiet);
    quiet = setTimeout(onQuiet, QUIET_MS);
    quiet.unref?.();
  };
  const onQuiet = () => {
    quiet = undefined;
    // Something may have happened that no event told of.
    onEvent();
    if (quiet) return;
    follow();
    const now = readContent();
    if (now === content) return;
    content = now;
    callAndForget(onChange, (error) => void Logger.error('watchGatewayConfig: onChange failed:', error));
  };

  const unfollow = () => {
    clearInterval(look);
    folders.splice(0).forEach((folder) => folder.close());
  };
  /** The folders and not the files: an editor puts a new file in the place of the old one. */
  const follow = () => {
    unfollow();
    let everyFolder = true;
    const names = new Set<string>();
    for (const path of paths) {
      names.add(dirname(path));
      try {
        names.add(dirname(realpathSync(path)));
      } catch { /* It is not there now. */ }
    }
    const lookEvery = (ms: number) => {
      clearInterval(look);
      look = setInterval(onEvent, ms);
      look.unref?.();
    };
    for (const name of names) {
      try {
        const folder = watchFolder(name, { persistent: false }, onEvent);
        folder.on('error', () => {
          folder.close();
          if (folders.includes(folder)) lookEvery(LOOK_WITHOUT_EVENTS_MS);
        });
        folders.push(folder);
      } catch {
        everyFolder = false;
      }
    }
    lookEvery(everyFolder ? LOOK_MS : LOOK_WITHOUT_EVENTS_MS);
  };

  const watch = (next: string[], after = Infinity) => {
    const wanted = [...new Set(next.map((file) => resolve(file)))];
    if (closed || wanted.join('\0') === paths.join('\0')) return;
    paths = wanted;
    clearTimeout(quiet);
    quiet = undefined;
    stamps = '';
    content = readContent();
    // Some disks keep the time in steps of two seconds. One look too many changes nothing.
    if (paths.some((path) => changedAt(path) >= after - 2000)) content = '';
    follow();
    onEvent();
  };
  watch(files, since);
  return {
    watch,
    close: () => {
      closed = true;
      clearTimeout(quiet);
      unfollow();
    },
  };
}

function changedAt(path: string): number {
  try {
    const { mtimeMs, ctimeMs } = statSync(path);
    return Math.max(mtimeMs, ctimeMs);
  } catch {
    return -Infinity;
  }
}
