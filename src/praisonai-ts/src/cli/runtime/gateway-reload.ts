/** `gateway start` uses a changed file: when it is saved, and on SIGHUP. */
import { basename } from 'path';
import { isatty } from 'tty';
import type { GatewayConfig } from '../../gateway/config';
import type { WebSocketGateway } from '../../gateway/server';
import type { GatewayConfigWatch } from '../../gateway/watch';

export interface FollowOptions {
  gateway: WebSocketGateway;
  file: string;
  config: GatewayConfig;
  /** When the reading of `config` began, so that nothing saved since is missed. */
  readAt: number;
  /** Read the file again. `onFile` is told of each file. */
  read(onFile: (path: string) => void): Promise<GatewayConfig>;
  /** Whether to look for changes. SIGHUP works in any case. */
  watch: boolean;
  /** Standard output holds one JSON document, so the lines go to standard error. */
  isJson: boolean;
  /** The terminal is gone. */
  onHangUp(): void;
}

/** Returns what ends it. */
export async function followConfig({ gateway, file, config, readAt, read, watch, isJson, onHangUp }: FollowOptions): Promise<() => void> {
  const name = basename(file);
  const printed = new Set(config.notes);
  let files = config.files;
  let watcher: GatewayConfigWatch | undefined;
  let ended = false;
  const say = (line: string) => (isJson ? console.error(line) : console.log(line));

  const reload = async (asked: boolean) => {
    const failedBefore = gateway.reloadStatus.last_result === 'failed';
    let notes: string[] = [];
    let began = Date.now();
    const seen = new Set<string>();
    const { last_result: result, changed_paths: paths, error } = await gateway.reload(async () => {
      began = Date.now();
      const next = await read((path) => seen.add(path));
      ({ notes } = next);
      return next;
    });
    if (ended) return;
    // After an error the file with the error may be one that was not known before.
    files = [...new Set(result === 'failed' ? [...files, ...seen] : seen)];
    watcher?.watch(files, began);

    if (paths.length) say(`Reloaded ${name}: ${[...new Set(paths.map((path) => path.split('.').slice(0, 2).join('.')))].join(', ')}`);
    if (error) console.error(paths.length ? `Not all of ${name} is in use: ${error}` : `${name} was not reloaded, the gateway runs on as before: ${error}`);
    if (result === 'no_changes' && (asked || failedBefore)) say(`${name} has nothing new.`);
    for (const note of notes) if (!printed.has(note)) {
      printed.add(note);
      console.error(`Note: ${note}`);
    }
  };
  const run = (asked: boolean) => void reload(asked).catch((error) => console.error(`${name} was not reloaded, the gateway runs on as before: ${(error as Error).message}`));

  // The same signal says that the terminal was closed. Then nobody is there to stop the gateway.
  const terminal = [0, 1, 2].filter((stream) => isatty(stream));
  const onSignal = () => (terminal.length && !terminal.some((stream) => isatty(stream)) ? onHangUp() : run(true));
  if (process.platform !== 'win32') process.on('SIGHUP', onSignal);
  if (watch) {
    const { watchGatewayConfig } = await import('../../gateway/watch');
    watcher = watchGatewayConfig(files, () => run(false), readAt);
    gateway.reloadStatus.watcher = 'active';
  }
  return () => {
    ended = true;
    process.removeListener('SIGHUP', onSignal);
    watcher?.close();
    gateway.reloadStatus.watcher = 'disabled';
  };
}
