/**
 * PraisonAI data directory.
 * Python parity: praisonaiagents/paths.py:126-136 (`get_data_dir`) - the
 * priority order is `PRAISONAI_HOME`, existing `~/.praisonai`, legacy
 * `~/.praison`, `$XDG_DATA_HOME/praisonai`, then `~/.praisonai`.
 *
 * It is given the Node modules, so that code an app bundle reaches can load
 * them on use. Everything else calls `getDataDir` in `./data-dir.ts`.
 */
export function findDataDir(
  fs: Pick<typeof import('fs'), 'existsSync'>,
  os: Pick<typeof import('os'), 'homedir'>,
  path: Pick<typeof import('path'), 'join' | 'resolve'>,
): string {
  const envHome = process.env.PRAISONAI_HOME;
  if (envHome) return path.resolve(envHome);
  const home = os.homedir();
  const modern = path.join(home, '.praisonai');
  if (fs.existsSync(modern)) return modern;
  const legacy = path.join(home, '.praison');
  if (fs.existsSync(legacy)) return legacy;
  const xdg = process.env.XDG_DATA_HOME;
  if (xdg) return path.join(xdg, 'praisonai');
  return modern;
}
