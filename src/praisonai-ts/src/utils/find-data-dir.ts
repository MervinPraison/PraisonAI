/**
 * PraisonAI data directory (`paths.py:get_data_dir` parity): `PRAISONAI_HOME`
 * (expanding `~`), existing `~/.praisonai`, legacy `~/.praison`, absolute
 * `$XDG_DATA_HOME/praisonai`, then `~/.praisonai`.
 */
export function findDataDir(
  fs: Pick<typeof import('fs'), 'existsSync'>,
  os: Pick<typeof import('os'), 'homedir'>,
  path: Pick<typeof import('path'), 'isAbsolute' | 'join' | 'resolve'>,
): string {
  const envHome = process.env.PRAISONAI_HOME;
  if (envHome) return path.resolve(/^~(?:[\\/]|$)/.test(envHome) ? path.join(os.homedir(), envHome.slice(2)) : envHome);
  const home = os.homedir();
  const modern = path.join(home, '.praisonai');
  if (fs.existsSync(modern)) return modern;
  const legacy = path.join(home, '.praison');
  if (fs.existsSync(legacy)) return legacy;
  const xdg = process.env.XDG_DATA_HOME;
  return xdg && path.isAbsolute(xdg) ? path.join(xdg, 'praisonai') : modern;
}
