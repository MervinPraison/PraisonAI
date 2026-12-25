import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

/**
 * PraisonAI data directory.
 * Python parity: praisonaiagents/paths.py:126-136 (`get_data_dir`) - the
 * priority order is `PRAISONAI_HOME`, existing `~/.praisonai`, legacy
 * `~/.praison`, `$XDG_DATA_HOME/praisonai`, then `~/.praisonai`.
 */
export function getDataDir(): string {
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
