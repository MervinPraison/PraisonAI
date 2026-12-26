/**
 * Who may talk to a bot, beyond the users listed in its settings.
 *
 * An unknown user gets a short code; the owner approves it once, and the user
 * is paired from then on. Python parity: praisonai_bot/gateway/pairing.py. Both
 * languages read and write the same `~/.praisonai/gateway/pairing.json` with the
 * same secret, so `praisonai pairing approve telegram CODE` also works for a
 * bot that runs in Node.
 */
import { createHash, createHmac, randomBytes, randomInt } from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { tokenMatches } from '../utils/bind-guard';
import { setHidden } from '../utils/hidden';
import { readJson, updateJson } from '../cli/runtime/json-file';

const CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const CODE_LENGTH = 8;
const LOCKOUT_FAILURES = 5;
const LOCKOUT_WINDOW_S = 60;
const LOCKOUT_S = 300;

/** A user who was approved. `channelType` is the platform, such as 'telegram'. */
export interface PairedChannel {
  channelId: string;
  channelType: string;
  /** Seconds since 1970. */
  pairedAt: number;
  label: string;
}

/** A request that waits for the owner. Its code is not stored, only a hash of it. */
export interface PendingPairing {
  channelId: string | null;
  channelType: string;
  createdAt: number;
}

export interface PairingStoreOptions {
  /** Folder of `pairing.json`. Default: `~/.praisonai/gateway`. */
  storeDir?: string;
  /** Signs the codes. Default: `PRAISONAI_GATEWAY_SECRET`, or a secret kept in the folder. */
  secret?: string;
  /** Seconds a code stays valid. Default: 300. */
  codeTtl?: number;
  /** Requests that may wait at the same time. Default: 100. */
  maxPending?: number;
}

interface PairedRow { channel_id: string; channel_type: string; paired_at: number; label?: string }
interface PendingRow { code_hash: string; signature: string; channel_type: string; channel_id: string | null; created_at: number }
interface PairingFile { paired?: PairedRow[]; pending?: PendingRow[] }

const now = () => Date.now() / 1000;

/** Read the secret of the folder, or create it for its owner only. */
function loadSecret(dir: string): string {
  const fromEnv = process.env.PRAISONAI_GATEWAY_SECRET;
  if (fromEnv) return fromEnv;
  const file = path.join(dir, '.gateway_secret');
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  try {
    fs.writeFileSync(file, randomBytes(32).toString('hex'), { mode: 0o600, flag: 'wx' });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
  }
  const secret = fs.readFileSync(file, 'utf8').trim();
  // An empty key would let anyone sign a code.
  if (!secret) throw new Error(`${file} is empty. Delete it, and a new secret is made on the next start.`);
  if (process.platform !== 'win32') fs.chmodSync(file, 0o600);
  return secret;
}

export class PairingStore {
  /** The file both languages share. */
  readonly path: string;
  readonly codeTtl: number;
  readonly maxPending: number;
  private declare readonly dir: string;
  private declare secretValue: string | undefined;
  /** Codes made by this process, by user, so that asking again gives the same one. */
  private declare readonly codes: Map<string, { code: string; createdAt: number }>;
  private declare readonly failures: Map<string, { times: number[]; lockedUntil: number }>;

  constructor(options: PairingStoreOptions = {}) {
    const dir = options.storeDir ?? path.join(os.homedir(), '.praisonai', 'gateway');
    this.path = path.join(dir, 'pairing.json');
    this.codeTtl = options.codeTtl ?? 300;
    this.maxPending = options.maxPending ?? 100;
    setHidden(this, { dir, secretValue: options.secret, codes: new Map(), failures: new Map() });
  }

  /** A code for this user. Asking again while it is valid gives the same code. */
  async generateCode(channelType: string, channelId: string | null = null): Promise<string> {
    const user = `${channelType}:${channelId}`;
    const known = this.codes.get(user);
    return this.change((data) => {
      const row = known && data.pending.find((p) => tokenMatches(p.code_hash, this.hash(known.code)));
      if (known && row) return known.code;
      if (channelId) {
        // Another process made that one and only its hash is known: replace it.
        data.pending = data.pending.filter((p) => p.channel_id !== channelId || p.channel_type !== channelType);
      }
      if (data.pending.length >= this.maxPending) {
        throw new Error(`Too many pairing requests are waiting (${this.maxPending}). Approve some, or wait until they expire.`);
      }
      const code = Array.from({ length: CODE_LENGTH }, () => CODE_ALPHABET[randomInt(CODE_ALPHABET.length)]).join('');
      const createdAt = now();
      data.pending.push({
        code_hash: this.hash(code), signature: this.sign(code),
        channel_type: channelType, channel_id: channelId, created_at: createdAt,
      });
      for (const [key, entry] of this.codes) if (createdAt - entry.createdAt > this.codeTtl) this.codes.delete(key);
      if (channelId) this.codes.set(user, { code, createdAt });
      return code;
    });
  }

  /**
   * Pair the user who was given `code`. False when the code is wrong, expired or
   * of another platform; after five wrong codes in a minute every code of that
   * platform is refused for five minutes.
   */
  async approve(channelType: string, code: string, label = ''): Promise<PairedChannel | null> {
    const failed = this.failures.get(channelType) ?? { times: [], lockedUntil: 0 };
    if (failed.lockedUntil > now()) return null;
    const paired = await this.change((data) => {
      const row = this.find(data.pending, code);
      if (!row || row.channel_type !== channelType || !row.channel_id) return null;
      data.pending = data.pending.filter((p) => p !== row);
      data.paired = data.paired.filter((p) => p.channel_id !== row.channel_id || p.channel_type !== channelType);
      const entry = { channel_id: row.channel_id, channel_type: channelType, paired_at: now(), label };
      data.paired.push(entry);
      return toPaired(entry);
    });
    if (paired) {
      this.failures.delete(channelType);
    } else {
      failed.times = [...failed.times.filter((t) => now() - t < LOCKOUT_WINDOW_S), now()];
      if (failed.times.length >= LOCKOUT_FAILURES) failed.lockedUntil = now() + LOCKOUT_S;
      this.failures.set(channelType, failed);
    }
    return paired;
  }

  /** Refuse a request. Resolves false when no request has this code. */
  async reject(code: string): Promise<boolean> {
    return this.change((data) => {
      const row = this.find(data.pending, code);
      data.pending = data.pending.filter((p) => p !== row);
      return row !== undefined;
    });
  }

  /** Take back an approval. Resolves false when the user was not paired. */
  async revoke(channelId: string, channelType: string): Promise<boolean> {
    return this.change((data) => {
      const before = data.paired.length;
      data.paired = data.paired.filter((p) => p.channel_id !== channelId || p.channel_type !== channelType);
      return data.paired.length < before;
    });
  }

  /** Reads the file each time, so an approval by another process counts at once. */
  isPaired(channelId: string, channelType: string): boolean {
    return this.read().paired.some((p) => p.channel_id === channelId && p.channel_type === channelType);
  }

  listPaired(): PairedChannel[] {
    return this.read().paired.map(toPaired);
  }

  listPending(channelType?: string): PendingPairing[] {
    return this.read().pending
      .filter((p) => channelType === undefined || p.channel_type === channelType)
      .map((p) => ({ channelId: p.channel_id, channelType: p.channel_type, createdAt: p.created_at }));
  }

  private read(): Required<PairingFile> {
    return this.current(readJson<PairingFile>(this.path, {}));
  }

  private current(file: PairingFile): Required<PairingFile> {
    const oldest = now() - this.codeTtl;
    return { paired: file.paired ?? [], pending: (file.pending ?? []).filter((p) => p.created_at >= oldest) };
  }

  /** Read, change and save while no other process does. */
  private change<R>(edit: (data: Required<PairingFile>) => R): Promise<R> {
    return updateJson<PairingFile, R>(this.path, {}, (file) => {
      const data = this.current(file);
      const result = edit(data);
      Object.assign(file, data);
      return result;
    });
  }

  private find(pending: PendingRow[], code: string): PendingRow | undefined {
    const clean = code.trim().toUpperCase();
    const hash = this.hash(clean);
    return pending.find((p) => tokenMatches(p.code_hash, hash) && tokenMatches(p.signature, this.sign(clean)));
  }

  private get secret(): string {
    return (this.secretValue ??= loadSecret(this.dir));
  }

  private sign(code: string): string {
    return createHmac('sha256', this.secret).update(code).digest('hex');
  }

  private hash(code: string): string {
    return createHash('sha256').update(`${this.secret}:${code}`).digest('hex');
  }
}

function toPaired(row: PairedRow): PairedChannel {
  return { channelId: row.channel_id, channelType: row.channel_type, pairedAt: row.paired_at, label: row.label ?? '' };
}
