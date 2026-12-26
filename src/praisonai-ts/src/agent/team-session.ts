/**
 * Where a team keeps its checkpoints: one file for each session id.
 *
 * Reads and writes files, so it is loaded when a checkpoint is saved or restored.
 * It is on the graph of `praisonai/core`: `crypto` and `os` may only be imported
 * inside functions (scripts/webview-gate.mjs).
 */

import * as fs from 'fs';
import * as path from 'path';
import { FileSessionStore } from '../session/store';
import { findDataDir } from '../utils/find-data-dir';
import { nodeBuiltin } from '../utils/node-builtin';
import type { AgentCostSummary } from './features/budget';
import type { TeamTaskStatus } from './team-options';

export interface SavedTask {
  name: string;
  status: TeamTaskStatus;
  result?: string;
  /** The answer fitted the schema that the task had. */
  fitted?: boolean;
  error?: string;
  agent?: string;
  retryCount?: number;
}

/** Python parity: the payload of `_team_state_payload`. */
export interface SavedTeam {
  sessionId: string;
  userId: string;
  process: string;
  state: Record<string, unknown>;
  /** The input of the run. */
  content?: string;
  /** What task handlers have published. */
  variables: Record<string, unknown>;
  /** What the run has used, when the team has a limit. */
  usage?: AgentCostSummary;
  /** Of the tasks this was saved for, so that no other task gets their answers. */
  fingerprint: string;
  tasks: SavedTask[];
}

async function hashOf(text: string): Promise<string> {
  const { createHash } = await nodeBuiltin('crypto');
  return createHash('sha256').update(text).digest('hex').slice(0, 16);
}

export function fingerprintOf(definition: string[][]): Promise<string> {
  return hashOf(JSON.stringify(definition));
}

/** Two ids never share a file, also where file names ignore case. */
async function fileOf(sessionId: string): Promise<string> {
  if (typeof sessionId !== 'string' || sessionId === '') throw new TypeError('A session id must be a non-empty string.');
  const readable = /^[a-z0-9][a-z0-9_-]{0,99}$/.test(sessionId);
  const name = readable ? sessionId : `${sessionId.replace(/[^A-Za-z0-9_-]+/g, '_').slice(0, 40)}.${await hashOf(sessionId)}`;
  return path.join(findDataDir(fs, await nodeBuiltin('os'), path), 'team-sessions', `${name}.json`);
}

export async function writeTeamSession(saved: Omit<SavedTeam, 'fingerprint'>, definition: string[][]): Promise<void> {
  const file = await fileOf(saved.sessionId);
  await fs.promises.mkdir(path.dirname(file), { recursive: true, mode: 0o700 });
  const store = new FileSessionStore(file);
  const now = Date.now();
  await store.set({
    id: saved.sessionId, data: { ...saved, fingerprint: await fingerprintOf(definition) }, metadata: {}, createdAt: now, updatedAt: now,
  });
  await store.save();
}

/** `undefined` when nothing was saved under this id. Throws when the file cannot be read. */
export async function readTeamSession(sessionId: string): Promise<SavedTeam | undefined> {
  const file = await fileOf(sessionId);
  if (!fs.existsSync(file)) return undefined;
  const store = new FileSessionStore(file);
  await store.load();
  const saved = (await store.get(sessionId))?.data as SavedTeam | undefined;
  if (!saved || !Array.isArray(saved.tasks)) throw new Error(`The team session file ${file} is damaged.`);
  return saved;
}
