/**
 * Config resolution with profiles and CLI overrides
 */

import { loadConfig } from './load';
import { loadEnvConfig } from '../runtime/env';
import { EXIT_CODES } from '../spec/cli-spec';
import { createError, ERROR_CODES } from '../output/errors';
import { FullConfig, ProfileConfig, DEFAULT_CONFIG } from './schema';

export interface ResolvedConfig {
  model: string;
  verbose: boolean;
  stream: boolean;
}

export interface ResolveOptions {
  configPath?: string;
  /** The same, as the option of a command is called. */
  config?: string;
  profile?: string;
  model?: string;
  verbose?: boolean;
  stream?: boolean;
}

/** The profile that `--profile` names, which must exist, or else PRAISONAI_PROFILE. */
function chooseProfile(profiles: Record<string, ProfileConfig> = {}, named: unknown, fromEnv?: string): ProfileConfig {
  const name = named || fromEnv;
  if (!name) return {};
  if (typeof name === 'string' && Object.prototype.hasOwnProperty.call(profiles, name)) return profiles[name];
  const known = Object.keys(profiles).join(', ');
  const choice = known ? `The config file has: ${known}` : 'No config file with profiles was found';
  if (named) {
    const message = typeof name === 'string' ? `Unknown profile: ${name}` : '--profile needs a name';
    throw createError(ERROR_CODES.INVALID_PROFILE, `${message}. ${choice}.`, EXIT_CODES.INVALID_ARGUMENTS);
  }
  // Set for every folder, and not each has a config file with this profile.
  console.error(`[WARN] PRAISONAI_PROFILE names an unknown profile, which is not used: ${name}. ${choice}.`);
  return {};
}

/**
 * Resolve final config with precedence:
 * 1. CLI flags (highest)
 * 2. Environment variables
 * 3. Profile settings
 * 4. Config file
 * 5. Defaults (lowest)
 */
export function resolveConfig(options: ResolveOptions = {}): ResolvedConfig {
  // Load base config from files
  const fileConfig = loadConfig({ configPath: options.configPath ?? options.config });
  
  // Load env config
  const envConfig = loadEnvConfig();
  
  // Get profile config if specified
  const profileConfig = chooseProfile(fileConfig.profiles, options.profile, envConfig.profile);
  
  // Resolve with precedence
  const resolved: ResolvedConfig = {
    model: DEFAULT_CONFIG.model!,
    verbose: DEFAULT_CONFIG.verbose!,
    stream: DEFAULT_CONFIG.stream!
  };
  
  // Apply file config
  if (fileConfig.model !== undefined) resolved.model = fileConfig.model;
  if (fileConfig.verbose !== undefined) resolved.verbose = fileConfig.verbose;
  if (fileConfig.stream !== undefined) resolved.stream = fileConfig.stream;
  
  // Apply profile config
  if (profileConfig.model !== undefined) resolved.model = profileConfig.model;
  if (profileConfig.verbose !== undefined) resolved.verbose = profileConfig.verbose;
  if (profileConfig.stream !== undefined) resolved.stream = profileConfig.stream;
  
  // Apply env config
  if (envConfig.model !== undefined) resolved.model = envConfig.model;
  if (envConfig.verbose !== undefined) resolved.verbose = envConfig.verbose;
  
  // Apply CLI flags (highest precedence)
  if (options.model !== undefined) resolved.model = options.model;
  if (options.verbose !== undefined) resolved.verbose = options.verbose;
  if (options.stream !== undefined) resolved.stream = options.stream;
  
  return resolved;
}

/**
 * Get available profile names
 */
export function getAvailableProfiles(configPath?: string): string[] {
  const config = loadConfig({ configPath });
  return Object.keys(config.profiles || {});
}
