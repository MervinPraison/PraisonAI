/**
 * Config file loading
 */

import * as fs from 'fs';
import * as path from 'path';
import { CONFIG_FILES } from '../spec/cli-spec';
import { FullConfig, validateConfig, DEFAULT_CONFIG } from './schema';
import { loadEnvConfig } from '../runtime/env';
import { parseYamlDocument } from '../../workflows/yaml-parser';

export interface LoadConfigOptions {
  configPath?: string;
  cwd?: string;
}

/**
 * Find config file in directory hierarchy
 */
function findConfigFile(startDir: string): string | null {
  let currentDir = startDir;
  
  while (true) {
    for (const filename of CONFIG_FILES) {
      const filePath = path.join(currentDir, filename);
      if (fs.existsSync(filePath)) {
        return filePath;
      }
    }
    
    const parentDir = path.dirname(currentDir);
    if (parentDir === currentDir) {
      break; // Reached root
    }
    currentDir = parentDir;
  }
  
  return null;
}

/**
 * Find user config file
 */
function findUserConfigFile(): string | null {
  const homeDir = process.env.HOME || process.env.USERPROFILE;
  if (!homeDir) return null;
  
  for (const filename of CONFIG_FILES) {
    const filePath = path.join(homeDir, filename);
    if (fs.existsSync(filePath)) {
      return filePath;
    }
  }
  
  return null;
}

/**
 * Parse config file content
 */
function parseConfigFile(filePath: string): unknown {
  const content = fs.readFileSync(filePath, 'utf-8');
  const ext = path.extname(filePath).toLowerCase();
  
  if (ext === '.json') {
    return JSON.parse(content);
  }
  
  if (ext === '.yaml' || ext === '.yml') {
    return parseYamlDocument(content) ?? {};
  }
  
  throw new Error(`Unsupported config file format: ${ext}`);
}

/**
 * Load config from file
 */
export function loadConfigFile(filePath: string): FullConfig {
  try {
    const parsed = parseConfigFile(filePath);
    if (!validateConfig(parsed)) {
      throw new Error('Invalid config format');
    }
    return parsed;
  } catch (error) {
    throw new Error(`Failed to load config from ${filePath}: ${error instanceof Error ? error.message : String(error)}`);
  }
}

/** A file that nobody named on this command line must not stop the command, but is not left out silently either. */
function loadFoundConfig(filePath: string): Partial<FullConfig> {
  try {
    return loadConfigFile(filePath);
  } catch (error) {
    console.error(`[WARN] ${(error as Error).message}. This file is not used.`);
    return {};
  }
}

/**
 * Load config with resolution order:
 * 1. Explicit config path, or PRAISONAI_CONFIG
 * 2. Project config (current dir and parents)
 * 3. User config (~/.praisonai.yaml)
 * 4. Defaults
 */
export function loadConfig(options: LoadConfigOptions = {}): FullConfig {
  const configs: Partial<FullConfig>[] = [DEFAULT_CONFIG];
  
  // User config
  const userConfigPath = findUserConfigFile();
  if (userConfigPath) configs.push(loadFoundConfig(userConfigPath));
  
  // Project config
  const cwd = options.cwd || process.cwd();
  const projectConfigPath = findConfigFile(cwd);
  if (projectConfigPath && projectConfigPath !== userConfigPath) configs.push(loadFoundConfig(projectConfigPath));
  
  // Explicit config path
  const configPath = options.configPath ?? loadEnvConfig().configPath;
  if (configPath) configs.push(loadConfigFile(configPath));
  
  // Merge all configs
  const result: FullConfig = { ...DEFAULT_CONFIG };
  for (const config of configs) {
    if (config.model !== undefined) result.model = config.model;
    if (config.verbose !== undefined) result.verbose = config.verbose;
    if (config.stream !== undefined) result.stream = config.stream;
    if (config.profiles !== undefined) {
      result.profiles = { ...result.profiles, ...config.profiles };
    }
  }
  
  return result;
}
