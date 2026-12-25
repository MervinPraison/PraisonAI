/**
 * Version command - Show CLI version
 */

import { CLI_SPEC_VERSION } from '../spec/cli-spec';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { VERSION } from '../../version';

export interface VersionOptions {
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

export async function execute(args: string[], options: VersionOptions): Promise<void> {
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');
  
  const versionInfo = {
    version: VERSION,
    cli_spec: CLI_SPEC_VERSION,
    runtime: 'node',
    node_version: process.version
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(versionInfo));
  } else {
    await pretty.plain(`praisonai-ts v${VERSION}`);
    await pretty.dim(`CLI Spec: v${CLI_SPEC_VERSION}`);
    await pretty.dim(`Node: ${process.version}`);
  }
}
