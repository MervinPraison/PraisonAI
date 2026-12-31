/**
 * Shared help-text renderers for CLI commands
 *
 * Both renderers print a command's help object verbatim in JSON mode and
 * reproduce the historical pretty/plain text layout otherwise.
 */

import { outputJson, formatSuccess } from './json';
import * as pretty from './pretty';

/** One titled section of plain help output: an optional key/description table and/or literal example lines. */
export interface PlainHelpSection {
  label: string;
  entries?: Record<string, string>;
  items?: string[];
  width?: number;
}

/**
 * Print a command's help in JSON mode or as the plain console layout:
 * heading, then one titled section per entry.
 */
export function printPlainHelp(isJson: boolean, help: unknown, heading: string, sections: PlainHelpSection[]): void {
  if (isJson) {
    console.log(JSON.stringify(help, null, 2));
    return;
  }
  console.log(heading);
  for (const section of sections) {
    console.log(`\n${section.label}`);
    for (const [name, description] of Object.entries(section.entries ?? {})) {
      console.log(`  ${name.padEnd(section.width ?? 12)} ${description}`);
    }
    for (const item of section.items ?? []) {
      console.log(`  ${item}`);
    }
  }
}

export interface HelpEntry {
  name: string;
  description: string;
}

export interface PrettyHelpLayout {
  heading: string;
  /** Literal description line; when omitted, `help.description` is printed followed by a blank line. */
  description?: string;
  /** Column width of the subcommand names; 25 when left out. */
  width?: number;
  /** Lines printed dim below the tables. */
  note?: string[];
  /** Example lines printed dim under a dim "Examples:" heading. */
  examples?: string[];
  /** Print the note and the examples plain instead of dim. */
  plain?: boolean;
}

/**
 * Print a command's help in JSON mode or with the pretty output layer
 * (heading, description, subcommands, flags or options at width 20, note, examples).
 */
export async function printCommandHelp(
  outputFormat: string,
  help: { description?: string; subcommands: HelpEntry[]; flags?: HelpEntry[]; options?: HelpEntry[] },
  layout: PrettyHelpLayout
): Promise<void> {
  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
    return;
  }
  await pretty.heading(layout.heading);
  if (layout.description !== undefined) {
    await pretty.plain(layout.description);
  } else if (help.description !== undefined) {
    await pretty.plain(help.description);
    await pretty.newline();
  }
  await pretty.plain('Subcommands:');
  for (const cmd of help.subcommands) {
    await pretty.plain(`  ${cmd.name.padEnd(layout.width ?? 25)} ${cmd.description}`);
  }
  for (const [label, entries] of [['Flags:', help.flags], ['Options:', help.options]] as const) {
    if (!entries?.length) continue;
    await pretty.newline();
    await pretty.plain(label);
    for (const entry of entries) {
      await pretty.plain(`  ${entry.name.padEnd(20)} ${entry.description}`);
    }
  }
  const print = layout.plain ? pretty.plain : pretty.dim;
  if (layout.note) {
    await pretty.newline();
    for (const line of layout.note) await print(line);
  }
  if (layout.examples) {
    await pretty.newline();
    await print('Examples:');
    for (const example of layout.examples) await print(`  ${example}`);
  }
}

/** Print what a feature offers, in JSON mode or as a heading, its description and bulleted lists. */
export async function printInfo(
  outputFormat: string,
  info: { description: string; providers?: HelpEntry[]; capabilities?: string[] },
  heading: string,
  providersLabel = 'Providers:'
): Promise<void> {
  if (outputFormat === 'json') {
    outputJson(formatSuccess(info));
    return;
  }
  await pretty.heading(heading);
  await pretty.plain(info.description);
  const providers = info.providers?.map(({ name, description }) => `${name}: ${description}`);
  for (const [label, items] of [[providersLabel, providers], ['Capabilities:', info.capabilities]] as const) {
    if (!items) continue;
    await pretty.newline();
    await pretty.plain(label);
    for (const item of items) await pretty.plain(`  • ${item}`);
  }
}
